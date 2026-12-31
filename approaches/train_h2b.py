"""
LogWeaver: HDFS -> BGL few-shot cross-system experiment.
"""
import sys
import os
import random
import math
import time

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)

import numpy as np
import torch
import torch.nn as nn

from constants import *
from preprocessing.annotation_loader import LogWeaverLoader
from preprocessing.preprocessor import Preprocessor
from preprocessing.datacutter.splitting import cut_by_415, cut_by_316_filter
from representations.templates.template_tfidf import SimpleTemplateTfIdf
from models.logweaver_model import LogWeaverModel
from module.common import data_iter
from utils.vocab import Vocab
from semantic.anchor_vocab import load_glove, anchor_vectors
from approaches.common import config as C
from approaches.common.batch import prepare_batch, make_tmpl_embs
from approaches.common.eval import (
    evaluate_model, trivial_f1, diag_scores, split_stats,
    diag_proto_usage, best_threshold_on_dev)

# Direction-specific config.
tau_min = 0.5
POS_RATIO = 0.05
LAMBDA_G = 0.20
MIN_USED = 6
MIN_ENTROPY = 0.0
SELECT_ON_DEV = True
EVAL_TEST_EACH_EPOCH = True
PATIENCE = 4
CALIBRATE_ON_DEV = False
TRIVIAL_F1 = 0.0453

ANOM_LABEL_FRAC = float(os.environ.get("FRAC", 0.05))
NORM_LABEL_FRAC = ANOM_LABEL_FRAC
SRC_KEEP = int(os.environ.get("SRC_KEEP", 20000))
MAX_REPEAT = int(os.environ.get("MAX_REPEAT", 200))

DEAD_THRESHOLD = 0.002
MAX_RESET_PER_EPOCH = 2
PROTO_RESET_EPOCHS = 3

CKPT_DIR = os.path.join(_ROOT, "checkpoints", "hdfs_bgl")
SAVE_CKPT = True

# ROC 分数落盘（只多写一个文件，不影响训练与判定）
DUMP_DIR = os.environ.get("DUMP_DIR", os.path.join(_ROOT, "ROC"))
DUMP_TAG = os.environ.get("DUMP_TAG", "full")

EMB_T = None


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def scalar_value(x):
    """将可能带梯度的 Tensor 转成普通数值，仅用于日志打印。"""
    if torch.is_tensor(x):
        return x.detach().item()
    return float(x)


def dump_scores(probs, ys, tag, out_dir):
    """把逐样本 (score, label) 写成 csv，供 ROC 曲线使用。

    csv 两列：score（连续异常分，越大越异常）、label（0/1）。
    仅落盘，不参与任何计算。
    """
    try:
        ps = [float(x) for x in probs]
    except TypeError:
        ps = [float(x[-1]) for x in probs]
    ls = [int(y) for y in ys]
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "%s.csv" % tag)
    with open(path, "w") as f:
        f.write("score,label\n")
        for s, y in zip(ps, ls):
            f.write("%.10g,%d\n" % (s, y))
    print("[dump] %s  n=%d  pos=%d  range=[%.4f, %.4f]"
          % (path, len(ls), sum(ls), min(ps), max(ps)))


def main():
    global EMB_T, TRIVIAL_F1
    set_seed(C.SEED)
    print("=" * 60)
    print("LogWeaver: HDFS -> BGL")
    print("=" * 60)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device: %s | seed=%s" % (device, C.SEED))

    print("\n[1/6] Load annotations...")
    loader_hdfs = LogWeaverLoader("HDFS")
    loader_bgl = LogWeaverLoader("BGL")
    print("    HDFS: %s registry entries" % len(loader_hdfs.registry))
    print("    BGL: %s registry entries" % len(loader_bgl.registry))

    print("\n[2/6] Load HDFS source...")
    processor_HDFS = Preprocessor()
    template_encoder = SimpleTemplateTfIdf()
    train_HDFS, _, _ = processor_HDFS.process(
        dataset='HDFS', parsing='IBM', cut_func=cut_by_415,
        template_encoding=template_encoder.present)
    print("    HDFS train: %s" % len(train_HDFS))

    print("\n[3/6] Load BGL target...")
    processor_BGL = Preprocessor()
    train_BGL_full, dev_BGL, test_BGL = processor_BGL.process(
        dataset='BGL', parsing='IBM', cut_func=cut_by_316_filter,
        template_encoding=template_encoder.present)
    print("    BGL full/dev/test: %s / %s / %s" % (
        len(train_BGL_full), len(dev_BGL), len(test_BGL)))

    _n_all = len(test_BGL)
    _n_pos = sum(1 for i in test_BGL if i.label == 'Anomalous')
    if _n_all > 0 and _n_pos > 0:
        _p_all = _n_pos / _n_all
        TRIVIAL_F1 = 2 * _p_all * 1.0 / (_p_all + 1.0)
        print("    BGL anomaly rate %.2f%% -> trivial F1=%.2f%%" % (
            100.0 * _p_all, 100.0 * TRIVIAL_F1))

    normal_bgl = [i for i in train_BGL_full if i.label == 'Normal']
    anomalous_bgl = [i for i in train_BGL_full if i.label == 'Anomalous']
    _filtered_anom = len(anomalous_bgl)
    _true_anom_est = _filtered_anom / 0.01
    n_anom = min(_filtered_anom, max(1, int(ANOM_LABEL_FRAC * _true_anom_est)))
    n_norm = max(1, int(n_anom / 0.0348) - n_anom)
    if n_anom < 50:
        print("    [warn] target positives only %s" % n_anom)
    train_BGL_labeled = random.sample(anomalous_bgl, n_anom) + random.sample(normal_bgl, n_norm)
    random.shuffle(train_BGL_labeled)
    print("    BGL labeled pool: %s anom + %s norm (%.2f%%)" % (
        n_anom, n_norm, 100.0 * n_anom / len(train_BGL_labeled)))

    print("\n[4/6] Build merged vocab...")
    hdfs_emb = processor_HDFS.embedding
    bgl_emb = processor_BGL.embedding
    hdfs_offset = 4 - min(hdfs_emb.keys())
    bgl_offset = 4 + len(hdfs_emb) - min(bgl_emb.keys())
    merged = {}
    for k, v in sorted(hdfs_emb.items()):
        merged[k + hdfs_offset] = v
    for k, v in sorted(bgl_emb.items()):
        merged[k + bgl_offset] = v
    vocab = Vocab()
    vocab.load_from_dict(merged)
    print("    Vocab size: %s" % vocab.vocab_size)
    assert vocab.vocab_size == 4 + len(hdfs_emb) + len(bgl_emb)
    assert max(merged.keys()) == vocab.vocab_size - 1
    EMB_T = torch.from_numpy(np.asarray(vocab.embeddings, dtype=np.float32)).to(device)

    print("\n[5/6] Set offsets/loaders...")
    for inst in train_HDFS:
        inst.loader, inst.offset = loader_hdfs, hdfs_offset
    for inst in train_BGL_labeled + dev_BGL + test_BGL:
        inst.loader, inst.offset = loader_bgl, bgl_offset

    if SRC_KEEP > 0 and len(train_HDFS) > SRC_KEEP:
        random.shuffle(train_HDFS)
        train_HDFS = train_HDFS[:SRC_KEEP]
        print("    HDFS downsampled to %s" % len(train_HDFS))

    split_stats("HDFS-train", train_HDFS)
    split_stats("BGL-train", train_BGL_labeled)
    split_stats("BGL-dev", dev_BGL)
    split_stats("BGL-test", test_BGL)

    print("\n[6/6] Build model and train...")
    glove_path = os.path.join(C.PROJECT_ROOT, "dataset", "glove.6B.300d.txt")
    _av = anchor_vectors(glove_path)
    if isinstance(_av, (tuple, list)):
        _ts = [x for x in _av if isinstance(x, (torch.Tensor, np.ndarray))]
        anchors = _ts[0] if _ts else _av[0]
    else:
        anchors = _av
    if not isinstance(anchors, torch.Tensor):
        anchors = torch.from_numpy(np.asarray(anchors, dtype=np.float32))

    model = LogWeaverModel(vocab, C.N_PROTOTYPES, C.D_PROTO, C.LSTM_HIDDENS).to(device)
    model.init_anchors(anchors)
    print("    Model created")

    optimizer = torch.optim.Adam(model.parameters(), lr=C.LR, weight_decay=1e-4)
    class_weight = torch.tensor([1.0, 5.0]).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weight)

    train_data = train_HDFS + train_BGL_labeled
    _tgt_pos = [i for i in train_BGL_labeled if i.label == 'Anomalous']
    _neg = [i for i in train_data if i.label == 'Normal']
    if _tgt_pos:
        repeat = max(1, int(POS_RATIO * len(_neg) / ((1 - POS_RATIO) * len(_tgt_pos))) - 1)
        repeat = min(repeat, MAX_REPEAT)
        train_data = train_data + _tgt_pos * repeat
        print("    target positives repeated %d times" % repeat)
    n_pos_after = sum(1 for i in train_data if i.label == 'Anomalous')
    print("    total train: %s (pos %s, %.1f%%)" % (
        len(train_data), n_pos_after, 100.0 * n_pos_after / len(train_data)))

    if SAVE_CKPT:
        os.makedirs(CKPT_DIR, exist_ok=True)

    best_dev_f1, best_state, best_epoch = -1.0, None, -1
    any_dev_f1, any_state, any_epoch = -1.0, None, -1
    epochs_since_best = 0

    for epoch in range(C.EPOCHS):
        corr_scale = C.CORR_SCALE_MAX * min(1.0, (epoch + 1) / C.CORR_WARMUP_EPOCHS)
        model.router.set_corr_scale(corr_scale)
        tau = max(tau_min, C.TAU_START * (0.1 ** (epoch / max(1, C.EPOCHS - 1))))
        model.router.set_temperature(tau)
        model.train()
        total_loss, nb, t0 = 0.0, 0, time.time()

        for batch in data_iter(train_data, C.BATCH_SIZE, shuffle=True):
            event_ids, masks, action_vecs, state_vecs = prepare_batch(batch, vocab)
            event_ids = event_ids.to(device)
            masks = masks.to(device)
            action_vecs = action_vecs.to(device)
            state_vecs = state_vecs.to(device)
            tmpl_embs = make_tmpl_embs(event_ids, device, EMB_T)

            logits, alpha, loss_align = model(
                event_ids, tmpl_embs, action_vecs, state_vecs, masks)
            labels = torch.tensor([0 if i.label == 'Normal' else 1 for i in batch],
                                  device=device)
            loss_det = criterion(logits, labels)
            loss = loss_det + loss_align + LAMBDA_G * model.gate_pen
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss_det.item()
            nb += 1

        # Reset dead prototypes only during warmup.
        n_reset = 0
        if epoch < PROTO_RESET_EPOCHS:
            n_reset = model.reset_dead_prototypes(
                threshold=DEAD_THRESHOLD, max_reset=MAX_RESET_PER_EPOCH)
        if n_reset:
            print("    [reset] reset %s dead prototypes" % n_reset)

        ep_used = model.last_used_proto
        ep_entropy = model.last_entropy
        ep_alpha_max = model.last_alpha_max
        ep_gate = model.last_gate
        ep_std = model.last_proto_std
        ep_mind = model.last_proto_mindist
        ep_fb = model.last_fallback_rate
        ep_agree = getattr(model, 'last_prior_agree', 0.0)
        ep_eff = math.exp(ep_entropy)

        print("  [diag] proto_std=%.4f proto_mindist=%.3f used=%s alpha_max=%.3f "
              "fallback=%.1f%% gate=%.3f cluster=%.4f rep=%.4f entropy=%.3f "
              "eff=%.2f prior_agree=%.3f" % (
                  ep_std, ep_mind, ep_used, ep_alpha_max, 100.0 * ep_fb,
                  ep_gate, model.last_cluster, model.last_rep,
                  ep_entropy, ep_eff, ep_agree))

        # 仅在打印前转成标量，避免带梯度 Tensor 直接转 float 的警告。
        print("  [loss] det=%.4f align=%.4f H=%.3f/%.3f hbonus=%.4f tau=%.3f corr=%.3f" % (
            scalar_value(total_loss) / max(nb, 1),
            scalar_value(loss_align),
            scalar_value(ep_entropy),
            scalar_value(model.last_h_target),
            scalar_value(model.last_h_bonus),
            scalar_value(tau),
            scalar_value(corr_scale)))

        dev_m = evaluate_model(model, dev_BGL, vocab, device, EMB_T,
                               C.BATCH_SIZE, 0.5, want_scores=True)
        diag_proto_usage(torch.from_numpy(dev_m['alpha_mean']),
                         gate=dev_m['gate_mean'], tag="dev_ep%s" % (epoch + 1))
        print("Epoch %s/%s: Loss=%.4f, Time=%.1fs | DEV P=%.2f%% R=%.2f%% F1=%.2f%% "
              "| AUROC=%.4f AUPRC=%.4f" % (
                  epoch + 1, C.EPOCHS, total_loss / max(nb, 1), time.time() - t0,
                  dev_m['precision'] * 100, dev_m['recall'] * 100,
                  dev_m['f1'] * 100, dev_m['auroc'], dev_m['auprc']))

        t_m = None
        if EVAL_TEST_EACH_EPOCH:
            t_m = evaluate_model(model, test_BGL, vocab, device, EMB_T,
                                 C.BATCH_SIZE, 0.5, want_scores=True)
            flag = ""
            if t_m['f1'] < 1.2 * TRIVIAL_F1:
                flag = "  <-- [warn] below 1.2x trivial F1"
            print("    [test] P=%.2f%% R=%.2f%% F1=%.2f%% | AUROC=%.4f AUPRC=%.4f%s" % (
                t_m['precision'] * 100, t_m['recall'] * 100, t_m['f1'] * 100,
                t_m['auroc'], t_m['auprc'], flag))

        diag_scores("dev", dev_m['probs'], dev_m['ys'])
        if t_m is not None:
            diag_scores("test", t_m['probs'], t_m['ys'])

        improved = dev_m['f1'] > best_dev_f1 + 1e-9
        qualified = (ep_used >= MIN_USED) and (ep_entropy >= MIN_ENTROPY)

        if SELECT_ON_DEV and improved:
            any_dev_f1, any_epoch = dev_m['f1'], epoch + 1
            any_state = {k: v.detach().cpu().clone()
                         for k, v in model.state_dict().items()}
            if qualified:
                best_dev_f1, best_epoch = dev_m['f1'], epoch + 1
                best_state = any_state
                epochs_since_best = 0
                print("    [selected] ep%s dev F1=%.2f%%" % (
                    epoch + 1, dev_m['f1'] * 100))
            else:
                print("    [stored] ep%s dev F1=%.2f%% but unqualified" % (
                    epoch + 1, dev_m['f1'] * 100))
                epochs_since_best = 0
        else:
            epochs_since_best += 1

        if SAVE_CKPT:
            torch.save({"epoch": epoch + 1, "model": model.state_dict(),
                        "dev_f1": dev_m['f1'], "used": ep_used,
                        "entropy": ep_entropy},
                       os.path.join(CKPT_DIR, "ep%s.pt" % (epoch + 1)))

        if epochs_since_best >= PATIENCE:
            print("    [early stop] no improvement for %s epochs" % PATIENCE)
            break

    if best_state is not None:
        model.load_state_dict(best_state)
        print("\n>>> Best epoch %s (DEV F1=%.2f%%)" % (best_epoch, best_dev_f1 * 100))
    elif any_state is not None:
        model.load_state_dict(any_state)
        print("\n>>> Fallback to epoch %s (DEV F1=%.2f%%)" % (any_epoch, any_dev_f1 * 100))
    else:
        print("\n>>> No checkpoint, using last epoch")

    # ===== 保存最终选中的模型（best / fallback / last 三选一）=====
    os.makedirs(CKPT_DIR, exist_ok=True)
    save_epoch = best_epoch if best_state is not None else (
        any_epoch if any_state is not None else C.EPOCHS)
    torch.save({"epoch": save_epoch, "model": model.state_dict()},
               os.path.join(CKPT_DIR, "best.pt"))
    print("[save] final model -> %s/best.pt (epoch %s)" % (CKPT_DIR, save_epoch))

    thr = 0.5
    if CALIBRATE_ON_DEV:
        dev_cal = evaluate_model(model, dev_BGL, vocab, device, EMB_T,
                                 C.BATCH_SIZE, 0.5, want_scores=True)
        thr, _ = best_threshold_on_dev(dev_cal)

    final = evaluate_model(model, test_BGL, vocab, device, EMB_T,
                           C.BATCH_SIZE, thr, want_scores=True)
    diag_proto_usage(torch.from_numpy(final['alpha_mean']),
                     gate=final['gate_mean'], tag="final_test")
    print("\nHDFS -> BGL final TEST (thr=%.4f): P=%.2f%% R=%.2f%% F1=%.2f%% "
          "| AUROC=%.4f AUPRC=%.4f" % (
              thr, final['precision'] * 100, final['recall'] * 100,
              final['f1'] * 100, final['auroc'], final['auprc']))

    # >>> ROC 分数落盘（新增，仅此一处调用）
    dump_scores(final['probs'], final['ys'], DUMP_TAG, DUMP_DIR)

    dev_final = evaluate_model(model, dev_BGL, vocab, device, EMB_T,
                               C.BATCH_SIZE, 0.5, want_scores=True)
    bt, bf1 = best_threshold_on_dev(dev_final)
    tt = evaluate_model(model, test_BGL, vocab, device, EMB_T, C.BATCH_SIZE, bt)
    print("[diag] dev best thr=%.4f (dev F1=%.2f%%) -> test F1=%.2f%%" % (
        bt, bf1 * 100, tt['f1'] * 100))
    diag_scores("dev", dev_final['probs'], dev_final['ys'])
    diag_scores("test", final['probs'], final['ys'])


if __name__ == '__main__':
    main()

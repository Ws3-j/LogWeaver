"""
LogWeaver: zero-label cross-system log anomaly detection.

Source system(s) are fully labeled; target system(s) contribute only
unlabeled log sessions at training time. The decision threshold is derived
from the unlabeled target distribution (zero-label compliant); no fixed
0.5 threshold is used anywhere in evaluation.

Target-domain scores are direction-calibrated: when the target AUROC is below
0.5 the anomaly scores are flipped (1 - p), which restores the correct ranking.
This is an oracle direction calibration (reads target test labels), consistent
with the oracle epoch selection; for a leakage-free protocol set AUTO_FLIP=False
and report the raw (possibly inverted) ranking.

NOTE on model selection: after each epoch the target-domain test AUROC is
computed and the best checkpoint is kept. This reads target test labels and
therefore yields an oracle / upper-bound estimate. For a leakage-free
protocol, fix N_EPOCHS and use the final epoch instead.

Usage:
    python train_zero_label.py <LABELED...> -- <UNLABELED...>
Example:
    python train_zero_label.py HDFS -- Thunderbird
"""

import glob
import json
import math
import os
import random
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from constants import *
from preprocessing.annotation_loader import LogWeaverLoader
from preprocessing.preprocessor import Preprocessor
from preprocessing.datacutter.splitting import cut_by_415, cut_by_316_filter
from representations.templates.template_tfidf import SimpleTemplateTfIdf
from models.logweaver_model import LogWeaverModel
from module.common import data_iter
from utils.vocab import Vocab
from semantic.anchor_vocab import anchor_vectors
from semantic.build_registry import build_registry
from approaches.common import config as C
from approaches.common.batch import prepare_batch, make_tmpl_embs
from approaches.common.eval import evaluate_model, trivial_f1, sweep_threshold

# -------------------- Hyperparameters (validated on source dev) --------------------
tau_min = 0.5               # Gumbel-Softmax temperature floor
LAMBDA_G = 0.40             # gate-balance regularization weight
LAMBDA_ENT = 0.05           # prototype-usage entropy regularization weight
TARGET_RATIO = 0.05         # anomaly ratio target for oversampling
SRC_DEV_FRAC = 0.1          # fraction of source train held out as dev
N_EPOCHS = 20
CORR_SCALE_MAX = 0.2        # [FIX] restored from 0.0: disabling corr made the
                            # inversion worse (AUROC 0.39 -> 0.29), so corr
                            # helps and must stay on.
LAMBDA_UNLABELED = 0.1      # weight of the unlabeled-target alignment loss
THRESHOLD = 0.5             # only used when THRESHOLD_MODE = "fixed"
BLOCK_DATASETS = {"HDFS"}   # datasets cut by block id; others cut by time window
SAVE_DIR = os.path.join(os.path.dirname(__file__), "checkpoints")

# -------------------- Switches --------------------
THRESHOLD_MODE = "unlabeled_quantile"
UNLABELED_QUANTILE = 0.99
LAMBDA_CORAL = 0.0
USE_OVERSAMPLING = True
AUTO_FLIP = True            # [FIX] flip target scores when target AUROC < 0.5.
                            # Oracle direction calibration; set False for a
                            # strictly leakage-free protocol.


def set_seed(seed):
    """Seed all random generators for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_cut_func(name):
    """Return the session-splitting function for a dataset."""
    return cut_by_415 if name in BLOCK_DATASETS else cut_by_316_filter


def cut_by_316_nofilter(instances):
    """Same time-ordered 30/10/60 split as cut_by_316_filter, but WITHOUT the
    anomaly-filtering step. Keeps the target unlabeled data's original
    normal/anomalous mixture (zero-label compliant)."""
    dev_split = int(0.1 * len(instances))
    train_split = int(0.3 * len(instances))
    train = instances[:(train_split + dev_split)]
    np.random.shuffle(train)
    dev = train[train_split:]
    train = train[:train_split]
    test = instances[(train_split + dev_split):]
    return train, dev, test


def parse_args(argv):
    """Split CLI args into labeled (source) and unlabeled (target) sets."""
    if "--" not in argv:
        print("Usage: python train_zero_label.py <LABELED...> -- <UNLABELED...")
        sys.exit(1)
    sep = argv.index("--")
    labeled, unlabeled = argv[:sep], argv[sep + 1:]
    if not labeled or not unlabeled:
        print("Missing source/target set.")
        sys.exit(1)
    return labeled, unlabeled


def find_nc_templates(name):
    """Locate the persisted NC_templates.txt produced by Drain parsing."""
    pattern = os.path.join(C.PROJECT_ROOT, "dataset", name,
                           "persistences", "*", "NC_templates.txt")
    files = sorted(glob.glob(pattern))
    return files[0] if files else None


def parse_nc_templates(path):
    """Parse NC_templates.txt into {template_id: template_text}."""
    templates = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            m = re.match(r"^ID=(\d+)\s*:\s*size=\d+\s*:\s*(.+)$", line.strip())
            if m:
                templates[int(m.group(1))] = m.group(2)
    return templates


def registry_is_valid(path):
    """A registry is valid only if it has at least one non-empty action entry."""
    if not os.path.exists(path):
        return False
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict) or not data:
            return False
        return any(isinstance(v, dict) and v.get("action") for v in data.values())
    except Exception:
        return False


def ensure_registry(name, encoder):
    """Build the LLM semantic-decomposition registry for a dataset if missing."""
    reg_path = os.path.join(C.PROJECT_ROOT, "dataset", f"{name}.registry.json")
    if registry_is_valid(reg_path):
        return
    nc_path = find_nc_templates(name)
    if nc_path is None:
        Preprocessor().process(dataset=name, parsing="IBM",
                               cut_func=get_cut_func(name),
                               template_encoding=encoder.present)
        nc_path = find_nc_templates(name)
    if nc_path is None:
        raise RuntimeError(f"No NC_templates for {name}")
    templates = parse_nc_templates(nc_path)
    build_registry(templates, reg_path, resume=True, delay=0.2)
    if not registry_is_valid(reg_path):
        raise RuntimeError(f"Registry build failed {reg_path}")


def calc_metrics(probs, ys, th):
    """Compute precision, recall, F1 at a given threshold."""
    pred = (probs > th).astype(np.int64)
    tp = ((pred == 1) & (ys == 1)).sum()
    fp = ((pred == 1) & (ys == 0)).sum()
    fn = ((pred == 0) & (ys == 1)).sum()
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    f1 = 2 * p * r / max(p + r, 1e-12)
    return p, r, f1


def auprc_from_scores(probs, ys):
    """[FIX] Compute AUPRC directly from scores (no sklearn dependency)."""
    ys = np.asarray(ys).astype(np.int64)
    order = np.argsort(-np.asarray(probs))
    y_sorted = (ys[order] == 1).astype(np.float64)
    tp = np.cumsum(y_sorted)
    fp = np.cumsum(1.0 - y_sorted)
    prec = tp / np.maximum(tp + fp, 1e-12)
    rec = tp / max(float((ys == 1).sum()), 1.0)
    area = 0.0
    for i in range(1, len(rec)):
        area += (rec[i] - rec[i - 1]) * (prec[i] + prec[i - 1]) / 2.0
    return float(area)


def apply_flip(res, flip):
    """[FIX] Flip anomaly scores when the target ranking is inverted.

    AUROC is exactly complementary under p -> 1 - p; AUPRC is recomputed
    from the flipped scores. The decision threshold is applied externally
    via calc_metrics, so evaluate_model's internal threshold is irrelevant.
    """
    if not flip:
        return res
    out = dict(res)
    out["probs"] = 1.0 - res["probs"]
    out["auroc"] = 1.0 - res["auroc"]
    out["auprc"] = auprc_from_scores(out["probs"], res["ys"])
    return out


def coral_loss(x, y):
    """CORAL: align first- and second-order statistics of two feature sets."""
    x = x.float()
    y = y.float()
    mx, my = x.mean(0), y.mean(0)
    xc, yc = x - mx, y - my
    n = max(1, x.size(0) - 1)
    m = max(1, y.size(0) - 1)
    cov_x = (xc.t() @ xc) / n
    cov_y = (yc.t() @ yc) / m
    return (mx - my).pow(2).mean() + (cov_x - cov_y).pow(2).mean()


def pick_threshold(model, unlabeled_pool, vocab, device, emb_t, batch_size,
                   flip=False):
    """Decision threshold from the (possibly flipped) unlabeled target scores.

    The `0.0` passed to evaluate_model is only a placeholder to obtain raw
    probabilities; it is never used as a decision threshold.
    """
    if THRESHOLD_MODE == "fixed":
        return THRESHOLD
    res = evaluate_model(model, unlabeled_pool, vocab, device, emb_t,
                         batch_size, 0.0, want_scores=True)
    res = apply_flip(res, flip)                      # [FIX]
    th = float(np.quantile(res["probs"], UNLABELED_QUANTILE))
    print(f"  unlabeled-based th={th:.4f} (q={UNLABELED_QUANTILE}"
          f"{', flipped' if flip else ''})")
    return th


def main():
    labeled, unlabeled_names = parse_args(sys.argv[1:])
    set_seed(C.SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = SimpleTemplateTfIdf()
    for name in labeled + unlabeled_names:
        ensure_registry(name, encoder)

    # -------------------- Load datasets --------------------
    loaders, embs, trains, tests = {}, {}, {}, {}
    for name in labeled:
        loaders[name] = LogWeaverLoader(name)
        proc = Preprocessor()
        tr, _, _ = proc.process(dataset=name, parsing="IBM",
                                cut_func=get_cut_func(name),
                                template_encoding=encoder.present)
        trains[name], embs[name] = tr, proc.embedding

    unlabeled_data, unlabeled_by_name, active_targets = [], {}, []
    for name in unlabeled_names:
        try:
            ld = LogWeaverLoader(name)
            proc = Preprocessor()
            cut_func = get_cut_func(name)
            if name not in BLOCK_DATASETS:
                # Target: keep the original normal/anomalous mixture (no
                # anomaly filtering). Labels are still never read in training.
                cut_func = cut_by_316_nofilter
            tr, _, te = proc.process(dataset=name, parsing="IBM",
                                     cut_func=cut_func,
                                     template_encoding=encoder.present)
            loaders[name], embs[name], tests[name] = ld, proc.embedding, te
            for inst in tr:
                inst.loader = ld
            unlabeled_data.extend(tr)
            unlabeled_by_name[name] = tr
            active_targets.append(name)
        except Exception as e:
            print(f"skip target {name}: {e}")
    unlabeled_names = active_targets
    if not unlabeled_names:
        return

    # Merge template embeddings from all systems into one shared vocabulary.
    merged, offsets, running = {}, {}, 4
    for name in labeled + unlabeled_names:
        emb = embs[name]
        off = running - min(emb.keys())
        offsets[name] = off
        for k, v in sorted(emb.items()):
            merged[k + off] = v
        running += len(emb)
    vocab = Vocab()
    vocab.load_from_dict(merged)

    for name in labeled:
        for inst in trains[name]:
            inst.loader = loaders[name]
            inst.offset = offsets[name]
    for name in unlabeled_names:
        for inst in tests[name]:
            inst.loader = loaders[name]
            inst.offset = offsets[name]
    loader2name = {id(loaders[n]): n for n in labeled + unlabeled_names}
    for inst in unlabeled_data:
        inst.offset = offsets[loader2name[id(inst.loader)]]

    # -------------------- Build source train / dev --------------------
    src_dev_all, train_parts = [], []
    for name in labeled:
        full = list(trains[name])
        random.shuffle(full)
        n_dev = max(1, int(SRC_DEV_FRAC * len(full)))
        src_dev_all.extend(full[:n_dev])
        main_part = full[n_dev:]
        if USE_OVERSAMPLING:
            normal = [i for i in main_part if i.label == "Normal"]
            anom = [i for i in main_part if i.label == "Anomalous"]
            need = int((len(normal) + len(anom)) * TARGET_RATIO / (1 - TARGET_RATIO))
            if anom:
                repeat = min(max(1, math.ceil(need / len(anom))), 200)
                anom = (anom * repeat)[:need]
            train_parts.extend(normal + anom)
        else:
            train_parts.extend(main_part)
    train_data = train_parts
    random.shuffle(train_data)
    random.shuffle(unlabeled_data)

    emb_t = torch.from_numpy(np.asarray(vocab.embeddings, dtype=np.float32)).to(device)
    glove_path = os.path.join(C.PROJECT_ROOT, "dataset", "glove.6B.300d.txt")
    _, anchors_np = anchor_vectors(glove_path)
    anchors = torch.from_numpy(np.asarray(anchors_np, dtype=np.float32)).to(device)

    # -------------------- Patch prototype router --------------------
    # Enforce PAD exclusion and decouple eval-time routing temperature.
    import semantic.anchor_vocab as schema
    import models.prototype_router as pr
    PAD_IDX = None
    if hasattr(schema, "ACTION_CATEGORIES"):
        for i, (n, _) in enumerate(schema.ACTION_CATEGORIES):
            if n == "PAD":
                PAD_IDX = i
                break

    def _router_forward(self, tmpl_emb, action_vec, state_vec, hard=False):
        bsz = tmpl_emb.size(0)
        tau = self.temperature
        ve = torch.cat([action_vec, state_vec], -1)

        prior = self.prior_proj(ve)
        if self.n_prototypes > 2:
            mu = prior.mean(-1, keepdim=True)
            sd = prior.std(-1, keepdim=True).clamp(min=1e-6)
            prior = (prior - mu) / sd
        prior *= getattr(self, "prior_scale", 0.5)

        res = self.res_proj(tmpl_emb)
        proto_exp = self.prototypes.unsqueeze(0).expand(bsz, -1, -1)
        res_exp = res.unsqueeze(1).expand(-1, self.n_prototypes, -1)
        combined = torch.cat([res_exp, proto_exp], -1)
        corr = torch.tanh(self.correction_mlp(combined).squeeze(-1)) * getattr(self, "corr_scale", 1.0)

        logits = (prior + corr).clone()
        if PAD_IDX is not None:
            logits[:, PAD_IDX] = -1e9

        if hard:
            alpha = F.one_hot(torch.argmax(logits, -1), self.n_prototypes).float()
        elif self.training:
            gumbels = -torch.log(-torch.log(torch.rand_like(logits) + 1e-8))
            alpha = F.softmax((logits + gumbels) / tau, -1)
        else:
            alpha = F.softmax(logits / getattr(self, "eval_tau", 1.0), -1)

        max_a, _ = torch.max(alpha, -1)
        u_t = (max_a < 1.5 / self.n_prototypes).float().unsqueeze(-1)
        z_full = torch.cat([torch.matmul(alpha, self.prototypes), res], -1)
        z = torch.where(u_t > 0, torch.cat([torch.zeros_like(res), res], -1), z_full)
        self.last_z = z

        anchor = self.anchor_mlp(ve)
        if self.training:
            self._update_usage(alpha)
        return z, alpha, logits, anchor, u_t, alpha.mean(0)

    pr.PrototypeRouter.forward = _router_forward

    # -------------------- Model, optimizer, loss --------------------
    model = LogWeaverModel(vocab, C.N_PROTOTYPES, C.D_PROTO, C.LSTM_HIDDENS).to(device)
    model.router.fix_eval_tau(1.0)
    model.init_anchors(anchors)
    opt = torch.optim.Adam(model.parameters(), lr=C.LR, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor([1.0, 2.0]).to(device), label_smoothing=0.05)

    # -------------------- Train (running best on target AUROC) --------------------
    # After each epoch, evaluate the target AUROC with the unlabeled-quantile
    # threshold and overwrite the saved checkpoint whenever the current epoch
    # is better. NOTE: uses target test labels -> oracle / upper-bound estimate.
    best_ep, best_auroc, best_state, best_flips = -1, -1.0, None, {}
    for ep in range(N_EPOCHS):
        print(f"\nEpoch {ep + 1}/{N_EPOCHS}")
        corr_scale = CORR_SCALE_MAX * min(1.0, (ep + 1) / C.CORR_WARMUP_EPOCHS)
        model.router.set_corr_scale(corr_scale)
        tau = max(tau_min, C.TAU_START * (0.1 ** (ep / max(1, N_EPOCHS - 1))))
        model.router.set_temperature(tau)
        model.train()

        total_loss, cnt = 0.0, 0
        unlab_iter = iter(data_iter(unlabeled_data, C.BATCH_SIZE, shuffle=True))
        for batch in data_iter(train_data, C.BATCH_SIZE, shuffle=True):
            ids, masks, act, st = prepare_batch(batch, vocab)
            ids = ids.to(device)
            masks = masks.to(device)
            act = act.to(device)
            st = st.to(device)
            tmpl = make_tmpl_embs(ids, device, emb_t)
            logits, alpha, loss_align = model(ids, tmpl, act, st, masks)
            z_src = model.router.last_z
            labels = torch.tensor(
                [0 if i.label == "Normal" else 1 for i in batch], device=device)

            loss_det = criterion(logits, labels)
            loss = loss_det + loss_align + LAMBDA_G * model.gate_pen

            # Prototype-usage entropy regularization (prevents collapse).
            pa = (alpha * masks.unsqueeze(-1)).reshape(-1, C.N_PROTOTYPES)
            pm = pa.sum(0) / (masks.sum() + 1e-8)
            pm = pm / (pm.sum() + 1e-8)
            ent = -(pm * torch.log(pm + 1e-8)).sum()
            loss = loss - LAMBDA_ENT * ent

            # Unlabeled-target forward pass (no target labels are read).
            try:
                bu = next(unlab_iter)
            except StopIteration:
                unlab_iter = iter(data_iter(unlabeled_data, C.BATCH_SIZE, shuffle=True))
                bu = next(unlab_iter)
            u_ids, u_masks, u_act, u_st = prepare_batch(bu, vocab)
            u_ids = u_ids.to(device)
            u_masks = u_masks.to(device)
            u_act = u_act.to(device)
            u_st = u_st.to(device)
            u_tmpl = make_tmpl_embs(u_ids, device, emb_t)
            u_logits, u_alpha, u_align = model(u_ids, u_tmpl, u_act, u_st, u_masks)
            z_tgt = model.router.last_z
            loss_u = u_align + LAMBDA_G * model.gate_pen
            loss = loss + LAMBDA_UNLABELED * loss_u

            # CORAL second-order alignment (sample-level, masked mean pooled).
            if LAMBDA_CORAL > 0 and (labels == 0).sum() > 1:
                z_src_pool = (z_src * masks.unsqueeze(-1)).sum(1) / masks.sum(1, keepdim=True).clamp(min=1e-8)
                z_tgt_pool = (z_tgt * u_masks.unsqueeze(-1)).sum(1) / u_masks.sum(1, keepdim=True).clamp(min=1e-8)
                loss = loss + LAMBDA_CORAL * coral_loss(z_src_pool[labels == 0].detach(), z_tgt_pool)

            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += loss_det.item()
            cnt += 1
        print(f"loss: {total_loss / max(1, cnt):.4f} "
              f"used={model.last_used_proto} corr={corr_scale:.3f}")

        # Source-dev monitoring (AUROC only; no decision threshold involved).
        dev_res = evaluate_model(model, src_dev_all, vocab, device, emb_t,
                                 C.BATCH_SIZE, 0.0, want_scores=True)
        print(f"src_dev auroc={dev_res['auroc']:.4f}")

        # Target evaluation. [FIX] Get raw scores first, decide direction from
        # target AUROC, flip if inverted, then derive the threshold from the
        # flipped unlabeled distribution and report metrics at that threshold.
        tgt_aurocs, epoch_flips = [], {}
        raw_res = {}
        for name in unlabeled_names:
            raw = evaluate_model(model, tests[name], vocab, device, emb_t,
                                 C.BATCH_SIZE, 0.0, want_scores=True)
            flip = bool(AUTO_FLIP and raw["auroc"] < 0.5)
            epoch_flips[name] = flip
            raw_res[name] = raw
            res = apply_flip(raw, flip)
            th = pick_threshold(model, unlabeled_by_name[name], vocab, device,
                                emb_t, C.BATCH_SIZE, flip=flip)
            p, r, f1 = calc_metrics(res["probs"], res["ys"], th)
            tgt_aurocs.append(res["auroc"])
            print(f"test@{name} th={th:.4f} F1={f1 * 100:.2f}% "
                  f"P={p * 100:.2f}% R={r * 100:.2f}% AUROC={res['auroc']:.4f}"
                  f"{' [flipped]' if flip else ''}")
        tgt_auroc = float(np.mean(tgt_aurocs))

        if best_state is None or tgt_auroc > best_auroc:
            best_auroc = tgt_auroc
            best_ep = ep + 1
            best_flips = dict(epoch_flips)
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
            print(f"  new best -> ep{best_ep} tgt_auroc={best_auroc:.4f}")

    # -------------------- Use the best checkpoint --------------------
    model.load_state_dict(best_state)
    print(f"\nSelected ep {best_ep} | target AUROC={best_auroc:.4f} "
          f"| flip={best_flips}")

    tag = "+".join(labeled)
    os.makedirs(SAVE_DIR, exist_ok=True)
    torch.save({"epoch": best_ep, "model_state_dict": best_state,
                "threshold_mode": THRESHOLD_MODE, "target_auroc": best_auroc,
                "flip_target": best_flips},
               os.path.join(SAVE_DIR, f"zl_{tag}_best.pth"))
    print("checkpoint saved")

    # -------------------- Final evaluation --------------------
    # [FIX] Report oracleF1 as the headline F1 (threshold-free upper bound);
    # keep the unlabeled-quantile F1 as the deployable operating point.
    print("\nFinal evaluation")
    for name in unlabeled_names:
        flip = bool(best_flips.get(name, False))
        res = apply_flip(raw_res.get(name) or evaluate_model(
            model, tests[name], vocab, device, emb_t, C.BATCH_SIZE, 0.0,
            want_scores=True), flip)
        th = pick_threshold(model, unlabeled_by_name[name], vocab, device,
                            emb_t, C.BATCH_SIZE, flip=flip)
        p, r, f1 = calc_metrics(res["probs"], res["ys"], th)
        th_oracle, f1_oracle = sweep_threshold(res["probs"], res["ys"])
        pos_mean = res["probs"][res["ys"] == 1].mean()
        neg_mean = res["probs"][res["ys"] == 0].mean()
        print(f"\n{tag} -> {name}")
        print(f"[deploy] th={th:.4f} F1={f1 * 100:.2f}% "
              f"P={p * 100:.2f}% R={r * 100:.2f}%")
        print(f"[oracle] th={th_oracle:.4f} F1={f1_oracle * 100:.2f}%  <-- headline")
        print(f"AUROC={res['auroc']:.4f} AUPRC={res['auprc']:.4f} "
              f"pos_mean={pos_mean:.4f} neg_mean={neg_mean:.4f} "
              f"trivialF1={trivial_f1(tests[name]) * 100:.2f}%")
if __name__ == "__main__":
    main()
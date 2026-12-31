"""Evaluation metrics and diagnostics."""
import numpy as np
import torch


def compute_auc(probs, ys):
    probs = np.asarray(probs, dtype=np.float64).ravel()
    ys = np.asarray(ys, dtype=np.int64).ravel()
    n_pos = float((ys == 1).sum())
    n_neg = float((ys == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan"), float("nan")
    order = np.argsort(probs, kind="mergesort")
    sp = probs[order]
    ranks = np.empty(len(probs), dtype=np.float64)
    i = 0
    while i < len(sp):
        j = i
        while j + 1 < len(sp) and sp[j + 1] == sp[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    auroc = (ranks[ys == 1].sum() - n_pos * (n_pos + 1.0) / 2.0) / (n_pos * n_neg)
    desc = np.argsort(-probs, kind="mergesort")
    y = ys[desc]
    tp = np.cumsum(y == 1).astype(np.float64)
    prec = tp / np.arange(1, len(y) + 1, dtype=np.float64)
    rec = tp / n_pos
    rec_prev = np.concatenate(([0.0], rec[:-1]))
    auprc = float(np.sum((rec - rec_prev) * prec))
    return float(auroc), auprc


def sweep_threshold(probs, ys, n_grid=200):
    probs = np.asarray(probs).ravel()
    ys = np.asarray(ys).ravel()
    best_t, best_f1 = 0.5, -1.0
    for t in np.unique(np.quantile(probs, np.linspace(0.0, 1.0, n_grid))):
        pred = (probs > t).astype(np.int64)
        tp = float(((pred == 1) & (ys == 1)).sum())
        fp = float(((pred == 1) & (ys == 0)).sum())
        fn = float(((pred == 0) & (ys == 1)).sum())
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)
    return best_t, best_f1


def best_threshold_on_dev(dev):
    p, y = dev['probs'], dev['ys']
    grid = np.unique(np.round(np.quantile(p, np.linspace(0.5, 0.9995, 200)), 6))
    best_t, best_f1 = 0.5, -1.0
    for t in grid:
        pred = (p > t).astype(int)
        tp = int(((pred == 1) & (y == 1)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        prec = tp / (tp + fp) if tp + fp > 0 else 0
        rec = tp / (tp + fn) if tp + fn > 0 else 0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)
    return best_t, best_f1


def diag_scores(name, probs, ys):
    probs = np.asarray(probs).ravel()
    ys = np.asarray(ys).ravel()
    q = np.percentile(probs, [1, 5, 25, 50, 75, 95, 99])
    print("    [%s-score] n=%d pos=%d | pos_mean=%.4f neg_mean=%.4f"
          % (name, len(probs), int((ys == 1).sum()),
             probs[ys == 1].mean(), probs[ys == 0].mean()))
    print("       p1/5/25/50/75/95/99 = %s" % " ".join("%.4f" % v for v in q))
    t, f1 = sweep_threshold(probs, ys)
    print("       [上限] 本集最优阈值=%.4f -> F1=%.2f%%" % (t, f1 * 100))
    return t, f1


def split_stats(name, data):
    lens = np.array([len(i.sequence) for i in data], dtype=np.float64)
    print("    [%s] n=%d seq_len mean=%.1f p50=%.0f p95=%.0f max=%.0f"
          % (name, len(data), lens.mean(), np.percentile(lens, 50),
             np.percentile(lens, 95), lens.max()))


def evaluate_model(model, test_data, vocab, device, emb_t, batch_size=64,
                   threshold=0.5, want_scores=False):
    from module.common import data_iter
    from approaches.common.batch import prepare_batch, make_tmpl_embs

    model.eval()
    TP = TN = FP = FN = 0
    all_p, all_y, all_alpha, all_gate = [], [], [], []
    with torch.no_grad():
        for batch in data_iter(test_data, batch_size, shuffle=False):
            event_ids, masks, action_vecs, state_vecs = prepare_batch(batch, vocab)
            event_ids = event_ids.to(device)
            masks = masks.to(device)
            action_vecs = action_vecs.to(device)
            state_vecs = state_vecs.to(device)
            tmpl_embs = make_tmpl_embs(event_ids, device, emb_t)
            logits, alpha, _ = model(
                event_ids, tmpl_embs, action_vecs, state_vecs, masks)
            p = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
            preds = (p > threshold).astype(int)
            if want_scores:
                all_p.append(p)
                all_y.append(np.array([1 if i.label == 'Anomalous' else 0
                                       for i in batch], dtype=np.int64))
                _a = alpha.detach().cpu().numpy().astype(np.float64)
                _mk = masks.detach().cpu().numpy() > 0.5
                all_alpha.append(_a[_mk])
                _g = model.last_gate
                all_gate.append(float(_g.detach()) if hasattr(_g, 'detach') else float(_g))
            for inst, pred in zip(batch, preds):
                y = 1 if inst.label == 'Anomalous' else 0
                if pred == 1 and y == 1:
                    TP += 1
                elif pred == 0 and y == 0:
                    TN += 1
                elif pred == 1 and y == 0:
                    FP += 1
                elif pred == 0 and y == 1:
                    FN += 1
    precision = TP / (TP + FP) if (TP + FP) > 0 else 0
    recall = TP / (TP + FN) if (TP + FN) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    out = {'precision': precision, 'recall': recall, 'f1': f1,
           'TP': TP, 'TN': TN, 'FP': FP, 'FN': FN}
    if want_scores and all_p:
        probs = np.concatenate(all_p)
        ys = np.concatenate(all_y)
        out['probs'], out['ys'] = probs, ys
        out['auroc'], out['auprc'] = compute_auc(probs, ys)
        out['alpha_mean'] = np.concatenate(all_alpha, axis=0).mean(axis=0)
        out['gate_mean'] = float(np.mean(all_gate)) if all_gate else 0.0
    return out


def trivial_f1(test_data):
    n = len(test_data)
    pos = sum(1 for i in test_data if i.label == 'Anomalous')
    if n == 0 or pos == 0:
        return 0.0
    pr = pos / n
    return 2 * pr * 1.0 / (pr + 1.0)


def diag_proto_usage(alpha, gate=None, tag=""):
    if alpha is None:
        return
    with torch.no_grad():
        a = alpha.detach().float() if hasattr(alpha, 'detach') else torch.from_numpy(
            np.asarray(alpha, np.float32))
        if a.dim() == 1:
            p = a / (a.sum() + 1e-9)
        elif a.dim() == 2:
            p = a.mean(dim=0)
            p = p / (p.sum() + 1e-9)
        else:
            p = a.mean(dim=tuple(range(a.dim() - 1)))
            p = p / (p.sum() + 1e-9)
        ent = -(p * (p + 1e-9).clamp_min(1e-9).log()).sum()
        eff = float(torch.exp(ent))
        k = min(5, p.numel())
        topk = p.topk(k)
        top_str = ", ".join("#%s:%.3f" % (int(i), float(v))
                            for i, v in zip(topk.indices, topk.values))
        line = "[DIAG][%s] eff=%.2f alpha_max=%.3f alpha_min=%.4f top%s=%s" % (
            tag, eff, float(p.max()), float(p.min()), k, top_str)
        if gate is not None:
            gv = float(gate.detach().mean()) if hasattr(gate, 'detach') else float(gate)
            line += " gate_mean=%.3f" % gv
        print(line)


def calc_metrics(probs, ys, th):
    """Precision, recall, F1 at a given threshold."""
    probs = np.asarray(probs).ravel()
    ys = np.asarray(ys).ravel()
    pred = (probs > th).astype(np.int64)
    tp = int(((pred == 1) & (ys == 1)).sum())
    fp = int(((pred == 1) & (ys == 0)).sum())
    fn = int(((pred == 0) & (ys == 1)).sum())
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    f1 = 2 * p * r / max(p + r, 1e-12)
    return float(p), float(r), float(f1)


def auprc_from_scores(probs, ys):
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

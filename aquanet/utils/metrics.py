"""Metrics shared by the trainer and the evaluator.

Two ECE implementations existed in the original codebase and are kept distinct here:
`ece` is the cheap one the trainer writes into every run record, `ece_bins` is the one the
evaluation suite uses and additionally returns the reliability bins. They agree to within
5e-4 on all ten models in the study; the paper quotes `ece_bins` throughout because it is
the source that also carries the fitted temperature.
"""
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             confusion_matrix, roc_auc_score, brier_score_loss)


def compute_metrics(y_true, y_pred, target_names=None):
    acc = accuracy_score(y_true, y_pred)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, average=None, zero_division=0)
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average='macro', zero_division=0)
    _, _, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average='weighted', zero_division=0)
    per_class = {}
    if target_names:
        for i, name in enumerate(target_names):
            per_class[name] = {'precision': float(precision[i]), 'recall': float(recall[i]),
                               'f1': float(f1[i]), 'support': int(support[i])}
    return {'accuracy': float(acc), 'macro_precision': float(macro_p),
            'macro_recall': float(macro_r), 'macro_f1': float(macro_f1),
            'weighted_f1': float(weighted_f1), 'per_class': per_class,
            'confusion_matrix': confusion_matrix(y_true, y_pred).tolist()}


def ece(prob, y, bins=15):
    """Expected calibration error, equal-width confidence bins. Scalar only."""
    conf, pred = prob.max(1)
    val = 0.0
    for lo in torch.linspace(0, 1, bins + 1)[:-1]:
        m = (conf > lo) & (conf <= lo + 1 / bins)
        if m.any():
            val += m.float().mean() * abs(pred[m].eq(y[m]).float().mean() - conf[m].mean())
    return float(val)


def ece_bins(prob, y, bins=15):
    """Expected calibration error plus the per-bin reliability records."""
    conf, pred = prob.max(1)
    acc = pred.eq(y).float()
    e, rows = 0.0, []
    for lo in np.linspace(0, 1, bins + 1)[:-1]:
        m = (conf > lo) & (conf <= lo + 1 / bins)
        if m.any():
            a, c, w = float(acc[m].mean()), float(conf[m].mean()), float(m.float().mean())
            e += w * abs(a - c)
            rows.append({'bin_lo': float(lo), 'n': int(m.sum()), 'accuracy': a,
                         'confidence': c})
    return float(e), rows


def temperature_scale(val_logp, val_y):
    """Fit one temperature on VALIDATION only. Fitting on test would be selection on test."""
    logT = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([logT], lr=0.1, max_iter=100)

    def closure():
        opt.zero_grad()
        loss = F.nll_loss(torch.log_softmax(val_logp / logT.exp(), 1), val_y)
        loss.backward()
        return loss
    opt.step(closure)
    return float(logT.exp().item())


def risk_coverage(prob, y):
    """Selective prediction: AURC plus accuracy at fixed coverage."""
    conf, pred = prob.max(1)
    order = torch.argsort(conf, descending=True)
    correct = pred[order].eq(y[order]).float().numpy()
    n = len(correct)
    cum = np.cumsum(correct)
    cov = np.arange(1, n + 1) / n
    risk = 1 - cum / np.arange(1, n + 1)
    at = {}
    for c in (0.8, 0.9, 0.95, 1.0):
        k = max(1, int(round(c * n)))
        at[f'acc@cov{int(c * 100)}'] = float(cum[k - 1] / k)
    trapz = np.trapezoid if hasattr(np, 'trapezoid') else np.trapz
    return {'aurc': float(trapz(risk, cov)), **at,
            'curve': [{'coverage': float(cov[i]), 'risk': float(risk[i])}
                      for i in range(0, n, max(1, n // 100))]}


def binary_metrics(prob, y):
    """clean(0) against contaminated(1..6).

    The false-clean rate -- contaminated water reported as clean -- is the error that
    matters for a screening application, so it is reported explicitly rather than left to
    be derived from sensitivity.
    """
    p_contam = 1 - prob[:, 0]
    truth = (y > 0).numpy().astype(int)
    pred = (prob.argmax(1) > 0).numpy().astype(int)
    tp = int(((pred == 1) & (truth == 1)).sum())
    fn = int(((pred == 0) & (truth == 1)).sum())
    tn = int(((pred == 0) & (truth == 0)).sum())
    fp = int(((pred == 1) & (truth == 0)).sum())
    out = {'tp': tp, 'fn': fn, 'tn': tn, 'fp': fp,
           'sensitivity_contaminated': tp / max(1, tp + fn),
           'specificity_clean': tn / max(1, tn + fp),
           'false_clean_rate': fn / max(1, tp + fn),
           'n_clean': int((truth == 0).sum()),
           'n_contaminated': int((truth == 1).sum())}
    try:
        out['auroc'] = float(roc_auc_score(truth, p_contam.numpy()))
        out['brier'] = float(brier_score_loss(truth, p_contam.numpy()))
    except ValueError:
        out['auroc'] = out['brier'] = None
    out['note'] = (f"only {out['n_clean']} clean images in the test split; specificity and "
                   f"AUROC carry wide CIs and must be reported with them")
    return out

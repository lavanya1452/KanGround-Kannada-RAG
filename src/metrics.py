# -*- coding: utf-8 -*-
"""Evaluation metrics with grouped bootstrap confidence intervals."""
from __future__ import annotations
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, precision_score, recall_score


def recall_at_k(ranked_ids, gold_ids, k):
    return float(any(g in ranked_ids[:k] for g in gold_ids))


def mrr(ranked_ids, gold_ids, k=10):
    for r, i in enumerate(ranked_ids[:k]):
        if i in gold_ids:
            return 1.0 / (r + 1)
    return 0.0


def best_threshold(y, s, metric="f1"):
    """Threshold on score s (predict 1 if s >= t) maximising F1 (or balanced accuracy)."""
    y, s = np.asarray(y), np.asarray(s)
    cands = np.unique(np.concatenate([s, [s.min() - 1e-9, s.max() + 1e-9]]))
    best, bt = -1, None
    for t in cands:
        p = (s >= t).astype(int)
        if metric == "f1":
            v = f1_score(y, p, zero_division=0)
        else:
            tpr = p[y == 1].mean() if (y == 1).any() else 0
            tnr = 1 - p[y == 0].mean() if (y == 0).any() else 0
            v = (tpr + tnr) / 2
        if v > best:
            best, bt = v, t
    return float(bt)


def detection_report(y, s, thr):
    y, s = np.asarray(y), np.asarray(s)
    p = (s >= thr).astype(int)
    return dict(AUROC=roc_auc_score(y, s), AUPRC=average_precision_score(y, s),
                F1=f1_score(y, p, zero_division=0), Precision=precision_score(y, p, zero_division=0),
                Recall=recall_score(y, p, zero_division=0),
                FPR=float(p[y == 0].mean()) if (y == 0).any() else float("nan"))


def grouped_bootstrap(groups, fn, n=1000, seed=0):
    """Percentile CI of fn(idx) where idx resamples whole groups (questions) with replacement."""
    rng = np.random.default_rng(seed)
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    pos = {g: np.where(groups == g)[0] for g in uniq}
    vals = []
    for _ in range(n):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([pos[g] for g in pick])
        try:
            vals.append(fn(idx))
        except ValueError:          # e.g. a resample with a single class for AUROC
            continue
    vals = np.asarray(vals)
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)), vals

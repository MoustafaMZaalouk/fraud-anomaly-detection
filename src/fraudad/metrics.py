import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def recall_at_k(y, score, k):
    """Share of all frauds found among the k highest-scored transactions."""
    y = np.asarray(y)
    order = np.argsort(-np.asarray(score), kind="stable")[:k]
    return float(y[order].sum() / max(y.sum(), 1))


def precision_at_k(y, score, k):
    y = np.asarray(y)
    order = np.argsort(-np.asarray(score), kind="stable")[:k]
    return float(y[order].mean())


def bootstrap_ap(y, score, n=300, seed=0):
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    score = np.asarray(score)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].sum() == 0:
            continue
        vals.append(average_precision_score(y[idx], score[idx]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def score_all(y, score, budget):
    return {
        "average_precision": float(average_precision_score(y, score)),
        "roc_auc": float(roc_auc_score(y, score)),
        f"recall_at_{budget}": recall_at_k(y, score, budget),
        f"precision_at_{budget}": precision_at_k(y, score, budget),
    }

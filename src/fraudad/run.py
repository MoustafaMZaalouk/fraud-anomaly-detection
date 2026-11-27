import argparse
import json
from pathlib import Path

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import ensure_data, load
from .metrics import bootstrap_ap, score_all

SEEDS = [0, 1, 2]
BUDGET = 200
FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]
METHODS = ["isolation_forest_unsupervised", "logreg_balanced", "lightgbm"]


def time_split(df, train_frac=0.7):
    cut = int(len(df) * train_frac)
    return df.iloc[:cut], df.iloc[cut:]


def fit_score(method, train, test, seed):
    X, y = train[FEATURES].to_numpy(), train["Class"].to_numpy()
    Xt = test[FEATURES].to_numpy()
    if method == "isolation_forest_unsupervised":
        # labels are NOT used: trained on all training transactions as if unlabeled
        m = IsolationForest(n_estimators=100, max_samples=4096, random_state=seed, n_jobs=1).fit(X)
        return -m.score_samples(Xt)
    if method == "logreg_balanced":
        m = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000, random_state=seed))
        return m.fit(X, y).predict_proba(Xt)[:, 1]
    if method == "lightgbm":
        m = LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=31, min_child_samples=20,
                           subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=seed,
                           n_jobs=1, verbose=-1)
        return m.fit(X, y).predict_proba(Xt)[:, 1]
    raise ValueError(method)


def run(seeds=SEEDS, subsample=None, out_dir="results", data_dir="data", df=None):
    if df is None:
        ensure_data(data_dir)
        df = load(data_dir)
    if subsample:
        df = df.sample(n=subsample, random_state=0).sort_values("Time", kind="stable").reset_index(drop=True)
    train, test = time_split(df)
    budget = BUDGET if not subsample else max(20, int(BUDGET * subsample / len(df.index) * 5))
    ytest = test["Class"].to_numpy()
    res = {}
    for m in METHODS:
        per = [score_all(ytest, fit_score(m, train, test, s), budget) for s in seeds]
        keys = per[0].keys()
        entry = {k: {"mean": round(float(np.mean([p[k] for p in per])), 4),
                     "std_over_seeds": round(float(np.std([p[k] for p in per], ddof=1)) if len(per) > 1 else 0.0, 4)}
                 for k in keys}
        entry["per_seed_average_precision"] = [round(p["average_precision"], 4) for p in per]
        lo, hi = bootstrap_ap(ytest, fit_score(m, train, test, seeds[0]), n=100 if subsample else 300)
        entry["average_precision_bootstrap95_seed0"] = [round(lo, 4), round(hi, 4)]
        res[m] = entry
    result = {
        "dataset": "ULB credit card fraud (OpenML 'creditcard', September 2013, two days)",
        "n_rows_used": int(len(df)),
        "subsample_smoke_run": bool(subsample),
        "protocol": "chronological split: first 70% of transactions (by Time) train, last 30% test; fixed hyperparameters",
        "train": {"n": int(len(train)), "frauds": int(train["Class"].sum())},
        "test": {"n": int(len(test)), "frauds": int(ytest.sum())},
        "alert_budget_k": budget,
        "seeds": list(seeds),
        "results": res,
    }
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(result, indent=2))
    plot(result, out / "metrics.png")
    return result


def plot(result, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    k = result["alert_budget_k"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    names = list(result["results"])
    for ax, key, title in ((axes[0], "average_precision", "average precision (PR-AUC)"),
                           (axes[1], f"recall_at_{k}", f"recall in top {k} alerts")):
        v = [result["results"][n][key]["mean"] for n in names]
        e = [result["results"][n][key]["std_over_seeds"] for n in names]
        ax.barh(names, v, xerr=e, color="#4c78a8")
        ax.set_title(title, fontsize=9)
        ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subsample", type=int, default=None)
    ap.add_argument("--seeds", type=int, default=len(SEEDS))
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    r = run(SEEDS[: a.seeds], a.subsample, a.out)
    print(r["train"], r["test"])
    for m, s in r["results"].items():
        print(f"{m:30s} AP={s['average_precision']['mean']:.4f} rocauc={s['roc_auc']['mean']:.4f}")


if __name__ == "__main__":
    main()

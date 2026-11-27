import numpy as np
import pandas as pd
import pytest

from fraudad.data import SHA256, ensure_data, load, sha256_of
from fraudad.metrics import precision_at_k, recall_at_k
from fraudad.run import FEATURES, METHODS, run, time_split


def synthetic(n=6000, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.02).astype("int8")
    X = rng.normal(size=(n, len(FEATURES))).astype("float32")
    X[y == 1, :5] += 3.0
    df = pd.DataFrame(X, columns=FEATURES)
    df["Time"] = np.arange(n, dtype="float32")
    df["Class"] = y
    return df


def test_recall_precision_at_k_by_hand():
    y = np.array([1, 0, 1, 0, 0])
    s = np.array([0.9, 0.8, 0.7, 0.1, 0.0])
    assert recall_at_k(y, s, 2) == 0.5
    assert precision_at_k(y, s, 2) == 0.5
    assert recall_at_k(y, s, 3) == 1.0


def test_time_split_is_chronological_without_overlap():
    df = synthetic()
    tr, te = time_split(df)
    assert tr["Time"].max() < te["Time"].min()
    assert len(tr) + len(te) == len(df)


def test_synthetic_run_all_methods_beat_chance(tmp_path):
    r = run(seeds=[0], out_dir=tmp_path, df=synthetic())
    base = r["test"]["frauds"] / r["test"]["n"]
    assert set(r["results"]) == set(METHODS)
    for m in METHODS:
        assert r["results"][m]["average_precision"]["mean"] > 5 * base
    assert (tmp_path / "results.json").exists() and (tmp_path / "metrics.png").exists()


def test_real_data_pinned_and_shaped():
    d = ensure_data("data")
    assert sha256_of(d / "creditcard.csv") == SHA256
    df = load(d)
    assert df.shape == (284807, 31) and int(df["Class"].sum()) == 492
    assert df["Time"].is_monotonic_increasing


def test_unsupervised_method_does_not_use_labels():
    df = synthetic()
    tr, te = time_split(df)
    from fraudad.run import fit_score
    a = fit_score("isolation_forest_unsupervised", tr, te, 0)
    tr2 = tr.copy()
    tr2["Class"] = 1 - tr2["Class"]
    b = fit_score("isolation_forest_unsupervised", tr2, te, 0)
    assert np.allclose(a, b)
    assert not np.isnan(a).any() and a.shape == (len(te),)
    with pytest.raises(ValueError):
        fit_score("nope", tr, te, 0)

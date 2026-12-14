"""Unit checks that do not download external data."""
import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, recall_score

from run_analysis import (
    RANDOM_STATE,
    TARGET_PREVALENCES,
    compute_metrics,
    split_data,
)


def test_split_shapes_and_stratification():
    X = pd.DataFrame({"mass_mmdt": np.arange(100, dtype=float), "feature": np.ones(100)})
    y = pd.Series(np.array([0] * 50 + [1] * 50))
    Xt, Xv, Xs, yt, yv, ys = split_data(X, y)
    assert (len(yt), len(yv), len(ys)) == (60, 20, 20)
    assert (yt.mean(), yv.mean(), ys.mean()) == (0.5, 0.5, 0.5)
    assert len(set(Xt.index) & set(Xv.index)) == 0
    assert len(set(Xt.index) & set(Xs.index)) == 0
    assert len(set(Xv.index) & set(Xs.index)) == 0


def test_metric_computation():
    metrics = compute_metrics(np.array([1, 1, 0, 0]), np.array([0.9, 0.2, 0.1, 0.8]))
    assert metrics["Accuracy"] == 0.5
    assert metrics["Precision"] == 0.5
    assert metrics["Recall"] == 0.5
    assert 0 < metrics["Brier Score"] < 1


def test_prior_weights_keep_recall_fixed():
    y = np.array([1, 1, 0, 0])
    pred = np.array([1, 0, 1, 0])
    unweighted_recall = recall_score(y, pred)
    for target_prevalence in TARGET_PREVALENCES:
        weights = np.where(y == 1, target_prevalence / 0.5,
                           (1 - target_prevalence) / 0.5)
        assert np.isclose(recall_score(y, pred, sample_weight=weights), unweighted_recall)
    assert not np.isclose(
        precision_score(y, pred, sample_weight=np.where(y == 1, 0.1/0.5, 0.9/0.5)),
        precision_score(y, pred),
    )

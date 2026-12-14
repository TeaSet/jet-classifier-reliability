#!/usr/bin/env python3
"""Reproduce SC-001 using the public OpenML hls4ml jet HLF dataset.

    python run_analysis.py --output-dir outputs

The data are downloaded at runtime. The archived results in results/ are the
original experiment outputs; new results are written to the selected directory.
"""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # render PNG figures in a terminal, Colab or CI
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import calibration_curve
from sklearn.datasets import fetch_openml
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    brier_score_loss,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42
DATA_ID = 42468
THRESHOLD = 0.5
NOISE_STRENGTHS = (0, 0.05, 0.10, 0.20, 0.40)
TARGET_PREVALENCES = (0.05, 0.10, 0.20, 0.50, 0.80)
N_REPEATS = 5


def load_sample():
    """Fetch OpenML 42468 and choose exactly the research sample."""
    data = fetch_openml(data_id=DATA_ID, as_frame=True, parser="auto")
    features = data.data
    target = data.target.astype(str)
    if features.shape[1] != 16 or "mass_mmdt" not in features:
        raise ValueError("Unexpected feature schema in OpenML dataset 42468")
    if features.isna().any().any():
        raise ValueError("The input features contain missing values")

    df = features.copy()
    df["jet_class"] = target.to_numpy()
    w = df[df["jet_class"] == "w"].sample(n=12000, random_state=RANDOM_STATE)
    q = df[df["jet_class"] == "q"].sample(n=6000, random_state=RANDOM_STATE)
    g = df[df["jet_class"] == "g"].sample(n=6000, random_state=RANDOM_STATE)
    subset = pd.concat([w, q, g]).sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)
    X = subset.drop(columns=["jet_class"])
    y = (subset["jet_class"] == "w").astype(int)
    return X, y


def split_data(X, y):
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=0.25,
        random_state=RANDOM_STATE, stratify=y_trainval
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def fit_models(X_train, y_train):
    logistic = make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
    )
    trees = HistGradientBoostingClassifier(
        max_iter=150, learning_rate=0.1, max_leaf_nodes=15,
        early_stopping=False, random_state=RANDOM_STATE
    )
    logistic.fit(X_train, y_train)
    trees.fit(X_train, y_train)
    return {"Logistic Regression": logistic, "Boosted Trees": trees}


def compute_metrics(y, probabilities, include_brier=True):
    predictions = (probabilities >= THRESHOLD).astype(int)
    row = {
        "Accuracy": accuracy_score(y, predictions),
        "Precision": precision_score(y, predictions),
        "Recall": recall_score(y, predictions),
        "ROC-AUC": roc_auc_score(y, probabilities),
        "Log Loss": log_loss(y, probabilities),
    }
    if include_brier:
        row["Brier Score"] = brier_score_loss(y, probabilities)
    return row


def eval_models(models, X, y):
    rows = []
    for name, clf in models.items():
        p = clf.predict_proba(X)[:, 1]
        rows.append({"Model": name, **compute_metrics(y, p)})
    return pd.DataFrame(rows)


def noise_experiment(models, X, y, mass_std, repeats=N_REPEATS):
    """Same noise template per repeat, scaled over the pre-specified strengths."""
    rows = []
    for repeat in range(repeats):
        rng = np.random.default_rng(RANDOM_STATE + repeat)
        base_noise = rng.normal(0, mass_std, size=len(X))
        for strength in NOISE_STRENGTHS:
            X_noisy = X.copy()
            X_noisy["mass_mmdt"] = (X["mass_mmdt"] + strength * base_noise).clip(lower=0)
            for name, clf in models.items():
                probabilities = clf.predict_proba(X_noisy)[:, 1]
                predictions = (probabilities >= THRESHOLD).astype(int)
                rows.append({
                    "Model": name, "Noise": strength, "Repeat": repeat,
                    "Accuracy": accuracy_score(y, predictions),
                    "ROC-AUC": roc_auc_score(y, probabilities),
                    "Log Loss": log_loss(y, probabilities),
                })
    all_trials = pd.DataFrame(rows)
    summary = all_trials.groupby(["Model", "Noise"]).agg(
        mean_accuracy=("Accuracy", "mean"),
        std_accuracy=("Accuracy", "std"),
        mean_auc=("ROC-AUC", "mean"),
        mean_log_loss=("Log Loss", "mean"),
    ).reset_index()
    return all_trials, summary


def prior_shift_metrics(models, X_val, y_val):
    """Class-weighted validation metrics with no model or feature changes."""
    original_p = float(y_val.mean())
    rows = []
    for target_p in TARGET_PREVALENCES:
        weights = np.where(
            y_val == 1,
            target_p / original_p,
            (1 - target_p) / (1 - original_p)
        )
        for name, clf in models.items():
            probabilities = clf.predict_proba(X_val)[:, 1]
            predictions = (probabilities >= THRESHOLD).astype(int)
            rows.append({
                "Model": name,
                "W proportion": target_p,
                "Precision": precision_score(y_val, predictions, sample_weight=weights),
                "Recall": recall_score(y_val, predictions, sample_weight=weights),
            })
    return pd.DataFrame(rows)


def make_figures(models, X_train, y_train, X_val, y_val, noise_summary,
                 prior_results, output_dir):
    fig_dir = output_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(X_train.loc[y_train == 1, "mass_mmdt"], bins=50,
            range=(0, 250), density=True, alpha=0.6, label="W boson (signal)")
    ax.hist(X_train.loc[y_train == 0, "mass_mmdt"], bins=50,
            range=(0, 250), density=True, alpha=0.6, label="Quark/Gluon (background)")
    ax.set(xlabel="Groomed jet mass (GeV)", ylabel="Probability density",
           title="Jet Mass Distribution: Signal vs Background")
    ax.legend()
    fig.savefig(fig_dir / "mass_distribution.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 6))
    for name, clf in models.items():
        RocCurveDisplay.from_predictions(y_val, clf.predict_proba(X_val)[:, 1],
                                          name=name, ax=ax)
    ax.plot([0, 1], [0, 1], "k--", label="Random classifier")
    ax.set_title("Validation ROC - Model Comparison")
    ax.legend()
    fig.savefig(fig_dir / "roc_validation.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 7))
    for name, clf in models.items():
        fraction, mean_predicted = calibration_curve(
            y_val, clf.predict_proba(X_val)[:, 1], n_bins=10, strategy="quantile"
        )
        ax.plot(mean_predicted, fraction, marker="o", label=name)
    ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
    ax.set(xlabel="Mean predicted W probability", ylabel="Observed fraction of W jets",
           title="Probability Calibration - Validation Data", xlim=(0, 1), ylim=(0, 1))
    ax.legend(); ax.grid(alpha=0.3)
    fig.savefig(fig_dir / "calibration_validation.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    for name in noise_summary["Model"].unique():
        d = noise_summary[noise_summary["Model"] == name]
        ax.errorbar(d["Noise"], d["mean_accuracy"], yerr=d["std_accuracy"],
                    marker="o", capsize=4, label=name)
    ax.set(xlabel="Noise strength", ylabel="Mean test accuracy",
           title="Robustness to Groomed Jet-Mass Noise")
    ax.legend(); ax.grid(alpha=0.3)
    fig.savefig(fig_dir / "test_robustness.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    for name in prior_results["Model"].unique():
        d = prior_results[prior_results["Model"] == name]
        ax.plot(d["W proportion"], d["Precision"], marker="o", label=name)
    ax.set(xlabel="W-boson prevalence", ylabel="Precision", ylim=(0, 1),
           title="Effect of Class-Prior Shift")
    ax.legend(); ax.grid(alpha=0.3)
    fig.savefig(fig_dir / "prior_shift.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def run(output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print("Downloading OpenML dataset 42468 (internet access required)...")
    X, y = load_sample()
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)
    print(f"Training/validation/test: {len(y_train)}/{len(y_val)}/{len(y_test)}")
    models = fit_models(X_train, y_train)

    val_results = eval_models(models, X_val, y_val)
    test_results = eval_models(models, X_test, y_test)
    val_results.to_csv(output_dir / "validation_baseline_results.csv", index=False)
    test_results.to_csv(output_dir / "test_baseline_results.csv", index=False)

    mass_std = X_train["mass_mmdt"].std()  # pandas sample std, ddof=1
    _, val_noise = noise_experiment(models, X_val, y_val, mass_std)
    test_trials, test_noise = noise_experiment(models, X_test, y_test, mass_std)
    val_noise.to_csv(output_dir / "validation_noise_robustness.csv", index=False)
    test_noise.to_csv(output_dir / "test_noise_robustness.csv", index=False)
    test_trials.to_csv(output_dir / "test_noise_individual_trials.csv", index=False)

    prior = prior_shift_metrics(models, X_val, y_val)
    prior.to_csv(output_dir / "validation_prior_shift.csv", index=False)

    make_figures(models, X_train, y_train, X_val, y_val, test_noise, prior, output_dir)
    manifest = {
        "dataset": "OpenML 42468 / hls4ml_lhc_jets_hlf",
        "sample_counts": {"w": 12000, "q": 6000, "g": 6000},
        "splits": {"train": int(len(y_train)), "validation": int(len(y_val)), "test": int(len(y_test))},
        "seed": RANDOM_STATE, "threshold": THRESHOLD,
        "mass_std_train": float(mass_std),
        "noise_strengths": list(NOISE_STRENGTHS), "noise_repetitions": N_REPEATS,
        "target_prevalences": list(TARGET_PREVALENCES),
        "software": {
            "python": platform.python_version(), "numpy": np.__version__,
            "pandas": pd.__version__, "scikit-learn": sklearn.__version__,
            "matplotlib": matplotlib.__version__,
        },
    }
    (output_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("\nIndependent test results:")
    print(test_results.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nRecreated figures and CSV files in", output_dir.resolve())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"),
                        help="Where to write newly reproduced results and figures")
    args = parser.parse_args()
    run(args.output_dir)

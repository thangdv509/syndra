"""
Experiment runner: trains downstream classifiers on SYNDRA-augmented data
and evaluates fairness + utility metrics. Mirrors the paper's Section 4 setup.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from xgboost import XGBClassifier

from config import SYNDRAConfig
from core.harness import SYNDRAHarness
from data.loader import load_dataset
from fairness.metrics import (
    demographic_parity_difference,
    equalized_odds_difference,
    disparate_impact_ratio,
)
from utils.data import TabularPreprocessor, profile_dataset


# ------------------------------------------------------------------ #
# Downstream model training + evaluation
# ------------------------------------------------------------------ #

def train_and_evaluate(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    label_col: str,
    sensitive_attr: str,
    seed: int = 42,
) -> Dict[str, float]:
    """Train XGBoost on train_df, evaluate on test_df. Returns metrics dict."""
    profile = profile_dataset(train_df, label_col, [sensitive_attr])
    preprocessor = TabularPreprocessor()

    # Encode
    X_train = preprocessor.fit_transform(train_df[profile.feature_cols])
    X_test = preprocessor.transform(test_df[profile.feature_cols])

    # Normalise label column: drop NaN rows and collapse "0.0"→"0" style artefacts
    # that arise when pandas promotes an int column to float due to NaN synthetic rows.
    def _norm_label(v):
        try:
            return str(int(float(str(v))))
        except (ValueError, TypeError):
            return str(v)

    train_labels = train_df[label_col].dropna()
    train_df = train_df.loc[train_labels.index].copy()
    train_df[label_col] = train_df[label_col].apply(_norm_label)

    all_labels = sorted(train_df[label_col].unique())
    label_map = {v: i for i, v in enumerate(all_labels)}

    y_train = train_df[label_col].map(label_map).values
    # Map test labels; guard against values absent from training set
    y_test_series = test_df[label_col].apply(_norm_label).map(label_map)
    if y_test_series.isna().any():
        # test set has a label the (augmented) train set never saw – skip those rows
        valid = y_test_series.notna()
        y_test = y_test_series[valid].astype(int).values
        X_test = preprocessor.transform(test_df.loc[valid, profile.feature_cols])
        sensitive_vals_test = test_df.loc[valid, sensitive_attr].values
    else:
        y_test = y_test_series.astype(int).values
        sensitive_vals_test = test_df[sensitive_attr].values

    clf = XGBClassifier(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.1,
        eval_metric="logloss",
        verbosity=0,
        random_state=seed,
    )
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "f1": float(f1_score(y_test, y_pred, average="binary", zero_division=0)),
        "dpd": float(demographic_parity_difference(y_pred, sensitive_vals_test)),
        "eod": float(equalized_odds_difference(y_test, y_pred, sensitive_vals_test)),
        "dir": float(disparate_impact_ratio(y_pred, sensitive_vals_test)),
    }
    try:
        proba = clf.predict_proba(X_test)[:, 1]
        metrics["auc"] = float(roc_auc_score(y_test, proba))
    except Exception:
        metrics["auc"] = float("nan")

    return metrics


# ------------------------------------------------------------------ #
# Main experiment
# ------------------------------------------------------------------ #

def run_experiment(
    dataset_name: str,
    sensitive_attr: str,
    model_name: str = "openai/gpt-4o-mini",
    n_rounds: int = 10,
    batch_size: int = 10,
    n_seeds: int = 1,
    output_dir: str = "output",
    data_dir: str = "data/raw",
    verbose: bool = True,
):
    results = []
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    Path(data_dir).mkdir(parents=True, exist_ok=True)

    for seed in range(n_seeds):
        print(f"\n{'='*60}")
        print(f"  Dataset: {dataset_name}  |  Sensitive: {sensitive_attr}  |  Seed: {seed}")

        # Load data
        train_df, test_df, info = load_dataset(
            dataset_name, data_dir=data_dir, random_state=seed
        )
        label_col = info["label"]
        sensitive_attrs = info["sensitive"]

        # Baseline (no augmentation)
        baseline = train_and_evaluate(train_df, test_df, label_col, sensitive_attr, seed=seed)
        baseline["method"] = "baseline"
        baseline["seed"] = seed
        results.append(baseline)
        print(f"\n  Baseline:  DPD={baseline['dpd']:.4f}  EOD={baseline['eod']:.4f}  "
              f"Acc={baseline['accuracy']:.4f}  AUC={baseline['auc']:.4f}")

        # SYNDRA
        config = SYNDRAConfig(
            dataset_name=dataset_name,
            sensitive_attributes=[sensitive_attr],
            label_column=label_col,
            model_name=model_name,
            n_rounds=n_rounds,
            batch_size=batch_size,
            output_dir=f"{output_dir}/{dataset_name}_seed{seed}",
            verbose=verbose,
        )

        harness = SYNDRAHarness(config)
        augmented_df = harness.run(train_df, test_df=test_df)

        syndra = train_and_evaluate(augmented_df, test_df, label_col, sensitive_attr, seed=seed)
        syndra["method"] = "syndra"
        syndra["seed"] = seed
        results.append(syndra)
        print(f"\n  SYNDRA:    DPD={syndra['dpd']:.4f}  EOD={syndra['eod']:.4f}  "
              f"Acc={syndra['accuracy']:.4f}  AUC={syndra['auc']:.4f}")

        # Delta
        dpd_delta = baseline["dpd"] - syndra["dpd"]
        eod_delta = baseline["eod"] - syndra["eod"]
        print(f"\n  ΔDPD={dpd_delta:+.4f}  ΔEOD={eod_delta:+.4f}")

    # Save results
    results_df = pd.DataFrame(results)
    out_path = Path(output_dir) / f"results_{dataset_name}_{sensitive_attr}.csv"
    results_df.to_csv(out_path, index=False)
    print(f"\n  Results saved to {out_path}")

    return results_df


# ------------------------------------------------------------------ #
# CLI
# ------------------------------------------------------------------ #

def main():
    parser = argparse.ArgumentParser(description="Run SYNDRA experiment")
    parser.add_argument("--dataset", default="adult",
                        choices=["adult", "german", "compas", "bank", "lawschool"])
    parser.add_argument("--sensitive", default="sex",
                        help="Sensitive attribute name (must exist in the dataset)")
    parser.add_argument("--model", default="openai/gpt-4o-mini",
                        help="OpenRouter model ID")
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--batch", type=int, default=10)
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--output", default="output")
    parser.add_argument("--data-dir", default="data/raw")
    args = parser.parse_args()

    run_experiment(
        dataset_name=args.dataset,
        sensitive_attr=args.sensitive,
        model_name=args.model,
        n_rounds=args.rounds,
        batch_size=args.batch,
        n_seeds=args.seeds,
        output_dir=args.output,
        data_dir=args.data_dir,
    )


if __name__ == "__main__":
    main()

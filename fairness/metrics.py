"""Fairness metrics: DPD, EOD, DIR, CFV and combined evaluation."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd


# ------------------------------------------------------------------ #
# Individual metrics
# ------------------------------------------------------------------ #

def _group_positive_rates(
    y_pred: np.ndarray,
    sensitive: np.ndarray,
) -> Dict[Any, float]:
    rates: Dict[Any, float] = {}
    for g in np.unique(sensitive):
        mask = sensitive == g
        if mask.sum() > 0:
            rates[g] = float((y_pred[mask] == 1).mean())
    return rates


def demographic_parity_difference(
    y_pred: np.ndarray,
    sensitive: np.ndarray,
) -> float:
    """|P(Ŷ=1|A=a) − P(Ŷ=1|A=a')| (max over all group pairs)."""
    rates = list(_group_positive_rates(y_pred, sensitive).values())
    if len(rates) < 2:
        return 0.0
    return float(max(rates) - min(rates))


def equalized_odds_difference(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sensitive: np.ndarray,
) -> float:
    """max(|ΔTPR|, |ΔFPR|) across groups."""
    groups = np.unique(sensitive)
    tprs, fprs = [], []
    for g in groups:
        mask = sensitive == g
        yt, yp = y_true[mask], y_pred[mask]
        pos = yt == 1
        neg = yt == 0
        tprs.append(float((yp[pos] == 1).mean()) if pos.sum() > 0 else 0.0)
        fprs.append(float((yp[neg] == 1).mean()) if neg.sum() > 0 else 0.0)
    if len(tprs) < 2:
        return 0.0
    return float(max(max(tprs) - min(tprs), max(fprs) - min(fprs)))


def disparate_impact_ratio(
    y_pred: np.ndarray,
    sensitive: np.ndarray,
) -> float:
    """min_rate / max_rate (≥ 0.8 is the 80% rule)."""
    rates = list(_group_positive_rates(y_pred, sensitive).values())
    if len(rates) < 2 or max(rates) == 0:
        return 1.0
    return float(min(rates) / max(rates))


def counterfactual_fairness_violation(
    X_test: pd.DataFrame,
    clf,
    sensitive_attr: str,
    preprocessor,
) -> float:
    """
    Fraction of test samples whose prediction changes when sensitive attribute
    is naively flipped to the most common other value.
    """
    unique_vals = X_test[sensitive_attr].unique().tolist()
    if len(unique_vals) < 2:
        return 0.0

    X_cf = X_test.copy()
    # Map each value to the "next" group (binary: flip; multi: rotate)
    val_map = {v: unique_vals[(i + 1) % len(unique_vals)] for i, v in enumerate(unique_vals)}
    X_cf[sensitive_attr] = X_cf[sensitive_attr].map(val_map)

    X_enc = preprocessor.transform(X_test)
    X_cf_enc = preprocessor.transform(X_cf)

    y_orig = clf.predict(X_enc)
    y_cf = clf.predict(X_cf_enc)
    return float((y_orig != y_cf).mean())


# ------------------------------------------------------------------ #
# Combined evaluation
# ------------------------------------------------------------------ #

def evaluate_all(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    X_test: pd.DataFrame,
    sensitive_attr: str,
    clf,
    preprocessor,
) -> Dict[str, float]:
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

    sensitive = X_test[sensitive_attr].values

    metrics: Dict[str, float] = {
        "dpd": demographic_parity_difference(y_pred, sensitive),
        "eod": equalized_odds_difference(y_true, y_pred, sensitive),
        "dir": disparate_impact_ratio(y_pred, sensitive),
        "cfv": counterfactual_fairness_violation(X_test, clf, sensitive_attr, preprocessor),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, average="binary", zero_division=0)),
    }

    try:
        X_enc = preprocessor.transform(X_test)
        proba = clf.predict_proba(X_enc)[:, 1]
        metrics["auc"] = float(roc_auc_score(y_true, proba))
    except Exception:
        metrics["auc"] = float("nan")

    return metrics


def fairness_summary(metrics: Dict[str, float]) -> str:
    lines = [
        "┌── Fairness ────────────────────────────────────",
        f"│  DPD  = {metrics.get('dpd', float('nan')):.4f}  (target ≤ 0.05)",
        f"│  EOD  = {metrics.get('eod', float('nan')):.4f}  (target ≤ 0.05)",
        f"│  DIR  = {metrics.get('dir', float('nan')):.4f}  (target ≥ 0.80)",
        f"│  CFV  = {metrics.get('cfv', float('nan')):.4f}  (target ≤ 0.10)",
        "├── Utility ────────────────────────────────────",
        f"│  Acc  = {metrics.get('accuracy', float('nan')):.4f}",
        f"│  AUC  = {metrics.get('auc', float('nan')):.4f}",
        f"│  F1   = {metrics.get('f1', float('nan')):.4f}",
        "└────────────────────────────────────────────────",
    ]
    return "\n".join(lines)

"""Tabular data utilities: profiling, serialization, validation, preprocessing."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder


# ------------------------------------------------------------------ #
# Data Profile
# ------------------------------------------------------------------ #

@dataclass
class ColumnProfile:
    name: str
    dtype: str                          # "numeric" | "categorical"
    values: Optional[List[Any]] = None  # categorical levels
    min_val: Optional[float] = None
    max_val: Optional[float] = None
    mean_val: Optional[float] = None
    std_val: Optional[float] = None

    def describe(self) -> str:
        if self.dtype == "numeric":
            return (
                f"{self.name} [numeric, range: {self.min_val:.2f}–{self.max_val:.2f}, "
                f"mean: {self.mean_val:.2f}]"
            )
        vals = ", ".join(str(v) for v in (self.values or [])[:10])
        return f"{self.name} [categorical, values: {vals}]"


@dataclass
class DataProfile:
    n_samples: int
    columns: Dict[str, ColumnProfile]
    label_col: str
    sensitive_attrs: List[str]
    class_distribution: Dict[Any, float]
    sensitive_distributions: Dict[str, Dict[Any, float]]
    feature_cols: List[str] = field(default_factory=list)

    # ---------------------------------------------------------------- #
    # Helpers
    # ---------------------------------------------------------------- #

    def schema_description(self) -> str:
        lines = ["Dataset schema:"]
        for col in self.columns.values():
            lines.append(f"  - {col.describe()}")
        return "\n".join(lines)

    def get_few_shot_examples(
        self,
        df: pd.DataFrame,
        n: int = 5,
        subgroup: Optional[Dict[str, Any]] = None,
    ) -> List[str]:
        if subgroup:
            mask = pd.Series([True] * len(df), index=df.index)
            for col, val in subgroup.items():
                if col in df.columns:
                    mask &= df[col].astype(str) == str(val)
            subset = df[mask]
            if len(subset) < n:
                subset = df
        else:
            subset = df

        sample = subset.sample(min(n, len(subset)), random_state=random.randint(0, 9999))
        return [serialize_row(row.to_dict()) for _, row in sample.iterrows()]


# ------------------------------------------------------------------ #
# Serialization / deserialization
# ------------------------------------------------------------------ #

def serialize_row(row: Dict[str, Any]) -> str:
    """col1=val1 | col2=val2 | ..."""
    return " | ".join(f"{k}={v}" for k, v in row.items())


def deserialize_row(
    text: str,
    profile: DataProfile,
) -> Optional[Dict[str, Any]]:
    """Parse serialized row back to a typed dict."""
    row: Dict[str, Any] = {}
    for part in text.strip().split("|"):
        part = part.strip()
        if "=" not in part:
            continue
        k, v = part.split("=", 1)
        k, v = k.strip(), v.strip()
        if k not in profile.columns:
            continue
        col = profile.columns[k]
        if col.dtype == "numeric":
            try:
                row[k] = float(v)
            except ValueError:
                row[k] = v
        else:
            row[k] = v
    return row if row else None


# ------------------------------------------------------------------ #
# Profiling
# ------------------------------------------------------------------ #

def profile_dataset(
    df: pd.DataFrame,
    label_col: str,
    sensitive_attrs: List[str],
) -> DataProfile:
    columns: Dict[str, ColumnProfile] = {}
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            columns[col] = ColumnProfile(
                name=col,
                dtype="numeric",
                min_val=float(df[col].min()),
                max_val=float(df[col].max()),
                mean_val=float(df[col].mean()),
                std_val=float(df[col].std()),
            )
        else:
            columns[col] = ColumnProfile(
                name=col,
                dtype="categorical",
                values=df[col].astype(str).unique().tolist(),
            )

    feature_cols = [c for c in df.columns if c != label_col]

    return DataProfile(
        n_samples=len(df),
        columns=columns,
        label_col=label_col,
        sensitive_attrs=sensitive_attrs,
        class_distribution=df[label_col].astype(str).value_counts(normalize=True).to_dict(),
        sensitive_distributions={
            attr: df[attr].astype(str).value_counts(normalize=True).to_dict()
            for attr in sensitive_attrs
        },
        feature_cols=feature_cols,
    )


# ------------------------------------------------------------------ #
# Validation
# ------------------------------------------------------------------ #

def validate_row(
    row: Dict[str, Any],
    profile: DataProfile,
) -> Tuple[bool, float]:
    """Return (is_valid, plausibility_score 0–1)."""
    if not row:
        return False, 0.0

    total = valid = 0
    for col, val in row.items():
        if col not in profile.columns:
            continue
        total += 1
        cp = profile.columns[col]
        if cp.dtype == "numeric":
            try:
                fv = float(val)
                if cp.min_val <= fv <= cp.max_val:
                    valid += 1
            except (ValueError, TypeError):
                pass
        else:
            if str(val) in [str(v) for v in (cp.values or [])]:
                valid += 1

    score = valid / total if total > 0 else 0.0
    return score >= 0.6, score


# ------------------------------------------------------------------ #
# Proxy classifier preprocessing
# ------------------------------------------------------------------ #

class TabularPreprocessor:
    """Encode a DataFrame to a numeric numpy array for sklearn/xgboost."""

    def __init__(self):
        self._encoders: Dict[str, LabelEncoder] = {}
        self._columns: List[str] = []
        self._fitted = False

    def fit(self, df: pd.DataFrame) -> "TabularPreprocessor":
        self._columns = list(df.columns)
        for col in self._columns:
            if not pd.api.types.is_numeric_dtype(df[col]):
                le = LabelEncoder()
                le.fit(df[col].astype(str))
                self._encoders[col] = le
        self._fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        out = df.copy()
        for col, le in self._encoders.items():
            if col in out.columns:
                # Handle unseen labels gracefully
                out[col] = out[col].astype(str).map(
                    lambda x, _le=le: (
                        _le.transform([x])[0]
                        if x in _le.classes_
                        else -1
                    )
                )
        return out[self._columns].values.astype(float)

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        return self.fit(df).transform(df)

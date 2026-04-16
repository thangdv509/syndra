"""Dataset loaders for all five SYNDRA benchmark datasets."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# ------------------------------------------------------------------ #
# Dataset registry
# ------------------------------------------------------------------ #

DATASETS: Dict[str, Dict] = {
    "adult": {
        "url": "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data",
        "label": "income",
        "sensitive": ["sex", "race"],
        "minority_label": ">50K",
    },
    "german": {
        "url": "https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.data",
        "label": "credit_risk",
        "sensitive": ["sex", "age_group"],
        "minority_label": "2",   # 2 = bad credit
    },
    "compas": {
        "url": "https://raw.githubusercontent.com/propublica/compas-analysis/master/compas-scores-two-years.csv",
        "label": "two_year_recid",
        "sensitive": ["race", "sex"],
    },
    "bank": {
        "url": "https://archive.ics.uci.edu/ml/machine-learning-databases/00222/bank-additional-full.csv",
        "label": "y",
        "sensitive": ["age_group", "marital"],
    },
    "lawschool": {
        "url": None,   # must be provided locally
        "label": "pass_bar",
        "sensitive": ["race1", "sex"],
    },
}


# ------------------------------------------------------------------ #
# Public loaders
# ------------------------------------------------------------------ #

def load_dataset(
    name: str,
    data_dir: str = "data/raw",
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
    """
    Load, preprocess, and split a benchmark dataset.

    Returns:
        train_df, test_df, dataset_info dict
    """
    loaders = {
        "adult": _load_adult,
        "german": _load_german,
        "compas": _load_compas,
        "bank": _load_bank,
        "lawschool": _load_lawschool,
    }

    name = name.lower()
    if name not in loaders:
        raise ValueError(f"Unknown dataset '{name}'. Available: {list(loaders.keys())}")

    df = loaders[name](data_dir)
    info = DATASETS[name]

    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        stratify=df[info["label"]],
        random_state=random_state,
    )
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    return train_df, test_df, info


# ------------------------------------------------------------------ #
# Individual loaders
# ------------------------------------------------------------------ #

def _load_adult(data_dir: str) -> pd.DataFrame:
    columns = [
        "age", "workclass", "fnlwgt", "education", "education_num",
        "marital_status", "occupation", "relationship", "race", "sex",
        "capital_gain", "capital_loss", "hours_per_week", "native_country",
        "income",
    ]
    path = Path(data_dir) / "adult.data"

    if path.exists():
        df = pd.read_csv(path, header=None, names=columns, na_values=" ?", skipinitialspace=True)
    else:
        df = pd.read_csv(
            "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data",
            header=None, names=columns, na_values=" ?", skipinitialspace=True,
        )

    df = df.dropna()
    df["income"] = df["income"].str.strip().map({"<=50K": 0, ">50K": 1}).astype(int)
    df["sex"] = df["sex"].str.strip()
    df["race"] = df["race"].str.strip()
    df = df.drop(columns=["fnlwgt", "education"])   # education_num encodes the same info

    return df


def _load_german(data_dir: str) -> pd.DataFrame:
    columns = [
        "checking_account", "duration", "credit_history", "purpose", "credit_amount",
        "savings_account", "employment", "installment_rate", "personal_status_sex",
        "other_debtors", "residence_since", "property", "age", "other_installments",
        "housing", "existing_credits", "job", "num_dependents", "telephone",
        "foreign_worker", "credit_risk",
    ]
    path = Path(data_dir) / "german.data"

    if path.exists():
        df = pd.read_csv(path, header=None, names=columns, sep=" ")
    else:
        df = pd.read_csv(
            "https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.data",
            header=None, names=columns, sep=" ",
        )

    # Derive sex from personal_status_sex (A91=male, A92=female, A93=male, A94=male, A95=female)
    male_codes = {"A91", "A93", "A94"}
    df["sex"] = df["personal_status_sex"].apply(
        lambda x: "Male" if x in male_codes else "Female"
    )
    df["age_group"] = pd.cut(df["age"], bins=[0, 25, 35, 50, 100],
                              labels=["young", "adult", "middle", "senior"])
    df["credit_risk"] = df["credit_risk"].map({1: 0, 2: 1})   # 1=good, 2=bad → 0=good, 1=bad
    df = df.drop(columns=["personal_status_sex"])
    return df


def _load_compas(data_dir: str) -> pd.DataFrame:
    path = Path(data_dir) / "compas-scores-two-years.csv"

    if path.exists():
        df = pd.read_csv(path)
    else:
        df = pd.read_csv(
            "https://raw.githubusercontent.com/propublica/compas-analysis/master/compas-scores-two-years.csv"
        )

    keep = [
        "sex", "age", "race", "juv_fel_count", "juv_misd_count", "juv_other_count",
        "priors_count", "c_charge_degree", "two_year_recid",
    ]
    df = df[keep].dropna()
    df = df[df["race"].isin(["African-American", "Caucasian"])]   # binary for clarity
    df["c_charge_degree"] = df["c_charge_degree"].map({"F": 1, "M": 0})
    df["two_year_recid"] = df["two_year_recid"].astype(int)
    return df.reset_index(drop=True)


def _load_bank(data_dir: str) -> pd.DataFrame:
    path = Path(data_dir) / "bank-additional-full.csv"

    if path.exists():
        df = pd.read_csv(path, sep=";")
    else:
        df = pd.read_csv(
            "https://archive.ics.uci.edu/ml/machine-learning-databases/00222/bank-additional-full.csv",
            sep=";",
        )

    df = df.dropna()
    df["y"] = df["y"].map({"no": 0, "yes": 1})
    df["age_group"] = pd.cut(
        df["age"], bins=[0, 30, 45, 60, 100],
        labels=["young", "adult", "senior", "elderly"],
    )
    df["marital"] = df["marital"].str.strip()
    # Drop duration (post-hoc leakage) and raw age (encoded as group)
    df = df.drop(columns=["duration", "age"])
    return df.reset_index(drop=True)


def _load_lawschool(data_dir: str) -> pd.DataFrame:
    path = Path(data_dir) / "lawschool.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Law School dataset not found at {path}. "
            "Please download it from LSAC and place it at data/raw/lawschool.csv"
        )
    df = pd.read_csv(path)
    # Standard preprocessing
    df = df.dropna(subset=["pass_bar", "race1", "sex"])
    df["pass_bar"] = df["pass_bar"].astype(int)
    return df.reset_index(drop=True)

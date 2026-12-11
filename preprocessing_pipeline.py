"""
preprocessing_pipeline.py
-------------------------
Reusable, data-leakage-free preprocessing and chronological splitting utilities
for the Hockey Team Performance Analysis & Prediction project.

Key design guarantees:
1. Strict feature selection: only Team Name, Year, GF, GA, and +/- are used as
   model predictors (X). Wins, Win %, Losses, and OT Losses are strictly excluded
   from X to prevent target leakage.
2. Chronological train-test split by Year: trains on earlier seasons and tests
   on later seasons without mixing seasons across the split boundary.
3. Fit-on-train-only preprocessing: all imputers, encoders, and scalers are
   encapsulated inside a scikit-learn ColumnTransformer / Pipeline so parameters
   are learned exclusively from training data.

Group Members (BSEFall23 - Data Science):
- bsef23m524 Muhammad Haseeb
- bsef23m526 Abdullah
- bsef23m542 Muhammad Usman Tariq
- bsef23m546 Muhammad Zubair
"""

from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


CATEGORICAL_FEATURES = ["Team Name"]
NUMERICAL_FEATURES = ["Year", "GF", "GA", "+/-"]
FEATURE_COLUMNS = CATEGORICAL_FEATURES + NUMERICAL_FEATURES
EXCLUDED_LEAKAGE_COLUMNS = ["Wins", "Win %", "Losses", "OT Losses"]


def create_team_status(df: pd.DataFrame, threshold: float = 0.500) -> pd.Series:
    """Create binary classification target: 1 if Win % >= 0.500 else 0."""
    return (df["Win %"] >= threshold).astype(int).rename("Team_Status")


def chronological_train_test_split(
    df: pd.DataFrame,
    target_col: str,
    target_train_ratio: float = 0.80,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, dict]:
    """
    Split dataset chronologically by Year without splitting any single season
    across train and test sets.

    Selects the Year cutoff whose cumulative row fraction is closest to
    `target_train_ratio` (default 0.80).
    """
    df_sorted = df.sort_values(["Year", "Team Name"], kind="mergesort").reset_index(drop=True)
    year_counts = df_sorted.groupby("Year").size().sort_index()
    cum_ratios = year_counts.cumsum() / len(df_sorted)

    # Choose the cutoff year whose cumulative share is closest to 80%
    cutoff_year = int((cum_ratios - target_train_ratio).abs().idxmin())

    train_df = df_sorted[df_sorted["Year"] <= cutoff_year].copy()
    test_df = df_sorted[df_sorted["Year"] > cutoff_year].copy()

    X_train = train_df[FEATURE_COLUMNS].copy()
    X_test = test_df[FEATURE_COLUMNS].copy()
    y_train = train_df[target_col].copy()
    y_test = test_df[target_col].copy()

    # Safety assertions against leakage
    for forbidden in EXCLUDED_LEAKAGE_COLUMNS + ["Team_Status"]:
        assert forbidden not in X_train.columns, f"Leakage column {forbidden} found in X_train!"
        assert forbidden not in X_test.columns, f"Leakage column {forbidden} found in X_test!"

    split_info = {
        "cutoff_year": cutoff_year,
        "train_years": (int(train_df["Year"].min()), int(train_df["Year"].max())),
        "test_years": (int(test_df["Year"].min()), int(test_df["Year"].max())),
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "train_pct": round(100.0 * len(train_df) / len(df_sorted), 2),
        "test_pct": round(100.0 * len(test_df) / len(df_sorted), 2),
    }

    return X_train, X_test, y_train, y_test, split_info


def build_preprocessor(
    scale_numeric: bool = True,
    numeric_imputer: str = "median",
) -> ColumnTransformer:
    """
    Build a scikit-learn ColumnTransformer for hockey team features.

    Parameters
    ----------
    scale_numeric : bool
        If True, applies StandardScaler to numerical features.
    numeric_imputer : str
        One of 'median', 'iterative', or 'knn'.
    """
    if numeric_imputer == "median":
        num_imp = SimpleImputer(strategy="median")
    elif numeric_imputer == "iterative":
        num_imp = IterativeImputer(random_state=42, max_iter=20)
    elif numeric_imputer == "knn":
        num_imp = KNNImputer(n_neighbors=5, weights="distance")
    else:
        raise ValueError(f"Unsupported numeric_imputer: {numeric_imputer}")

    num_steps = [("imputer", num_imp)]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    numeric_pipeline = Pipeline(steps=num_steps)

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERICAL_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )
    return preprocessor

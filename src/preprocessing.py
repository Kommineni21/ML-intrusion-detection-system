"""Stage 2 - Data preprocessing.

Cleaning (duplicates, missing / infinite values), label encoding, train/test
split and the feature-scaling transformer.

The scaler is wrapped inside each model's sklearn Pipeline and is fitted on
the training split only, so no test-set statistics leak into training.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, LabelEncoder, StandardScaler

from src import config


def load_dataset(path=config.DATASET_PATH) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found - run `python -m src.generate_dataset` first.")
    return pd.read_csv(path)


def clean_dataset(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """Remove duplicates, fix infinities/negatives and impute missing values."""
    before = len(df)
    df = df.drop_duplicates().copy()
    dups = before - len(df)

    df[config.FEATURES] = df[config.FEATURES].replace([np.inf, -np.inf], np.nan)
    df[config.FEATURES] = df[config.FEATURES].clip(lower=0)
    df = df.dropna(subset=[config.LABEL_COLUMN])
    missing = int(df[config.FEATURES].isna().sum().sum())

    # Class-wise median imputation keeps each category's distribution intact.
    df[config.FEATURES] = df.groupby(config.LABEL_COLUMN)[config.FEATURES].transform(
        lambda s: s.fillna(s.median()))

    if verbose:
        print(f"[preprocess] removed {dups} duplicate rows, imputed {missing} missing values "
              f"-> {len(df):,} clean rows")
    return df.reset_index(drop=True)


def encode_labels(labels: pd.Series) -> tuple[np.ndarray, LabelEncoder]:
    encoder = LabelEncoder()
    encoder.fit(config.CLASSES)
    return encoder.transform(labels), encoder


def split_data(df: pd.DataFrame):
    X = df[config.FEATURES]
    y, encoder = encode_labels(df[config.LABEL_COLUMN])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, stratify=y, random_state=config.RANDOM_STATE)
    return X_train, X_test, y_train, y_test, encoder


def build_preprocessor() -> ColumnTransformer:
    """log1p on heavy-tailed features, then standard scaling for everything."""
    skewed = Pipeline([
        ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scale", StandardScaler()),
    ])
    return ColumnTransformer([
        ("port", StandardScaler(), ["Destination Port"]),
        ("skewed", skewed, config.SKEWED_FEATURES),
    ])

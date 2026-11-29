"""Preprocessing utilities for the DriveHealth pipeline."""
import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42


def build_features(df: pd.DataFrame, target: str, drop_cols=None):
    """Drop duplicates, separate the target, one-hot encode text columns."""
    drop_cols = drop_cols or []
    df = df.drop_duplicates()
    y = df[target]
    X = df.drop(columns=[target] + drop_cols)
    cat_cols = X.select_dtypes(exclude="number").columns.tolist()
    X = pd.get_dummies(X, columns=cat_cols, drop_first=True)
    return X, y


def stratified_split(X, y, seed: int = SEED):
    """70/15/15 train/validation/test split, stratified by class."""
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=seed)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=seed)
    return X_train, X_val, X_test, y_train, y_val, y_test
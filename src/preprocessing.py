"""Cleaning, train/val/test split and preprocessing pipelines.
.
Run once:  python -m src.preprocessing
it Creates data/processed/{train,val,test}.csv and artifacts/preprocessing/feature_metadata.json
"""
import json

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.config import (ARTIFACTS, BILL_AMT, CATEGORICAL, DATA_PROCESSED, FEATURES,
                        ID_COL, NUMERIC, PAY_AMT, PAY_STATUS, RANDOM_SEED, TARGET)
from src.data_loader import load_data

TEST_SIZE = 0.15
VAL_SIZE = 0.15

CATEGORY_LABELS = {
    "SEX": {1: "Male", 2: "Female"},
    "EDUCATION": {1: "Graduate school", 2: "University", 3: "High school", 4: "Other"},
    "MARRIAGE": {1: "Married", 2: "Single", 3: "Other"},
}
PAY_STATUS_LABELS = {
    -2: "No credit use", -1: "Paid in full", 0: "Revolving credit (min. paid)",
    1: "1 month late", 2: "2 months late", 3: "3 months late", 4: "4 months late",
    5: "5 months late", 6: "6 months late", 7: "7 months late", 8: "8+ months late",
}


def clean_codes(X: pd.DataFrame) -> pd.DataFrame:
    """Merge undocumented category codes into 'Other'. Stateless, so it is safe before or after splitting."""
    X = X.copy()
    X["EDUCATION"] = X["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    X["MARRIAGE"] = X["MARRIAGE"].replace({0: 3})
    return X


def signed_log1p(X):
    """log(1+|x|) keeping the sign; tames heavy skew of money amounts for the linear model."""
    return np.sign(X) * np.log1p(np.abs(X))


def build_linear_preprocessor() -> Pipeline:
    """For Logistic Regression: clean codes, one-hot categoricals, log + scale amounts, scale the rest."""
    ct = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
            ("amt", Pipeline([("log", FunctionTransformer(signed_log1p, feature_names_out="one-to-one")),
                              ("scale", StandardScaler())]), BILL_AMT + PAY_AMT),
            ("num", StandardScaler(), ["LIMIT_BAL", "AGE"] + PAY_STATUS),
        ],
        verbose_feature_names_out=False,
    )
    return Pipeline([("clean", FunctionTransformer(clean_codes, feature_names_out="one-to-one")), ("ct", ct)])


def build_tree_preprocessor() -> Pipeline:
    """For tree models: only clean codes; keep the 23 original columns so LIME/SHAP map 1:1 to inputs."""
    return Pipeline([("clean", FunctionTransformer(clean_codes, feature_names_out="one-to-one"))])


def make_splits(df: pd.DataFrame):
    """Drop duplicates, then stratified 70/15/15 split with a fixed seed."""
    n_before = len(df)
    df = df.drop_duplicates(subset=FEATURES + [TARGET]).reset_index(drop=True)
    print(f"Dropped {n_before - len(df)} duplicate rows -> {len(df)} rows")
    train_val, test = train_test_split(df, test_size=TEST_SIZE, stratify=df[TARGET], random_state=RANDOM_SEED)
    val_frac = VAL_SIZE / (1 - TEST_SIZE)
    train, val = train_test_split(train_val, test_size=val_frac, stratify=train_val[TARGET], random_state=RANDOM_SEED)
    assert not (set(train[ID_COL]) & set(val[ID_COL]) or set(train[ID_COL]) & set(test[ID_COL])
                or set(val[ID_COL]) & set(test[ID_COL])), "Overlap between splits"
    return train, val, test


def load_splits():
    """Load saved splits as (X_train, y_train, X_val, y_val, X_test, y_test)."""
    out = []
    for name in ["train", "val", "test"]:
        d = pd.read_csv(DATA_PROCESSED / f"{name}.csv")
        out += [d[FEATURES], d[TARGET]]
    return tuple(out)


def save_metadata(train: pd.DataFrame, path) -> None:
    """Feature info the app needs: names, types, labels, valid ranges (from TRAIN only)."""
    Xc = clean_codes(train[FEATURES])
    meta = {
        "target": TARGET,
        "positive_class": "Default next month (1)",
        "features": FEATURES,
        "categorical": CATEGORICAL,
        "numeric": NUMERIC,
        "category_labels": {k: {str(c): l for c, l in v.items()} for k, v in CATEGORY_LABELS.items()},
        "pay_status_labels": {str(k): v for k, v in PAY_STATUS_LABELS.items()},
        "ranges": {c: {"min": float(Xc[c].min()), "max": float(Xc[c].max()),
                       "median": float(Xc[c].median())} for c in FEATURES},
        "random_seed": RANDOM_SEED,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    df = load_data()
    train, val, test = make_splits(df)
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    for name, d in [("train", train), ("val", val), ("test", test)]:
        d.to_csv(DATA_PROCESSED / f"{name}.csv", index=False)
        print(f"{name}: {d.shape}  default rate={d[TARGET].mean():.4f}")
    save_metadata(train, ARTIFACTS / "preprocessing" / "feature_metadata.json")

    # Sanity check: fit preprocessors on TRAIN only, transform val/test
    X_tr, y_tr, X_va, y_va, X_te, y_te = load_splits()
    lin = build_linear_preprocessor().fit(X_tr)
    print("Linear preprocessor output columns:", len(lin.get_feature_names_out()))
    print("Tree preprocessor output columns:", build_tree_preprocessor().fit(X_tr).transform(X_te).shape[1])
    print("Saved splits to", DATA_PROCESSED)

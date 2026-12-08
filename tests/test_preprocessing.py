import pandas as pd
import pytest

from src.config import DATA_PROCESSED, FEATURES, ID_COL, TARGET
from src.preprocessing import build_linear_preprocessor, build_tree_preprocessor, clean_codes, load_splits


def test_clean_codes_merges_undocumented_codes():
    X = pd.DataFrame([{f: 0 for f in FEATURES}] * 3)
    X.loc[:, "EDUCATION"] = [0, 5, 6]
    X.loc[:, "MARRIAGE"] = [0, 1, 2]
    out = clean_codes(X)
    assert out["EDUCATION"].tolist() == [4, 4, 4]
    assert out["MARRIAGE"].tolist() == [3, 1, 2]
    assert X["EDUCATION"].tolist() == [0, 5, 6]  # input not modified


@pytest.mark.skipif(not (DATA_PROCESSED / "train.csv").exists(), reason="run python -m src.preprocessing first")
def test_splits_disjoint_stratified_and_complete():
    parts = {n: pd.read_csv(DATA_PROCESSED / f"{n}.csv") for n in ["train", "val", "test"]}
    ids = [set(p[ID_COL]) for p in parts.values()]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])
    rates = [p[TARGET].mean() for p in parts.values()]
    assert max(rates) - min(rates) < 0.01
    assert all(len(p.columns) == len(FEATURES) + 2 for p in parts.values())


@pytest.mark.skipif(not (DATA_PROCESSED / "train.csv").exists(), reason="run python -m src.preprocessing first")
def test_preprocessors_fit_on_train_and_handle_new_rows():
    X_tr, _, _, _, X_te, _ = load_splits()
    lin = build_linear_preprocessor().fit(X_tr)
    assert lin.transform(X_te.head(5)).shape[0] == 5
    tree = build_tree_preprocessor().fit(X_tr)
    assert list(tree.transform(X_te.head(5)).columns) == FEATURES
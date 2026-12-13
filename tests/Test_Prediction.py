import json

import joblib
import numpy as np
import pandas as pd
import pytest

from src.config import ARTIFACTS, DATA_PROCESSED, FEATURES

MODEL = ARTIFACTS / "models" / "final_model.joblib"
pytestmark = pytest.mark.skipif(not MODEL.exists(), reason="run python -m src.train first")


@pytest.fixture(scope="module")
def model():
    return joblib.load(MODEL)


def test_model_reloads_and_predicts_probabilities(model):
    X = pd.read_csv(DATA_PROCESSED / "test.csv")[FEATURES].head(50)
    p = model.predict_proba(X)
    assert p.shape == (50, 2)
    assert np.allclose(p.sum(axis=1), 1)
    assert ((p >= 0) & (p <= 1)).all()


def test_metadata_consistent(model):
    meta = json.loads((ARTIFACTS / "models" / "model_metadata.json").read_text())
    assert meta["features"] == FEATURES
    assert 0 < meta["decision_threshold"] < 1
    assert meta["final_model"] in ("xgboost", "random_forest")


def test_single_new_observation(model):
    fm = json.loads((ARTIFACTS / "preprocessing" / "feature_metadata.json").read_text())
    x = pd.DataFrame([{f: fm["ranges"][f]["median"] for f in FEATURES}])
    assert 0 <= model.predict_proba(x)[0, 1] <= 1


def test_input_validation():
    from utils import validate_input
    fm = json.loads((ARTIFACTS / "preprocessing" / "feature_metadata.json").read_text())
    good = {f: fm["ranges"][f]["median"] for f in FEATURES}
    assert validate_input(good, fm)[0] == []
    bad = dict(good, AGE=5, PAY_1=12, PAY_AMT1=-10)
    errors, _ = validate_input(bad, fm)
    assert len(errors) == 3
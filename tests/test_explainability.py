import joblib
import numpy as np
import pandas as pd
import pytest

from src.config import ARTIFACTS, DATA_PROCESSED, FEATURES
from src.explainability import CONFIG_PATH, Explainers, agreement, fidelity_band

pytestmark = pytest.mark.skipif(not CONFIG_PATH.exists(), reason="run python -m src.explanation_evaluation first")


@pytest.fixture(scope="module")
def setup():
    model = joblib.load(ARTIFACTS / "models" / "final_model.joblib")
    ex = Explainers(model)
    x = pd.read_csv(DATA_PROCESSED / "test.csv")[FEATURES].iloc[0]
    return model, ex, x, ex.explain_lime(x), ex.explain_shap(x)


def test_shap_reconstruction(setup):
    model, _, x, _, s = setup
    assert s["log_odds"]["abs_error"] < 1e-4
    assert s["probability"]["abs_error"] < 1e-4
    p = model.predict_proba(x.to_frame().T)[0, 1]
    assert abs(s["probability"]["actual"] - p) < 1e-9


def test_lime_diagnostics(setup):
    model, _, x, l, _ = setup
    assert abs(l["blackbox_pred"] - model.predict_proba(x.to_frame().T)[0, 1]) < 1e-9
    assert l["weighted_r2"] <= 1 and l["unweighted_r2"] <= 1
    assert set(l["table"]["feature"]) <= set(FEATURES)


def test_lime_reproducible_with_seed(setup):
    _, ex, x, l, _ = setup
    again = ex.explain_lime(x)
    assert np.isclose(again["weighted_r2"], l["weighted_r2"])


def test_agreement_formula():
    lime = {"table": pd.DataFrame({"feature": ["A", "B", "C", "D"], "weight": [0.5, -0.4, 0.3, 0.1]})}
    shap = {"table": pd.DataFrame({"feature": ["A", "B", "D", "C"], "shap_probability": [0.6, 0.2, -0.15, 0.01]})}
    ag = agreement(lime, shap)
    assert ag["shared"] == ["A", "B"]
    assert ag["top_k_agreement"] == pytest.approx(2 / 3)
    assert ag["directional"] == {"A": "same", "B": "opposite"}
    assert ag["directional_agreement"] == 0.5


def test_fidelity_bands():
    assert fidelity_band(0.95) == "Excellent"
    assert fidelity_band(0.8) == "Good"
    assert fidelity_band(0.6).startswith("Moderate")
    assert fidelity_band(0.2).startswith("Poor")

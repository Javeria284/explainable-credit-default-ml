"""Loading artifacts, input validation and plain-language text for the Streamlit app (inference only)."""
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import ARTIFACTS, DATA_PROCESSED, FEATURES, REPORTS, TABLES  # noqa: E402
from src.preprocessing import PAY_STATUS_LABELS  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("credit-xai-app")

FEATURE_DESCRIPTIONS = {
    "LIMIT_BAL": "Credit limit (NT$)", "SEX": "Sex", "EDUCATION": "Education", "MARRIAGE": "Marital status",
    "AGE": "Age (years)",
    "PAY_1": "Repayment status, Sep 2005 (most recent)", "PAY_2": "Repayment status, Aug 2005",
    "PAY_3": "Repayment status, Jul 2005", "PAY_4": "Repayment status, Jun 2005",
    "PAY_5": "Repayment status, May 2005", "PAY_6": "Repayment status, Apr 2005",
    "BILL_AMT1": "Bill amount, Sep 2005 (NT$)", "BILL_AMT2": "Bill amount, Aug 2005 (NT$)",
    "BILL_AMT3": "Bill amount, Jul 2005 (NT$)", "BILL_AMT4": "Bill amount, Jun 2005 (NT$)",
    "BILL_AMT5": "Bill amount, May 2005 (NT$)", "BILL_AMT6": "Bill amount, Apr 2005 (NT$)",
    "PAY_AMT1": "Amount paid, Sep 2005 (NT$)", "PAY_AMT2": "Amount paid, Aug 2005 (NT$)",
    "PAY_AMT3": "Amount paid, Jul 2005 (NT$)", "PAY_AMT4": "Amount paid, Jun 2005 (NT$)",
    "PAY_AMT5": "Amount paid, May 2005 (NT$)", "PAY_AMT6": "Amount paid, Apr 2005 (NT$)",
}

# Hard limits: values outside are rejected. Soft limits (training range) only trigger a warning.
HARD_LIMITS = {"LIMIT_BAL": (1, 10_000_000), "AGE": (18, 100)}
for i in range(1, 7):
    HARD_LIMITS[f"BILL_AMT{i}"] = (-10_000_000, 10_000_000)
    HARD_LIMITS[f"PAY_AMT{i}"] = (0, 10_000_000)


def load_artifacts() -> dict:
    """Loads saved artifacts only. Never trains anything."""
    paths = {
        "model": ARTIFACTS / "models" / "final_model.joblib",
        "model_meta": ARTIFACTS / "models" / "model_metadata.json",
        "feature_meta": ARTIFACTS / "preprocessing" / "feature_metadata.json",
        "explainer_config": ARTIFACTS / "explainers" / "explainer_config.json",
    }
    missing = [str(p.relative_to(ROOT)) for p in paths.values() if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing artifacts: " + ", ".join(missing) +
                                ". Run training (python -m src.train) and python -m src.explanation_evaluation.")
    out = {"model": joblib.load(paths["model"]),
           "model_meta": json.loads(paths["model_meta"].read_text()),
           "feature_meta": json.loads(paths["feature_meta"].read_text()),
           "explainer_config": json.loads(paths["explainer_config"].read_text())}
    ev = REPORTS / "evaluation_summary.json"
    out["evaluation"] = json.loads(ev.read_text()) if ev.exists() else None
    out["tables"] = {p.stem: pd.read_csv(p) for p in TABLES.glob("*.csv")} if TABLES.exists() else {}
    ex_path = DATA_PROCESSED / "test.csv"
    out["examples"] = pd.read_csv(ex_path) if ex_path.exists() else None
    log.info("Artifacts loaded: model=%s threshold=%s", out["model_meta"]["final_model"],
             out["model_meta"]["decision_threshold"])
    return out


def validate_input(values: dict, feature_meta: dict):
    """Returns (errors, warnings). Errors block prediction; warnings flag values outside the training range."""
    errors, warnings = [], []
    for f in FEATURES:
        v = values.get(f)
        if v is None or (isinstance(v, float) and pd.isna(v)):
            errors.append(f"{FEATURE_DESCRIPTIONS[f]} is missing.")
            continue
        if f in HARD_LIMITS:
            lo, hi = HARD_LIMITS[f]
            if not lo <= v <= hi:
                errors.append(f"{FEATURE_DESCRIPTIONS[f]} must be between {lo:,} and {hi:,} (got {v:,}).")
                continue
        r = feature_meta["ranges"][f]
        if not r["min"] <= v <= r["max"]:
            warnings.append(f"{FEATURE_DESCRIPTIONS[f]} = {v:,} is outside the training range "
                            f"[{r['min']:,.0f}, {r['max']:,.0f}]; the prediction may be less reliable.")
    for i in range(1, 7):
        if values.get(f"PAY_{i}") not in PAY_STATUS_LABELS:
            errors.append(f"Repayment status month {i} must be one of {sorted(PAY_STATUS_LABELS)}.")
    return errors, warnings


def describe_value(feature: str, value: float, feature_meta: dict) -> str:
    if feature in feature_meta["category_labels"]:
        return feature_meta["category_labels"][feature].get(str(int(value)), str(value))
    if feature.startswith("PAY_") and not feature.startswith("PAY_AMT"):
        return PAY_STATUS_LABELS.get(int(value), str(value))
    return f"{value:,.0f}"


def plain_language(prob: float, threshold: float, shap_table: pd.DataFrame, feature_meta: dict, k: int = 3) -> str:
    label = "likely to DEFAULT" if prob >= threshold else "NOT likely to default"
    top = shap_table.reindex(shap_table["shap_probability"].abs().sort_values(ascending=False).index).head(k)
    ups = [f"{FEATURE_DESCRIPTIONS[r.feature]} ({describe_value(r.feature, r.value, feature_meta)})"
           for r in top.itertuples() if r.shap_probability > 0]
    downs = [f"{FEATURE_DESCRIPTIONS[r.feature]} ({describe_value(r.feature, r.value, feature_meta)})"
             for r in top.itertuples() if r.shap_probability < 0]
    text = (f"The model estimates a **{prob:.1%}** chance that this client defaults next month, so it classifies "
            f"the client as **{label}** (decision threshold {threshold:.0%}). ")
    if ups:
        text += "The factors that pushed the risk **up** the most were: " + "; ".join(ups) + ". "
    if downs:
        text += "The factors that pulled the risk **down** the most were: " + "; ".join(downs) + ". "
    text += ("These explanations describe how the model uses the information it was given; they are not proof "
             "that any factor *causes* default, and changing one value will not necessarily change the outcome.")
    return text.replace("$", "\\$")   # "NT$" twice would otherwise be rendered as LaTeX


DISCLAIMER = (
    "⚠️ **Limitations.** This is a university project model trained on 2005 data from one Taiwanese bank. "
    "Predictions are probabilities, not certainties (test ROC-AUC ≈ 0.78), and they can be wrong. LIME explanations "
    "are approximate: check the local fidelity R² (below 0.7 the course guidance says not to rely on them). "
    "SHAP values depend on the chosen background data. Neither method shows causation. "
    "The model uses sex, age and marital status, which raises fairness concerns. Do not use it for real credit decisions."
)
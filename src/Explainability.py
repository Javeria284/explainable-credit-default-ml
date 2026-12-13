import json

import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer
from scipy.special import expit
from sklearn.linear_model import Ridge

from src.config import ARTIFACTS, CATEGORICAL, FEATURES, RANDOM_SEED
from src.preprocessing import CATEGORY_LABELS, clean_codes

EXPLAINER_DIR = ARTIFACTS / "explainers"
LIME_DATA_PATH = EXPLAINER_DIR / "lime_training_data.csv"
SHAP_BG_PATH = EXPLAINER_DIR / "shap_background.csv"
CONFIG_PATH = EXPLAINER_DIR / "explainer_config.json"

LIME_NUM_FEATURES = 10        # features kept in the local surrogate (readable explanation)
LIME_NUM_SAMPLES = 5000       # perturbed samples per explanation
SHAP_BACKGROUND_SIZE = 100    # rows of training data defining the SHAP baseline (shap default max for TreeExplainer)
CLASS_EXPLAINED = 1           # we always explain P(default = 1)


# ----------------------------------------------------------------------------- helpers
def fidelity_band(r2: float) -> str:
    """Chapter 19 course heuristic bands (not a standard)."""
    if r2 > 0.9:
        return "Excellent"
    if r2 > 0.7:
        return "Good"
    if r2 > 0.5:
        return "Moderate - use with caution"
    return "Poor - do not rely on it"


class RecordingRidge(Ridge):
    """Ridge used as LIME's surrogate; also remembers the neighbourhood so we can compute
    the chapter's UNWEIGHTED R^2 next to LIME's weighted R^2 (exp.score)."""

    def fit(self, X, y, sample_weight=None):
        super().fit(X, y, sample_weight=sample_weight)
        self.X_, self.y_, self.w_ = X, y, sample_weight
        return self


def unweighted_r2(reg: RecordingRidge) -> float:
    pred = reg.predict(reg.X_)
    sse = float(np.sum((reg.y_ - pred) ** 2))
    sst = float(np.sum((reg.y_ - reg.y_.mean()) ** 2))
    return 1 - sse / sst if sst > 0 else float("nan")


def make_predict_fn(model):
    """LIME passes numpy arrays; the saved pipeline expects a DataFrame with the original column names."""
    def predict_fn(arr):
        return model.predict_proba(pd.DataFrame(np.asarray(arr), columns=FEATURES))
    return predict_fn


def lime_categorical_names():
    idx = {f: i for i, f in enumerate(FEATURES)}
    out = {}
    for col in CATEGORICAL:
        labels = CATEGORY_LABELS[col]
        out[idx[col]] = [labels.get(v, f"code {v}") for v in range(max(labels) + 1)]
    return out


# ----------------------------------------------------------------------------- build / save / load
def build_explainer_artifacts(X_train: pd.DataFrame, model_name: str) -> dict:
    """Run ONCE after training. Saves everything needed to rebuild the explainers."""
    EXPLAINER_DIR.mkdir(parents=True, exist_ok=True)
    Xc = clean_codes(X_train[FEATURES])
    Xc.to_csv(LIME_DATA_PATH, index=False)
    Xc.sample(SHAP_BACKGROUND_SIZE, random_state=RANDOM_SEED).to_csv(SHAP_BG_PATH, index=False)
    p = len(FEATURES)
    config = {
        "model": model_name,
        "class_explained": CLASS_EXPLAINED,
        "class_explained_label": "Default next month (1)",
        "lime": {"mode": "classification", "num_features": LIME_NUM_FEATURES, "num_samples": LIME_NUM_SAMPLES,
                 "kernel": "exp(-D^2 / (2 w^2)) on standardized features (lime package convention)",
                 "kernel_width": 0.75 * np.sqrt(p), "kernel_width_rule": "0.75 * sqrt(p), p = 23",
                 "discretize_continuous": True, "discretizer": "quartile", "default_seed": RANDOM_SEED,
                 "categorical_features": CATEGORICAL, "output": "P(default=1) from predict_proba",
                 "surrogate": "Ridge(alpha=1) on interpretable (binary) representation"},
        "shap": {"explainer": "TreeExplainer (TreeSHAP, exact)", "feature_perturbation": "interventional",
                 "background_rows": SHAP_BACKGROUND_SIZE, "background_source": "random sample of training set",
                 "scales": {"log_odds": "model_output='raw' (XGBoost margin) - primary, additive",
                            "probability": "model_output='probability' - same output as LIME, used for agreement"}},
        "agreement": {"top_k": 3, "ranking": "absolute importance", "lime_input": "LIME weights (probability scale)",
                      "shap_input": "SHAP values on probability scale (same output and class as LIME)"},
        "versions": {"shap": shap.__version__},
    }
    CONFIG_PATH.write_text(json.dumps(config, indent=2))
    return config


class Explainers:
    """Rebuilds LIME and SHAP explainers from saved artifacts (no retraining)."""

    def __init__(self, model):
        self.model = model
        self.predict_fn = make_predict_fn(model)
        self.config = json.loads(CONFIG_PATH.read_text())
        self.lime_data = pd.read_csv(LIME_DATA_PATH)[FEATURES]
        self.background = pd.read_csv(SHAP_BG_PATH)[FEATURES]
        self.prep = model.named_steps["prep"]
        self.estimator = model.named_steps["model"]
        bg = self.prep.transform(self.background)
        self.shap_logodds = shap.TreeExplainer(self.estimator, data=bg, model_output="raw",
                                               feature_perturbation="interventional")
        self.shap_prob = shap.TreeExplainer(self.estimator, data=bg, model_output="probability",
                                            feature_perturbation="interventional")

    def lime_explainer(self, seed=None, kernel_width=None):
        return LimeTabularExplainer(
            self.lime_data.values, mode="classification", feature_names=FEATURES,
            class_names=["No default", "Default"],
            categorical_features=[FEATURES.index(c) for c in CATEGORICAL],
            categorical_names=lime_categorical_names(), discretize_continuous=True,
            kernel_width=kernel_width, random_state=self.config["lime"]["default_seed"] if seed is None else seed)

    # ------------------------------------------------------------------ LIME
    def explain_lime(self, x: pd.Series, seed=None, kernel_width=None, num_features=None) -> dict:
        x = clean_codes(x[FEATURES].to_frame().T).iloc[0].astype(float)
        reg = RecordingRidge(alpha=1.0, fit_intercept=True, random_state=seed or RANDOM_SEED)
        exp = self.lime_explainer(seed, kernel_width).explain_instance(
            x.values, self.predict_fn, labels=(CLASS_EXPLAINED,),
            num_features=num_features or self.config["lime"]["num_features"],
            num_samples=self.config["lime"]["num_samples"], model_regressor=reg)
        bb = float(self.predict_fn(x.values.reshape(1, -1))[0, CLASS_EXPLAINED])
        rows = []
        for (fidx, w), (cond, _) in zip(exp.as_map()[CLASS_EXPLAINED], exp.as_list(label=CLASS_EXPLAINED)):
            rows.append({"feature": FEATURES[fidx], "condition": cond, "weight": float(w),
                         "value": float(x.iloc[fidx])})
        table = pd.DataFrame(rows).sort_values("weight", key=abs, ascending=False).reset_index(drop=True)
        r2w = float(exp.score)
        return {
            "table": table,
            "weighted_r2": r2w, "unweighted_r2": unweighted_r2(reg), "fidelity_band": fidelity_band(r2w),
            "blackbox_pred": bb, "surrogate_pred": float(np.ravel(exp.local_pred)[0]),
            "abs_gap": abs(bb - float(np.ravel(exp.local_pred)[0])),
            "intercept": float(exp.intercept[CLASS_EXPLAINED]),
            "seed": seed if seed is not None else self.config["lime"]["default_seed"],
            "kernel_width": kernel_width or self.config["lime"]["kernel_width"],
            "exp": exp,
        }

    # ------------------------------------------------------------------ SHAP
    def explain_shap(self, x: pd.Series) -> dict:
        X = self.prep.transform(x[FEATURES].to_frame().T.astype(float))
        sv_lo = self.shap_logodds(X)
        sv_p = self.shap_prob(X)
        actual_margin = float(self.estimator.predict(X, output_margin=True)[0])
        actual_prob = float(self.model.predict_proba(x[FEATURES].to_frame().T.astype(float))[0, CLASS_EXPLAINED])
        base_lo, vals_lo = float(np.ravel(sv_lo.base_values)[0]), sv_lo.values[0]
        base_p, vals_p = float(np.ravel(sv_p.base_values)[0]), sv_p.values[0]
        recon_lo, recon_p = base_lo + vals_lo.sum(), base_p + vals_p.sum()
        table = pd.DataFrame({"feature": FEATURES, "value": X.iloc[0].values.astype(float),
                              "shap_log_odds": vals_lo, "shap_probability": vals_p})
        table = table.sort_values("shap_log_odds", key=abs, ascending=False).reset_index(drop=True)
        return {
            "table": table,
            "log_odds": {"scale": "log-odds (XGBoost raw margin) for class 1 = default",
                         "baseline": base_lo, "sum_shap": float(vals_lo.sum()), "reconstructed": float(recon_lo),
                         "actual": actual_margin, "abs_error": abs(actual_margin - recon_lo),
                         "baseline_as_probability": float(expit(base_lo)),
                         "reconstructed_as_probability": float(expit(recon_lo))},
            "probability": {"scale": "probability of class 1 = default",
                            "baseline": base_p, "sum_shap": float(vals_p.sum()), "reconstructed": float(recon_p),
                            "actual": actual_prob, "abs_error": abs(actual_prob - recon_p)},
            "explanation": sv_lo[0],          # shap.Explanation for waterfall plot (log-odds)
            "explanation_prob": sv_p[0],
        }


# ----------------------------------------------------------------------------- agreement
def top_k(series_by_feature: pd.Series, k=3) -> list:
    return list(series_by_feature.abs().sort_values(ascending=False).index[:k])


def agreement(lime_res: dict, shap_res: dict, k=3) -> dict:
    """Top-k agreement = |top-k LIME ∩ top-k SHAP| / k, using features ranked by absolute importance.
    Both are already in original feature space (tree pipeline keeps the 23 inputs, no one-hot columns),
    both explain the same instance, the same model and P(default=1)."""
    lw = lime_res["table"].set_index("feature")["weight"]
    sv = shap_res["table"].set_index("feature")["shap_probability"]
    lt, st_ = top_k(lw, k), top_k(sv, k)
    shared = [f for f in lt if f in st_]
    same = [f for f in shared if np.sign(lw[f]) == np.sign(sv[f])]
    return {
        "lime_top": lt, "shap_top": st_, "shared": shared,
        "n_shared": len(shared), "top_k_agreement": len(shared) / k,
        "directional": {f: ("same" if f in same else "opposite") for f in shared},
        "directional_agreement": (len(same) / len(shared)) if shared else float("nan"),
    }


def predict_label(prob: float, threshold: float) -> str:
    return "Default" if prob >= threshold else "No default"
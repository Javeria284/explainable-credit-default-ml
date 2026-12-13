"""Explainable credit-default prediction app (Streamlit). Inference only: loads saved artifacts, never retrains.

Run locally:  streamlit run app/app.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from components import (BRAND, facts, hero, lime_bar, risk_meter, shap_bar, shap_waterfall,  # noqa: E402
                        top3_cards)
from theme import apply_theme  # noqa: E402
from utils import (DISCLAIMER, FEATURE_DESCRIPTIONS, describe_value, load_artifacts, log,  # noqa: E402
                   plain_language, validate_input)
from src.config import FEATURES, FIGURES  # noqa: E402
from src.explainability import Explainers, agreement, predict_label  # noqa: E402
from src.preprocessing import CATEGORY_LABELS, PAY_STATUS_LABELS  # noqa: E402

st.set_page_config(page_title="Explainable Credit Default Prediction", page_icon="💳", layout="wide")
apply_theme()


@st.cache_resource(show_spinner="Loading model and explainers ...")
def get_resources():
    art = load_artifacts()
    art["explainers"] = Explainers(art["model"])   # rebuilt from saved background/config, no training
    return art


try:
    R = get_resources()
except Exception as e:  # noqa: BLE001
    log.exception("Failed to load artifacts")
    st.error(f"The app could not load its saved model artifacts: {e}")
    st.stop()

MODEL, META, FMETA, EX = R["model"], R["model_meta"], R["feature_meta"], R["explainers"]
THR = META["decision_threshold"]
MODEL_NAMES = {"xgboost": "XGBoost", "random_forest": "Random Forest", "logistic_regression": "Logistic Regression"}


def x_key(x: pd.Series) -> tuple:
    return tuple(float(x[f]) for f in FEATURES)


@st.cache_data(show_spinner=False, max_entries=64)
def cached_explanations(key: tuple):
    x = pd.Series(dict(zip(FEATURES, key)))
    lime_res = EX.explain_lime(x)
    shap_res = EX.explain_shap(x)
    ag = agreement(lime_res, shap_res)
    lime_res = {k: v for k, v in lime_res.items() if k != "exp"}
    return lime_res, shap_res, ag


def get_explanations():
    x = st.session_state.get("x")
    if x is None:
        return None
    with st.spinner("Computing LIME (5,000 perturbed samples) and SHAP explanations ..."):
        return cached_explanations(x_key(x))


def go_to(name: str):
    """Button callback: switch page by setting the navigation radio."""
    st.session_state["page"] = name


def need_prediction():
    st.info("First enter a client on the **Make a Prediction** page and click **Predict**.", icon=":material/arrow_forward:")
    st.button("Make a prediction", type="primary", icon=":material/edit_note:", on_click=go_to, args=("Make a Prediction",))


# ----------------------------------------------------------------------------- sidebar
st.sidebar.html(BRAND)
PAGES = ["Home", "Make a Prediction", "LIME Explanation", "SHAP Explanation", "Explanation Agreement",
         "Model Information", "Evaluation Results"]
page = st.sidebar.radio("Navigate", PAGES, key="page", label_visibility="collapsed")
if "x" in st.session_state:
    st.sidebar.success(f"Current client: P(default) = {st.session_state['prob']:.1%}")
st.sidebar.caption(f"Model: {MODEL_NAMES.get(META['final_model'], META['final_model'])} · "
                   f"threshold {THR:.2f} · trained {META['trained_at_utc'][:10]}")


# ----------------------------------------------------------------------------- pages
def page_home():
    st.html(hero(
        "Explainable Credit Card Default Prediction",
        "This app predicts whether a credit card client will <b>default on next month's payment</b> and explains "
        "each prediction with <b>LIME</b> and <b>SHAP</b>, together with diagnostics that show how far those explanations "
        "can be trusted."))
    st.button("Make a prediction", type="primary", icon=":material/arrow_forward:", on_click=go_to,
              args=("Make a Prediction",))
    tm = META["test_metrics"]
    c = st.columns(4)
    c[0].metric("Test ROC-AUC", f"{tm['at_0.5']['roc_auc']:.3f}")
    c[1].metric("Test PR-AUC", f"{tm['at_0.5']['pr_auc']:.3f}")
    c[2].metric(f"Recall @ {THR:.2f}", f"{tm['at_tuned_threshold']['recall']:.3f}")
    c[3].metric(f"F1 @ {THR:.2f}", f"{tm['at_tuned_threshold']['f1']:.3f}")
    st.subheader("Project summary")
    st.html(facts([
        ("Dataset", "UCI <i>Default of Credit Card Clients</i> (Taiwan, 2005), 30,000 clients, 23 input features, CC BY 4.0"),
        ("Objective", "Binary classification: default next month (1) vs no default (0); 22.1% positives"),
        ("Selected model", f"{MODEL_NAMES.get(META['final_model'])} (best validation ROC-AUC among black-box models), "
                           "compared with Logistic Regression and Random Forest"),
        ("Decision threshold", f"{THR:.2f} (maximises F1 on the validation set)"),
        ("Explanations", "LIME (local surrogate, Ch. 19) with local weighted R²; SHAP TreeExplainer (Ch. 20) with "
                         "reconstruction check; top-3 agreement"),
        ("MLOps", "Saved artifacts loaded at start-up; the app never retrains"),
    ]))
    st.markdown("**How to use:** go to *Make a Prediction*, enter a client (or load an example), click **Predict**, "
                "then open the LIME, SHAP and Agreement pages.")
    st.warning(DISCLAIMER)


PAY_COLS = [f"PAY_{i}" for i in range(1, 7)]


def _widget_value(f, v):
    """Convert a stored value into the type/option the widget expects (codes as int, amounts as float)."""
    if f in CATEGORY_LABELS:
        v = int(v)
        if v not in CATEGORY_LABELS[f]:                      # undocumented codes -> "Other"
            v = max(CATEGORY_LABELS[f])
        return v
    if f in PAY_COLS:
        v = int(v)
        return v if v in PAY_STATUS_LABELS else 0
    return float(v)


def set_form_values(values: dict):
    """Write values into the widgets' session-state keys. Must run BEFORE the widgets are drawn."""
    st.session_state["form_values"] = dict(values)
    for f in FEATURES:
        st.session_state[f"in_{f}"] = _widget_value(f, values[f])


def ensure_form_state():
    """Streamlit forgets widget values when you switch pages; restore the last values (or medians)."""
    if any(f"in_{f}" not in st.session_state for f in FEATURES):
        set_form_values(st.session_state.get("form_values") or
                        {f: FMETA["ranges"][f]["median"] for f in FEATURES})


def input_form():
    def num(f, step=1000.0, minv=None):
        return st.number_input(FEATURE_DESCRIPTIONS[f], step=step, min_value=minv, format="%.0f", key=f"in_{f}")

    def cat(f):
        return st.selectbox(FEATURE_DESCRIPTIONS[f], list(CATEGORY_LABELS[f].keys()),
                            format_func=lambda v: CATEGORY_LABELS[f][v], key=f"in_{f}")

    def pay(f):
        return st.selectbox(FEATURE_DESCRIPTIONS[f], list(PAY_STATUS_LABELS.keys()),
                            format_func=lambda v: f"{v}: {PAY_STATUS_LABELS[v]}", key=f"in_{f}")

    vals = {}
    with st.form("client_form"):
        st.markdown("##### Client profile")
        c = st.columns(5)
        with c[0]:
            vals["LIMIT_BAL"] = num("LIMIT_BAL", 10000.0, 0.0)
        with c[1]:
            vals["SEX"] = cat("SEX")
        with c[2]:
            vals["EDUCATION"] = cat("EDUCATION")
        with c[3]:
            vals["MARRIAGE"] = cat("MARRIAGE")
        with c[4]:
            vals["AGE"] = num("AGE", 1.0, 0.0)
        st.markdown("##### Repayment status (−2 no use, −1 paid in full, 0 revolving, k = months late)")
        c = st.columns(6)
        for i in range(1, 7):
            with c[i - 1]:
                vals[f"PAY_{i}"] = pay(f"PAY_{i}")
        st.markdown("##### Bill statement amounts (NT$, negative = credit balance)")
        c = st.columns(6)
        for i in range(1, 7):
            with c[i - 1]:
                vals[f"BILL_AMT{i}"] = num(f"BILL_AMT{i}")
        st.markdown("##### Amounts paid (NT$)")
        c = st.columns(6)
        for i in range(1, 7):
            with c[i - 1]:
                vals[f"PAY_AMT{i}"] = num(f"PAY_AMT{i}", 1000.0, 0.0)
        submitted = st.form_submit_button("Predict", type="primary", width="stretch", icon=":material/insights:")
    return submitted, vals


def page_predict():
    st.title("Make a Prediction")
    ensure_form_state()
    c1, c2 = st.columns([1, 2], vertical_alignment="center")
    with c1:
        if R["examples"] is not None and st.button("Load a random test-set client", icon=":material/shuffle:"):
            row = R["examples"].sample(1).iloc[0]
            set_form_values({f: float(row[f]) for f in FEATURES})   # fills the form below
            st.session_state["example_label"] = int(row["default"]) if "default" in row else None
            st.session_state.pop("x", None)      # old prediction no longer matches the form
            st.session_state.pop("prob", None)
    with c2:
        if st.session_state.get("example_label") is not None:
            st.caption(f"Loaded a held-out test client (true outcome: "
                       f"{'Default' if st.session_state['example_label'] == 1 else 'No default'}). "
                       "Edit any value if you like, then click **Predict**.")
    submitted, vals = input_form()
    if submitted:
        errors, warnings = validate_input(vals, FMETA)
        if errors:
            for e in errors:
                st.error(e)
            log.warning("Input rejected: %s", errors)
            return
        for w in warnings:
            st.warning(w)
        try:
            x = pd.Series(vals, dtype=float)[FEATURES]
            prob = float(MODEL.predict_proba(x.to_frame().T)[0, 1])
        except Exception as e:  # noqa: BLE001
            log.exception("Prediction failed")
            st.error(f"Prediction failed: {e}")
            return
        if {f: _widget_value(f, v) for f, v in vals.items()} != \
                {f: _widget_value(f, v) for f, v in st.session_state.get("form_values", {}).items()}:
            st.session_state["example_label"] = None   # values were edited: no longer the original test client
        st.session_state["form_values"] = dict(vals)
        st.session_state.update(x=x, prob=prob)
        log.info("Prediction made: p=%.4f", prob)
        st.toast(f"Prediction ready: {prob:.1%} chance of default", icon=":material/check_circle:")

    if "x" in st.session_state:
        prob = st.session_state["prob"]
        label = predict_label(prob, THR)
        st.divider()
        st.subheader("Prediction")
        c = st.columns(3)
        c[0].metric("Predicted class", label)
        c[1].metric("P(default = 1)", f"{prob:.1%}")
        c[2].metric("P(no default = 0)", f"{1 - prob:.1%}")
        st.html(risk_meter(prob, THR))
        res = get_explanations()
        if res:
            st.markdown("#### In plain language")
            st.markdown(plain_language(prob, THR, res[1]["table"], FMETA))
        st.caption("Open the LIME, SHAP and Agreement pages for the full explanations and diagnostics.")
        for col, name in zip(st.columns(3), ["LIME Explanation", "SHAP Explanation", "Explanation Agreement"]):
            col.button(name, width="stretch", on_click=go_to, args=(name,), key=f"go_{name}")
        st.warning(DISCLAIMER)
    else:
        st.info("Fill in the form (or load a random client) and click **Predict**.")

def page_lime():
    st.title("LIME Explanation")
    res = get_explanations()
    if res is None:
        return need_prediction()
    lime_res, _, _ = res
    cfg = EX.config["lime"]
    st.markdown(f"**Explained output:** probability of class **1 = Default** from the deployed "
                f"{MODEL_NAMES.get(META['final_model'])} model.")
    c = st.columns(4)
    c[0].metric("Local weighted fidelity R²", f"{lime_res['weighted_r2']:.3f}")
    c[1].metric("Black-box prediction", f"{lime_res['blackbox_pred']:.3f}")
    c[2].metric("Surrogate prediction", f"{lime_res['surrogate_pred']:.3f}",
                delta=f"{lime_res['surrogate_pred'] - lime_res['blackbox_pred']:+.3f} vs black box",
                delta_color="off")
    c[3].metric("Fidelity band (Ch. 19)", lime_res["fidelity_band"].split(" -")[0])
    band = lime_res["fidelity_band"]
    msg = (f"Fidelity band: **{band}**. Course guidance: R² > 0.9 excellent, 0.7–0.9 good, 0.5–0.7 moderate, "
           "≤ 0.5 poor (do not rely on it).")
    (st.success if lime_res["weighted_r2"] > 0.7 else st.warning if lime_res["weighted_r2"] > 0.5 else st.error)(msg)
    st.html(lime_bar(lime_res["table"]))
    t = lime_res["table"].copy()
    t["direction"] = np.where(t["weight"] > 0, "↑ raises risk", "↓ lowers risk")
    t["description"] = t["feature"].map(FEATURE_DESCRIPTIONS)
    st.dataframe(t[["condition", "description", "weight", "direction"]].round(4), hide_index=True,
                 width="stretch")
    with st.expander("What do these numbers mean?"):
        st.markdown(f"""
- **Black-box prediction**: the real model's probability of default for this client.
- **Surrogate prediction**: what LIME's simple local linear model predicts at the same client (intercept {lime_res['intercept']:.3f} + the weights of the conditions that are true).
- **Local weighted R²**: how well the simple model reproduces the black box on {cfg['num_samples']:,} perturbed samples around this client, weighted by closeness (kernel exp(−D²/2w²), w = 0.75·√23 = {cfg['kernel_width']:.2f}). Unweighted R² (Ch. 19 formula 1 − SSE/SST): **{lime_res['unweighted_r2']:.3f}**.
- A surrogate can match the black box *at the point* (small gap) and still have low R², meaning it does not capture how the model behaves *around* the point. Then the weights should be read with caution.
- Settings: {cfg['num_features']} features, quartile discretisation, random seed {lime_res['seed']}. LIME is random: other seeds can change the weights slightly (see Evaluation Results → seed stability).
""")


def page_shap():
    st.title("SHAP Explanation")
    res = get_explanations()
    if res is None:
        return need_prediction()
    _, shap_res, _ = res
    lo, pr = shap_res["log_odds"], shap_res["probability"]
    st.markdown("**Explained output:** class **1 = Default**. Primary scale: **log-odds** (XGBoost raw margin), "
                "where SHAP values add up exactly. Explainer: TreeExplainer (TreeSHAP, exact), "
                f"background = {EX.config['shap']['background_rows']} random training rows.")
    st.subheader("Reconstruction check: baseline + Σ SHAP = model output")
    c = st.columns(5)
    c[0].metric("Baseline E[f(X)]", f"{lo['baseline']:.4f}")
    c[1].metric("Sum of SHAP values", f"{lo['sum_shap']:+.4f}")
    c[2].metric("Reconstructed output", f"{lo['reconstructed']:.4f}")
    c[3].metric("Actual model output", f"{lo['actual']:.4f}")
    c[4].metric("Absolute error", f"{lo['abs_error']:.2e}")
    st.caption(f"Scale: {lo['scale']}. In probability terms the baseline is {lo['baseline_as_probability']:.3f} and "
               f"the output is {lo['reconstructed_as_probability']:.3f}. Individual log-odds contributions are NOT "
               "percentage points (Ch. 20).")
    ok = lo["abs_error"] < 1e-4
    (st.success if ok else st.error)(
        "Reconstruction verified (error is floating-point rounding)." if ok else "Reconstruction error is large!")
    st.html(shap_waterfall(shap_res["explanation"]))
    with st.expander("Same explanation on the probability scale (used for LIME–SHAP agreement)"):
        c = st.columns(4)
        c[0].metric("Baseline", f"{pr['baseline']:.4f}")
        c[1].metric("Reconstructed", f"{pr['reconstructed']:.4f}")
        c[2].metric("Actual P(default)", f"{pr['actual']:.4f}")
        c[3].metric("Absolute error", f"{pr['abs_error']:.2e}")
        st.html(shap_bar(shap_res["table"]))
    t = shap_res["table"].copy()
    t["description"] = t["feature"].map(FEATURE_DESCRIPTIONS)
    t["input value"] = [describe_value(f, v, FMETA) for f, v in zip(t["feature"], t["value"])]
    st.dataframe(t[["feature", "description", "input value", "shap_log_odds", "shap_probability"]].round(4),
                 hide_index=True, width="stretch")


def page_agreement():
    st.title("LIME vs SHAP Agreement")
    res = get_explanations()
    if res is None:
        return need_prediction()
    lime_res, shap_res, ag = res
    st.html(top3_cards(ag["lime_top"], ag["shap_top"], ag["shared"]))
    c = st.columns(2)
    c[0].metric("Top-3 agreement", f"{ag['n_shared']}/3 = {ag['top_k_agreement']:.2%}")
    da = ag["directional_agreement"]
    c[1].metric("Directional agreement (shared features)", "n/a (no shared features)" if np.isnan(da) else f"{da:.0%}")
    if ag["shared"]:
        lw = lime_res["table"].set_index("feature")["weight"]
        sv = shap_res["table"].set_index("feature")["shap_probability"]
        st.dataframe(pd.DataFrame({"feature": ag["shared"], "LIME weight": [lw[f] for f in ag["shared"]],
                                   "SHAP value (prob.)": [sv[f] for f in ag["shared"]],
                                   "direction": [ag["directional"][f] for f in ag["shared"]]}).round(4),
                     hide_index=True, width="stretch")
    n = ag["n_shared"]
    interp = {3: "Both methods point to the same three drivers, which strengthens confidence in this explanation.",
              2: "The methods mostly agree: two of the three main drivers are the same.",
              1: "Only one main driver is shared, so treat the details of either explanation with caution.",
              0: "The methods disagree on the main drivers. Check the LIME fidelity R² and prefer SHAP, which is exact "
                 "for this tree model."}[n]
    st.info(interp + " LIME measures how the prediction changes when the client's values move *locally*; SHAP splits "
            "the gap between this client and the *average* client. They answer different questions, so some "
            "disagreement is expected, especially when LIME's R² is low or features are strongly correlated "
            "(e.g. monthly bill amounts).")
    st.caption("Method: features ranked by absolute importance; agreement = shared top-3 / 3. Both methods explain the "
               "same client, the same model and the same output (probability of default); both use the 23 original "
               "input features, so no encoded columns need to be merged.")


def page_model_info():
    st.title("Model Information")
    tm = META["test_metrics"]
    st.markdown(f"**Final model:** {MODEL_NAMES.get(META['final_model'])} · **selection rule:** "
                f"{META['selection_rule']} · **threshold:** {THR} ({META['threshold_rule']})")
    st.json(META["best_params"], expanded=False)
    st.subheader("Test-set performance")
    st.dataframe(pd.DataFrame(tm).T.round(4), width="stretch")
    if "model_comparison_test" in R["tables"]:
        st.subheader("All models on the test set")
        st.dataframe(R["tables"]["model_comparison_test"].round(4), hide_index=True, width="stretch")
    c = st.columns(3)
    for col, name in zip(c, ["test_roc_curves.png", "test_pr_curves.png", "test_confusion_matrix.png"]):
        if (FIGURES / name).exists():
            col.image(str(FIGURES / name))
    st.subheader("Dataset")
    st.markdown("UCI Default of Credit Card Clients (Yeh & Lien, 2009): 30,000 Taiwanese clients (Apr–Sep 2005); "
                "23 features (credit limit, demographics, 6 months of repayment status, bill and payment amounts); "
                "22.1% defaulted. 35 duplicates removed; undocumented EDUCATION/MARRIAGE codes merged into *Other*; "
                "stratified 70/15/15 split (seed 42).")
    st.subheader("Limitations")
    st.markdown("""
- Moderate discrimination (ROC-AUC ≈ 0.78): many defaulters are missed and some safe clients are flagged.
- Data are from 2005 and one bank and country; behaviour may differ today (data drift).
- Uses sex, age and marital status. The group audit shows similar true-positive rates for men and women but a higher false-positive rate for men.
- Explanations describe model behaviour, not causes. LIME local fidelity on this model is generally low.
""")
    with st.expander("Artifact and version information"):
        st.json({"versions": META["versions"], "trained_at_utc": META["trained_at_utc"],
                 "explainer_config": EX.config})


def page_evaluation():
    st.title("Evaluation of Explanations")
    ev = R["evaluation"]
    if ev is None:
        st.warning("Evaluation results not found. Run `python -m src.explanation_evaluation`.")
        return
    s = ev["summary"]
    st.markdown(f"Explanations were evaluated on **{s['n_observations']} randomly selected held-out test clients** "
                "(seed 42).")
    rows = [("LIME local weighted R²", s["lime_fidelity_weighted_r2"]),
            ("LIME unweighted R² (Ch. 19)", s["lime_unweighted_r2"]),
            ("SHAP reconstruction error (log-odds)", s["shap_reconstruction_error_logodds"]),
            ("Top-3 agreement", s["top3_agreement"])]
    st.dataframe(pd.DataFrame([{"metric": n, **{k: v[k] for k in ["mean", "median", "std", "min", "max"]}}
                               for n, v in rows]), hide_index=True, width="stretch")
    d = s["directional_agreement"]
    st.markdown(f"**Directional agreement:** {d['n_with_shared']} clients had at least one shared top-3 feature; "
                f"mean {d['mean']:.1%}, median {d['median']:.0%}; signs fully consistent for "
                f"{d['fully_consistent_share']:.1%} of them. **Top-3 agreement distribution:** "
                f"{s['top3_agreement_distribution']}. **LIME fidelity bands:** {s['lime_fidelity_bands']}.")
    if (FIGURES / "explanation_evaluation_distributions.png").exists():
        st.image(str(FIGURES / "explanation_evaluation_distributions.png"))
    st.subheader("Representative cases")
    titles = {"case1_high_fidelity_strong_agreement": "Case 1 — highest LIME fidelity among full-agreement cases",
              "case2_low_fidelity": "Case 2 — lowest LIME fidelity",
              "case3_disagreement": "Case 3 — strongest LIME–SHAP disagreement"}
    for key, c in ev["cases"].items():
        m = c["metrics"]
        with st.expander(f"{titles.get(key, key)} (observation {c['observation_id']})"):
            st.markdown(f"P(default) = **{m['pred_prob']:.3f}**, actual = **{'Default' if c['actual_label'] else 'No default'}**, "
                        f"LIME R² = **{m['lime_fidelity']:.3f}**, SHAP error = **{m['shap_reconstruction_error']:.1e}**, "
                        f"top-3 agreement = **{m['top3_agreement']:.2f}**, directional = **{m['directional_agreement']}**")
            st.markdown(f"LIME top 3: `{m['lime_top3']}` · SHAP top 3: `{m['shap_top3']}`")
            cc = st.columns(2)
            for col, suffix in zip(cc, ["_lime.png", "_shap_waterfall.png"]):
                if (FIGURES / f"{key}{suffix}").exists():
                    col.image(str(FIGURES / f"{key}{suffix}"))
            st.json(c["input"], expanded=False)
    st.subheader("LIME seed stability (5 seeds)")
    stb = ev["seed_stability"]
    st.markdown(f"Observation **{stb['observation_id']}**: {stb['distinct_top3_sets']} distinct top-3 sets across 5 seeds; "
                f"always in top 3: **{', '.join(stb['features_always_top3']) or 'none'}**; sign flips: "
                f"**{'yes' if stb['any_sign_flip'] else 'none'}**.")
    if "lime_seed_stability_summary" in R["tables"]:
        st.dataframe(R["tables"]["lime_seed_stability_summary"].rename(columns={"Unnamed: 0": "feature"}).round(4),
                     hide_index=True, width="stretch")
    if (FIGURES / "lime_seed_stability.png").exists():
        st.image(str(FIGURES / "lime_seed_stability.png"))
    st.subheader("Global view")
    c = st.columns(2)
    for col, name in zip(c, ["shap_beeswarm.png", "shap_bar.png"]):
        if (FIGURES / name).exists():
            col.image(str(FIGURES / name))
    g = ev["global"]["global_surrogate"]
    st.markdown(f"**Global surrogate (Ch. 19):** depth-3 tree imitating XGBoost, test fidelity R² = **{g['test_r2']:.3f}** "
                f"({g['band']}), agreement at threshold = **{g['test_agreement_at_threshold']:.1%}**.")
    if "group_audit_sex" in R["tables"]:
        st.markdown("**Group audit by sex (test set):**")
        st.dataframe(R["tables"]["group_audit_sex"].round(4), hide_index=True, width="stretch")


{"Home": page_home, "Make a Prediction": page_predict, "LIME Explanation": page_lime,
 "SHAP Explanation": page_shap, "Explanation Agreement": page_agreement, "Model Information": page_model_info,
 "Evaluation Results": page_evaluation}[page]()
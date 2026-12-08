"""Phase 4 run-once script: builds explainer artifacts, evaluates explanations on N random test observations,
selects the 3 case studies, runs the 5-seed LIME stability check, and global analyses (Ch.19/20).

Run:  python -m src.explanation_evaluation           (uses N_EVAL_OBSERVATIONS from config)
      python -m src.explanation_evaluation --n 50
"""
import argparse
import json
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.inspection import permutation_importance
from sklearn.metrics import r2_score
from sklearn.tree import DecisionTreeRegressor, plot_tree

from src.config import (ARTIFACTS, CATEGORICAL, FEATURES, FIGURES, N_EVAL_OBSERVATIONS, RANDOM_SEED,
                        REPORTS, TABLES, TARGET)
from src.explainability import Explainers, agreement, build_explainer_artifacts, fidelity_band
from src.preprocessing import CATEGORY_LABELS, clean_codes, load_splits

EVAL_DIR = ARTIFACTS / "evaluation"
STABILITY_SEEDS = [1, 2, 3, 4, 5]


def evaluate(ex: Explainers, X_te, y_te, n: int):
    idx = X_te.sample(n, random_state=RANDOM_SEED).index
    rows, details = [], {}
    for i, oid in enumerate(idx, 1):
        x = X_te.loc[oid]
        lr, sr = ex.explain_lime(x), ex.explain_shap(x)
        ag = agreement(lr, sr)
        rows.append({
            "observation_id": int(oid), "actual": int(y_te.loc[oid]), "pred_prob": lr["blackbox_pred"],
            "lime_fidelity": lr["weighted_r2"], "lime_unweighted_r2": lr["unweighted_r2"],
            "lime_band": fidelity_band(lr["weighted_r2"]),
            "blackbox_pred": lr["blackbox_pred"], "surrogate_pred": lr["surrogate_pred"], "surrogate_gap": lr["abs_gap"],
            "shap_baseline_logodds": sr["log_odds"]["baseline"],
            "shap_reconstruction_error": sr["log_odds"]["abs_error"],
            "shap_reconstruction_error_prob": sr["probability"]["abs_error"],
            "lime_top3": "|".join(ag["lime_top"]), "shap_top3": "|".join(ag["shap_top"]),
            "shared_features": "|".join(ag["shared"]), "n_shared": ag["n_shared"],
            "top3_agreement": ag["top_k_agreement"], "directional_agreement": ag["directional_agreement"],
        })
        details[int(oid)] = {"lime": lr["table"].to_dict("records"), "shap": sr["table"].to_dict("records"),
                             "agreement": ag, "x": {f: float(x[f]) for f in FEATURES}}
        print(f"  {i}/{n}  id={oid}  R2={lr['weighted_r2']:.3f}  agree={ag['top_k_agreement']:.2f}  "
              f"shap_err={sr['log_odds']['abs_error']:.2e}")
    return pd.DataFrame(rows), details


def summarise(df: pd.DataFrame) -> dict:
    def mm(c):
        return {"mean": float(df[c].mean()), "median": float(df[c].median()), "std": float(df[c].std()),
                "min": float(df[c].min()), "max": float(df[c].max())}
    d = df["directional_agreement"].dropna()
    return {
        "n_observations": int(len(df)),
        "lime_fidelity_weighted_r2": mm("lime_fidelity"),
        "lime_unweighted_r2": mm("lime_unweighted_r2"),
        "lime_fidelity_bands": df["lime_band"].value_counts().to_dict(),
        "surrogate_abs_gap": mm("surrogate_gap"),
        "shap_reconstruction_error_logodds": mm("shap_reconstruction_error"),
        "shap_reconstruction_error_probability": mm("shap_reconstruction_error_prob"),
        "top3_agreement": mm("top3_agreement"),
        "top3_agreement_distribution": {f"{int(k*3)}/3": int(v) for k, v in
                                        df["top3_agreement"].value_counts().sort_index().items()},
        "directional_agreement": {"n_with_shared": int(len(d)), "mean": float(d.mean()) if len(d) else None,
                                  "median": float(d.median()) if len(d) else None,
                                  "fully_consistent_share": float((d == 1).mean()) if len(d) else None},
    }


def pick_cases(df: pd.DataFrame) -> dict:
    """Chosen from the ACTUAL results; each observation used once."""
    used, cases = set(), {}
    best = df[df["top3_agreement"] == df["top3_agreement"].max()].sort_values("lime_fidelity", ascending=False)
    cases["case1_high_fidelity_strong_agreement"] = int(best.iloc[0]["observation_id"])
    used.add(cases["case1_high_fidelity_strong_agreement"])
    low = df[~df["observation_id"].isin(used)].sort_values("lime_fidelity")
    cases["case2_low_fidelity"] = int(low.iloc[0]["observation_id"])
    used.add(cases["case2_low_fidelity"])
    dis = df[~df["observation_id"].isin(used)].sort_values(
        ["top3_agreement", "directional_agreement"], na_position="first")
    cases["case3_disagreement"] = int(dis.iloc[0]["observation_id"])
    return cases


def describe_x(x: dict) -> dict:
    out = dict(x)
    for c in CATEGORICAL:
        out[c] = CATEGORY_LABELS[c].get(int(x[c]), x[c])
    return out


def seed_stability(ex: Explainers, x: pd.Series, oid: int):
    rows, tops = [], {}
    for s in STABILITY_SEEDS:
        r = ex.explain_lime(x, seed=s)
        t = r["table"].copy()
        t["rank"] = np.arange(1, len(t) + 1)
        tops[s] = list(t["feature"][:3])
        for _, row in t.iterrows():
            rows.append({"seed": s, "feature": row["feature"], "condition": row["condition"],
                         "weight": row["weight"], "rank": row["rank"], "weighted_r2": r["weighted_r2"],
                         "surrogate_pred": r["surrogate_pred"]})
    long = pd.DataFrame(rows)
    wide = long.pivot_table(index="feature", columns="seed", values="weight")
    rank = long.pivot_table(index="feature", columns="seed", values="rank")
    summ = pd.DataFrame({
        "times_selected_of_5": wide.notna().sum(axis=1),
        "times_in_top3_of_5": pd.Series({f: sum(f in t for t in tops.values()) for f in wide.index}),
        "mean_weight": wide.mean(axis=1), "sd_weight": wide.std(axis=1),
        "cv_sd_over_abs_mean": wide.std(axis=1) / wide.mean(axis=1).abs(),      # Ch.19: CV = SD/|mean|
        "sign_flips": wide.apply(lambda r: int(r.dropna().pipe(np.sign).nunique() > 1), axis=1),
        "min_rank": rank.min(axis=1), "max_rank": rank.max(axis=1),
    }).sort_values("times_in_top3_of_5", ascending=False)
    long.to_csv(TABLES / "lime_seed_stability_long.csv", index=False)
    summ.to_csv(TABLES / "lime_seed_stability_summary.csv")
    r2 = long.groupby("seed")["weighted_r2"].first()

    top_feats = summ.index[:8]
    ax = wide.loc[top_feats].plot(kind="barh", figsize=(9, 6))
    ax.axvline(0, color="k", lw=0.8)
    ax.set_title(f"LIME weights across 5 seeds (observation {oid})")
    ax.set_xlabel("LIME weight on P(default)  (+ raises risk, − lowers risk)"); ax.set_ylabel("Feature")
    ax.legend(title="Seed"); ax.invert_yaxis()
    plt.tight_layout(); plt.savefig(FIGURES / "lime_seed_stability.png", dpi=120); plt.close()

    distinct_top3 = len({tuple(sorted(t)) for t in tops.values()})
    return {"observation_id": oid, "seeds": STABILITY_SEEDS, "top3_by_seed": {str(k): v for k, v in tops.items()},
            "distinct_top3_sets": distinct_top3, "weighted_r2_by_seed": {str(k): float(v) for k, v in r2.items()},
            "features_always_top3": [f for f in summ.index if summ.loc[f, "times_in_top3_of_5"] == 5],
            "any_sign_flip": bool(summ["sign_flips"].sum() > 0)}


def kernel_width_check(ex: Explainers, x: pd.Series, oid: int):
    """Ch.19: zone size changes results; compare several widths (same seed)."""
    w0 = ex.config["lime"]["kernel_width"]
    rows = []
    for mult in [0.5, 1.0, 2.0]:
        r = ex.explain_lime(x, kernel_width=w0 * mult)
        rows.append({"kernel_width": round(w0 * mult, 3), "multiplier": mult, "weighted_r2": r["weighted_r2"],
                     "unweighted_r2": r["unweighted_r2"], "surrogate_pred": r["surrogate_pred"],
                     "blackbox_pred": r["blackbox_pred"], "top3": "|".join(r["table"]["feature"][:3])})
    out = pd.DataFrame(rows)
    out.to_csv(TABLES / "lime_kernel_width_sensitivity.csv", index=False)
    return out


def global_analyses(ex: Explainers, model, X_tr, X_te, y_te, threshold):
    res = {}
    # SHAP global (log-odds) on 500 test rows
    Xs = ex.prep.transform(X_te.sample(500, random_state=RANDOM_SEED))
    sv = ex.shap_logodds(Xs)
    imp = pd.Series(np.abs(sv.values).mean(axis=0), index=FEATURES).sort_values(ascending=False)
    imp.to_csv(TABLES / "shap_global_importance.csv", header=["mean_abs_shap_log_odds"])
    for kind, fn in [("bar", lambda: shap.plots.bar(sv, max_display=15, show=False)),
                     ("beeswarm", lambda: shap.plots.beeswarm(sv, max_display=15, show=False))]:
        plt.figure(); fn(); plt.title(f"SHAP {kind} (log-odds, 500 test rows)")
        plt.tight_layout(); plt.savefig(FIGURES / f"shap_{kind}.png", dpi=120, bbox_inches="tight"); plt.close("all")
    for feat in imp.index[:2]:
        shap.plots.scatter(sv[:, feat], show=False); plt.title(f"SHAP dependence: {feat}")
        plt.tight_layout(); plt.savefig(FIGURES / f"shap_dependence_{feat}.png", dpi=120, bbox_inches="tight")
        plt.close("all")
    res["shap_top10"] = imp.head(10).round(4).to_dict()

    # Permutation importance (Ch.19/20: importance != SHAP usage)
    pi = permutation_importance(model, X_te, y_te, scoring="roc_auc", n_repeats=5, random_state=RANDOM_SEED, n_jobs=-1)
    pit = pd.DataFrame({"mean_auc_drop": pi.importances_mean, "std": pi.importances_std}, index=FEATURES)
    pit.sort_values("mean_auc_drop", ascending=False).to_csv(TABLES / "permutation_importance.csv")
    res["permutation_top10"] = pit["mean_auc_drop"].sort_values(ascending=False).head(10).round(4).to_dict()

    # Global surrogate (Ch.19 sec 2.5-2.7): depth-3 tree fitted to black-box probabilities, held-out fidelity
    p_tr = model.predict_proba(X_tr)[:, 1]
    p_te = model.predict_proba(X_te)[:, 1]
    gs = DecisionTreeRegressor(max_depth=3, random_state=RANDOM_SEED).fit(clean_codes(X_tr), p_tr)
    s_tr, s_te = gs.predict(clean_codes(X_tr)), gs.predict(clean_codes(X_te))
    res["global_surrogate"] = {
        "type": "DecisionTreeRegressor(max_depth=3) trained on black-box P(default)",
        "train_r2": float(r2_score(p_tr, s_tr)), "test_r2": float(r2_score(p_te, s_te)),
        "test_agreement_at_threshold": float(np.mean((p_te >= threshold) == (s_te >= threshold))),
        "test_mean_abs_diff": float(np.mean(np.abs(p_te - s_te))), "threshold": threshold}
    res["global_surrogate"]["band"] = fidelity_band(res["global_surrogate"]["test_r2"])
    plt.figure(figsize=(18, 7)); plot_tree(gs, feature_names=FEATURES, filled=True, rounded=True, fontsize=8, precision=3)
    plt.title("Global surrogate: depth-3 tree imitating XGBoost P(default)")
    plt.savefig(FIGURES / "global_surrogate_tree.png", dpi=120, bbox_inches="tight"); plt.close()

    # Group audit by SEX (Ch.19 proxies / Ch.20 outcome audit)
    d = pd.DataFrame({"SEX": X_te["SEX"].map(CATEGORY_LABELS["SEX"]), "y": y_te.values, "p": p_te,
                      "pred": (p_te >= threshold).astype(int)})
    audit = d.groupby("SEX").apply(lambda g: pd.Series({
        "n": len(g), "actual_default_rate": g["y"].mean(), "mean_predicted_prob": g["p"].mean(),
        "predicted_positive_rate": g["pred"].mean(),
        "true_positive_rate": g.loc[g.y == 1, "pred"].mean(), "false_positive_rate": g.loc[g.y == 0, "pred"].mean()}),
        include_groups=False)
    audit.to_csv(TABLES / "group_audit_sex.csv")
    res["group_audit_sex"] = audit.round(4).to_dict(orient="index")
    return res


def plots(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    axes[0].hist(df["lime_fidelity"], bins=15, edgecolor="k")
    for t, c in [(0.5, "red"), (0.7, "orange"), (0.9, "green")]:
        axes[0].axvline(t, color=c, ls="--", lw=1)
    axes[0].set_title("LIME local weighted R² (dashed: 0.5/0.7/0.9 bands)"); axes[0].set_xlabel("R²"); axes[0].set_ylabel("Observations")
    axes[1].hist(df["shap_reconstruction_error"], bins=15, edgecolor="k")
    axes[1].set_title("SHAP reconstruction error (log-odds)"); axes[1].set_xlabel("|actual − reconstructed|"); axes[1].set_ylabel("Observations")
    vc = df["top3_agreement"].value_counts().reindex([0, 1/3, 2/3, 1.0], fill_value=0)
    axes[2].bar(["0/3", "1/3", "2/3", "3/3"], vc.values, edgecolor="k")
    axes[2].set_title("Top-3 LIME–SHAP agreement"); axes[2].set_xlabel("Shared top-3 features"); axes[2].set_ylabel("Observations")
    plt.tight_layout(); plt.savefig(FIGURES / "explanation_evaluation_distributions.png", dpi=120); plt.close()


def main(n: int):
    for p in [EVAL_DIR, FIGURES, TABLES]:
        p.mkdir(parents=True, exist_ok=True)
    model = joblib.load(ARTIFACTS / "models" / "final_model.joblib")
    meta = json.loads((ARTIFACTS / "models" / "model_metadata.json").read_text())
    X_tr, y_tr, X_va, y_va, X_te, y_te = load_splits()

    print("Building explainer artifacts ...")
    build_explainer_artifacts(X_tr, meta["final_model"])
    ex = Explainers(model)

    print(f"Evaluating explanations on {n} random test observations (seed {RANDOM_SEED}) ...")
    t0 = time.time()
    df, details = evaluate(ex, X_te, y_te, n)
    df.to_csv(EVAL_DIR / f"explanation_evaluation_{n}.csv", index=False)
    summary = summarise(df)
    summary["seconds"] = round(time.time() - t0, 1)
    plots(df)

    cases = pick_cases(df)
    case_out = {}
    for name, oid in cases.items():
        r = df[df.observation_id == oid].iloc[0].to_dict()
        case_out[name] = {"observation_id": oid, "input": describe_x(details[oid]["x"]),
                          "actual_label": int(y_te.loc[oid]), "metrics": r,
                          "lime": details[oid]["lime"][:5], "shap_top5": details[oid]["shap"][:5],
                          "agreement": details[oid]["agreement"]}
        exp = ex.explain_shap(X_te.loc[oid])["explanation"]
        plt.figure(); shap.plots.waterfall(exp, max_display=10, show=False)
        plt.title(f"{name}: SHAP waterfall (log-odds), obs {oid}")
        plt.savefig(FIGURES / f"{name}_shap_waterfall.png", dpi=120, bbox_inches="tight"); plt.close("all")
        fig = ex.explain_lime(X_te.loc[oid])["exp"].as_pyplot_figure(label=1)
        fig.suptitle(f"{name}: LIME (P(default)), obs {oid}"); fig.tight_layout()
        fig.savefig(FIGURES / f"{name}_lime.png", dpi=120, bbox_inches="tight"); plt.close(fig)

    # Seed stability on the observation with median LIME fidelity (a typical case)
    med_id = int(df.iloc[(df["lime_fidelity"] - df["lime_fidelity"].median()).abs().argsort().iloc[0]]["observation_id"])
    print(f"Seed stability on observation {med_id} ...")
    stab = seed_stability(ex, X_te.loc[med_id], med_id)
    kw = kernel_width_check(ex, X_te.loc[med_id], med_id)

    print("Global analyses (SHAP global, permutation importance, global surrogate, group audit) ...")
    glob = global_analyses(ex, model, X_tr, X_te, y_te, meta["decision_threshold"])

    out = {"summary": summary, "cases": case_out, "seed_stability": stab,
           "kernel_width_sensitivity": kw.to_dict("records"), "global": glob, "n_eval": n}
    (REPORTS / "evaluation_summary.json").write_text(json.dumps(out, indent=2, default=str))
    (EVAL_DIR / "evaluation_summary.json").write_text(json.dumps(out, indent=2, default=str))

    print("\n================ SUMMARY ================")
    print(json.dumps(summary, indent=2))
    print("\nCases:", cases)
    for name, c in case_out.items():
        m = c["metrics"]
        print(f"  {name}: id={c['observation_id']} p={m['pred_prob']:.3f} actual={c['actual_label']} "
              f"R2={m['lime_fidelity']:.3f} agree={m['top3_agreement']:.2f} dir={m['directional_agreement']} "
              f"LIME={m['lime_top3']} SHAP={m['shap_top3']}")
    print("\nSeed stability:", json.dumps(stab, indent=2))
    print("\nKernel width sensitivity:\n", kw.to_string(index=False))
    print("\nGlobal:", json.dumps(glob, indent=2, default=str))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=N_EVAL_OBSERVATIONS)
    main(ap.parse_args().n)
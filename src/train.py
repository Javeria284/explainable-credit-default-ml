import argparse
import json
import platform
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import scipy.stats as st
import sklearn
import xgboost
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.config import ARTIFACTS, FEATURES, FIGURES, RANDOM_SEED, TABLES, TARGET
from src.evaluate import best_f1_threshold, compute_metrics, report_text, save_test_plots
from src.preprocessing import build_linear_preprocessor, build_tree_preprocessor, load_splits

MODELS_DIR = ARTIFACTS / "models"
EVAL_DIR = ARTIFACTS / "evaluation"
BLACK_BOX = ["random_forest", "xgboost"]


def model_specs():
    """Pipeline + search space for each model. Hyperparameter names are prefixed with 'model__'."""
    return {
        "logistic_regression": (
            Pipeline([("prep", build_linear_preprocessor()),
                      ("model", LogisticRegression(max_iter=2000, solver="lbfgs", random_state=RANDOM_SEED))]),
            {"model__C": st.loguniform(1e-3, 1e2)},
        ),
        "random_forest": (
            Pipeline([("prep", build_tree_preprocessor()),
                      ("model", RandomForestClassifier(random_state=RANDOM_SEED, n_jobs=-1))]),
            {"model__n_estimators": st.randint(150, 401),
             "model__max_depth": [6, 8, 10, 12, 16, None],
             "model__min_samples_split": st.randint(2, 21),
             "model__min_samples_leaf": st.randint(1, 21),
             "model__max_features": ["sqrt", "log2", 0.3, 0.5]},
        ),
        "xgboost": (
            Pipeline([("prep", build_tree_preprocessor()),
                      ("model", XGBClassifier(objective="binary:logistic", eval_metric="logloss",
                                              tree_method="hist", random_state=RANDOM_SEED, n_jobs=-1))]),
            {"model__n_estimators": st.randint(100, 601),
             "model__max_depth": st.randint(2, 7),
             "model__learning_rate": st.loguniform(0.01, 0.2),
             "model__subsample": st.uniform(0.6, 0.4),
             "model__colsample_bytree": st.uniform(0.5, 0.5),
             "model__min_child_weight": st.randint(1, 11),
             "model__reg_lambda": st.loguniform(0.1, 20)},
        ),
    }


def to_jsonable(d):
    return {k: (v.item() if hasattr(v, "item") else v) for k, v in d.items()}


def main(quick: bool = False):
    for p in [MODELS_DIR, EVAL_DIR, FIGURES, TABLES]:
        p.mkdir(parents=True, exist_ok=True)
    X_tr, y_tr, X_va, y_va, X_te, y_te = load_splits()
    print(f"train={X_tr.shape} val={X_va.shape} test={X_te.shape}")

    cv = StratifiedKFold(n_splits=3 if quick else 5, shuffle=True, random_state=RANDOM_SEED)
    n_iter = {"logistic_regression": 4 if quick else 15, "random_forest": 3 if quick else 20,
              "xgboost": 4 if quick else 30}

    records, fitted, cv_tables = [], {}, []
    for name, (pipe, space) in model_specs().items():
        # 1) Untuned default model, fitted on train, scored on validation (baseline record)
        t0 = time.time()
        default = sklearn.base.clone(pipe).fit(X_tr, y_tr)
        default_time = time.time() - t0
        default_val = compute_metrics(y_va, default.predict_proba(X_va)[:, 1])

        # 2) Randomized search with stratified CV on TRAIN only (test set untouched)
        print(f"\n[{name}] RandomizedSearchCV n_iter={n_iter[name]} folds={cv.n_splits} ...")
        search = RandomizedSearchCV(pipe, space, n_iter=n_iter[name], scoring="roc_auc", cv=cv,
                                    random_state=RANDOM_SEED, n_jobs=-1, refit=True, return_train_score=True)
        t0 = time.time()
        search.fit(X_tr, y_tr)
        search_time = time.time() - t0
        best = search.best_estimator_
        fitted[name] = best

        proba_va = best.predict_proba(X_va)[:, 1]
        thr = best_f1_threshold(y_va, proba_va)
        val_05 = compute_metrics(y_va, proba_va, 0.5)
        val_thr = compute_metrics(y_va, proba_va, thr)

        cvt = pd.DataFrame(search.cv_results_)[["params", "mean_test_score", "std_test_score",
                                                 "mean_train_score", "mean_fit_time", "rank_test_score"]]
        cvt.insert(0, "model", name)
        cv_tables.append(cvt)

        rec = {
            "model": name,
            "default_val_roc_auc": default_val["roc_auc"], "default_fit_seconds": round(default_time, 2),
            "best_cv_roc_auc": float(search.best_score_),
            "val_roc_auc": val_05["roc_auc"], "val_pr_auc": val_05["pr_auc"],
            "val_f1_at_0.5": val_05["f1"], "val_best_threshold": thr, "val_f1_at_best_threshold": val_thr["f1"],
            "search_seconds": round(search_time, 1), "n_iter": n_iter[name], "cv_folds": cv.n_splits,
            "best_params": json.dumps(to_jsonable(search.best_params_)),
        }
        records.append(rec)
        print(f"[{name}] default val AUC={default_val['roc_auc']:.4f} | best CV AUC={search.best_score_:.4f} "
              f"| tuned val AUC={val_05['roc_auc']:.4f} | best thr={thr} | {search_time:.0f}s")

    comp = pd.DataFrame(records)
    comp.to_csv(TABLES / "model_comparison_validation.csv", index=False)
    pd.concat(cv_tables).to_csv(TABLES / "hyperparameter_search_results.csv", index=False)

    # 3) Final model = best black-box model by VALIDATION ROC-AUC (the brief requires deploying a black-box model)
    bb = comp[comp["model"].isin(BLACK_BOX)].sort_values("val_roc_auc", ascending=False)
    final_name = bb.iloc[0]["model"]
    final_thr = float(bb.iloc[0]["val_best_threshold"])
    print(f"\nFinal model (best black-box on validation ROC-AUC): {final_name}, threshold={final_thr}")

    # 4) Test set: used ONCE, after all choices are fixed
    test_rows, probas = [], {}
    for name, model in fitted.items():
        p = model.predict_proba(X_te)[:, 1]
        probas[name] = p
        thr = float(comp.loc[comp["model"] == name, "val_best_threshold"].iloc[0])
        m05, mthr = compute_metrics(y_te, p, 0.5), compute_metrics(y_te, p, thr)
        test_rows.append({"model": name, **{f"{k}@0.5": v for k, v in m05.items() if k != "threshold"},
                          "tuned_threshold": thr, **{f"{k}@tuned": v for k, v in mthr.items()
                                                     if k not in ("threshold", "roc_auc", "pr_auc")}})
    test_df = pd.DataFrame(test_rows)
    test_df.to_csv(TABLES / "model_comparison_test.csv", index=False)
    print("\nTest-set comparison:\n", test_df.round(4).to_string(index=False))

    final = fitted[final_name]
    final_metrics = {"at_0.5": compute_metrics(y_te, probas[final_name], 0.5),
                     "at_tuned_threshold": compute_metrics(y_te, probas[final_name], final_thr)}
    report = report_text(y_te, probas[final_name], final_thr)
    print(f"\nClassification report ({final_name}, threshold {final_thr}):\n{report}")
    (EVAL_DIR / "classification_report.txt").write_text(report)
    save_test_plots(y_te, {"Logistic Regression": probas["logistic_regression"],
                           "Random Forest": probas["random_forest"], "XGBoost": probas["xgboost"]},
                    {"logistic_regression": "Logistic Regression", "random_forest": "Random Forest",
                     "xgboost": "XGBoost"}[final_name], final_thr, FIGURES)

    # 5) Save artifacts (inference only needs these files)
    for name, model in fitted.items():
        joblib.dump(model, MODELS_DIR / f"{name}.joblib")
    joblib.dump(final, MODELS_DIR / "final_model.joblib")
    joblib.dump(final.named_steps["prep"], ARTIFACTS / "preprocessing" / "tree_preprocessor.joblib")

    lr = fitted["logistic_regression"]
    coefs = pd.Series(lr.named_steps["model"].coef_[0], index=lr.named_steps["prep"].get_feature_names_out())
    coefs.sort_values(key=abs, ascending=False).to_csv(TABLES / "logistic_regression_coefficients.csv",
                                                      header=["coefficient"])

    metadata = {
        "final_model": final_name,
        "decision_threshold": final_thr,
        "threshold_rule": "maximises F1 on the validation set",
        "selection_rule": "highest validation ROC-AUC among black-box models",
        "features": FEATURES, "target": TARGET, "positive_class": 1,
        "test_metrics": final_metrics,
        "best_params": json.loads(bb.iloc[0]["best_params"]),
        "random_seed": RANDOM_SEED,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                     "xgboost": xgboost.__version__, "pandas": pd.__version__, "numpy": np.__version__},
        "quick_run": quick,
    }
    (MODELS_DIR / "model_metadata.json").write_text(json.dumps(metadata, indent=2))
    (EVAL_DIR / "test_metrics.json").write_text(json.dumps(final_metrics, indent=2))
    print(f"\nSaved artifacts to {ARTIFACTS}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    main(ap.parse_args().quick)
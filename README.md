# Explainable Credit Card Default Prediction 
#.
An end-to-end machine learning application that predicts whether a credit card client will default on next month's payment and explains every prediction with **LIME** and **SHAP**, including fidelity, reconstruction and agreement diagnostics. Built for *Introduction to Machine Learning, Project 2* (IBA, Fall 2026).

- **Live app:** https://credit-default-xai-iba.streamlit.app
- **Repository:** https://github.com/Javeria284/explainable-credit-default-ml

## Problem statement
Banks need to identify clients likely to default, but a risk score alone is not enough: credit decisions must be explainable to clients, auditors and regulators. We train an accurate black-box model and then explain, and check the trustworthiness of, each individual prediction.

## Dataset
- **Source:** UCI Machine Learning Repository, [*Default of Credit Card Clients*](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) (id 350), CC BY 4.0
- **Size:** 30,000 clients (Taiwan, April–September 2005), 23 input features, binary target
- **Target:** `default` (default payment next month: 1 = yes, 22.12%; 0 = no)
- **Features:** credit limit (LIMIT_BAL); SEX, EDUCATION, MARRIAGE, AGE; repayment status PAY_1–PAY_6; bill amounts BILL_AMT1–6; payment amounts PAY_AMT1–6

## Method
1. **EDA** (`notebooks/01_eda_and_preprocessing.ipynb`): no missing values; 35 duplicates; undocumented EDUCATION (0/5/6) and MARRIAGE (0) codes; heavy skew in amounts; BILL_AMT1–6 highly correlated; PAY_1 is the strongest predictor (r = 0.325).
2. **Preprocessing** (`src/preprocessing.py`): duplicates removed before splitting; undocumented codes merged into "Other"; stratified 70/15/15 split (seed 42); all transformations fitted on training data only. Logistic Regression uses one-hot encoding + signed log + scaling; tree models use the 23 original features so explanations map 1:1 to inputs.
3. **Models** (`src/train.py`): Logistic Regression (interpretable baseline), Random Forest and XGBoost, tuned with RandomizedSearchCV and 5-fold stratified CV (ROC-AUC). The final model is the black-box model with the best validation ROC-AUC; the decision threshold maximises validation F1. The test set was not used for tuning or model selection.

| Model | Validation ROC-AUC | Test ROC-AUC | Test PR-AUC | Test F1 (tuned threshold) |
|---|---|---|---|---|
| Logistic Regression | 0.7431 | 0.7362 | 0.5039 | 0.5095 |
| Random Forest | 0.7784 | 0.7716 | 0.5463 | 0.5306 |
| **XGBoost (final, threshold 0.28)** | **0.7801** | **0.7751** | **0.5532** | **0.5393** |

## Explainability (`src/explainability.py`)
- **LIME** (`LimeTabularExplainer`, 5,000 samples, kernel width 0.75·√23, 10 features, seed 42) explains P(default). Reported: local weighted R² (`exp.score`), unweighted R² (1 − SSE/SST), the black-box prediction and the surrogate prediction, with course fidelity bands.
- **SHAP** (`TreeExplainer`, interventional, 100 training rows as background) on the **log-odds** scale, with check: baseline + ΣSHAP = model output, plus absolute error. Also computed on the probability scale.
- **Agreement:** top-3 agreement = shared top-3 features / 3 (absolute importance; both methods explain the same client, model and P(default)), plus directional agreement on shared features.

## Explanation evaluation (`src/explanation_evaluation.py`, 30 random test clients)
| Metric | Mean | Median |
|---|---|---|
| LIME local weighted R² | 0.146 | 0.133 |
| SHAP reconstruction error (log-odds) | 8.3×10⁻⁷ | 7.8×10⁻⁷ |
| Top-3 agreement | 0.667 | 0.667 |
| Directional agreement (27 clients with shared features) | 0.957 | 1.000 |

SHAP reconstructs every prediction to floating-point precision. LIME's local fidelity is poor for all 30 clients, so LIME weights are treated as rough indications and SHAP is the primary explanation. Also included: three case studies, a 5-seed LIME stability check, a kernel-width sensitivity check, global SHAP plots, permutation importance, a depth-3 global surrogate (test fidelity R² = 0.855) and an audit by sex. Results: `reports/evaluation_summary.json`, `reports/figures/`, `reports/tables/`.

## Application
Streamlit app with 7 pages: Home, Make a Prediction (validated input form, class probabilities, plain-language explanation), LIME Explanation, SHAP Explanation, Explanation Agreement, Model Information, Evaluation Results.

| Prediction form | LIME explanation |
|---|---|
| ![Prediction form](reports/screenshots/1796758050871_image.png) | ![LIME explanation](reports/screenshots/1796757926411_image.png) |
| **SHAP reconstruction check** | **SHAP waterfall** |
| ![SHAP reconstruction check](reports/screenshots/1796757983426_image.png) | ![SHAP waterfall](reports/screenshots/1796757991871_image.png) |

## MLOps practices implemented
- Training and inference are separate: `src/train.py` and `src/explanation_evaluation.py` create artifacts; `app/app.py` only loads them and **never retrains**.
- Saved artifacts: final model pipeline (`artifacts/models/final_model.joblib`), preprocessing pipeline, feature metadata, model metadata (versions, threshold, parameters, training time), explainer inputs (LIME training data, SHAP background, `explainer_config.json`). Explainers are rebuilt from these at start-up instead of being pickled.
- Fixed random seeds; pinned dependency versions (`requirements.txt`); experiment records in `reports/tables/` (hyperparameter search results, model comparison).
- Input validation, error handling, application logging and artifact version information in the app.
- 12 automated tests (`pytest`): preprocessing, prediction and artifact loading, SHAP reconstruction, LIME diagnostics, agreement formula.
- Not implemented: CI/CD, automated monitoring, model registry.

## Run locally
Use Python 3.12 or newer.

```bash
git clone https://github.com/Javeria284/explainable-credit-default-ml.git
cd explainable-credit-default-ml
python -m venv .venv
.venv\Scripts\Activate.ps1          # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app/app.py
```

The saved artifacts are included in the repository, so no training is needed to run the app.

## Reproduce from scratch
```bash
python -m src.data_loader              # downloads the UCI data to data/raw/
python -m src.preprocessing            # splits + feature metadata
python -m src.train                    # tuning, evaluation, model artifacts (~10 min)
python -m src.explanation_evaluation   # explainer artifacts + explanation evaluation (--n 50 for 50 clients)
python -m pytest -v
```

## Deployment
Deployed on Streamlit Community Cloud from this repository (branch `main`, entry point `app/app.py`, Python 3.12).

## Repository structure
```
src/        data loading, preprocessing, training, evaluation, explainability
app/        Streamlit application (app.py, components.py, utils.py)
notebooks/  EDA and preprocessing notebook
artifacts/  saved model, preprocessing, explainer inputs, evaluation outputs
data/       raw CSV copy and processed train/val/test splits
reports/    figures, tables, screenshots, evaluation_summary.json
tests/      pytest tests
```

## Limitations
Moderate discrimination (ROC-AUC 0.78); data from 2005 and one bank; uses sex, age and marital status (higher false-positive rate for men in our audit); LIME has low local fidelity on this model; explanations describe model behaviour, not causes. Not for real credit decisions.

## Team
| Member | ID | Contribution |
|---|---|---|
| Javeria Khan | 31662 | Streamlit application and input validation, automated tests, GitHub repository, README and deployment |
| Qurat ul Ain Siddique | 30565 | Data loading, exploratory analysis, preprocessing and leakage-free splits, model training and hyperparameter tuning |
| Maneeha Noor Raffat | 30505 | LIME and SHAP implementation, explanation evaluation on 30 test clients, case analysis, seed stability check, report |

## AI tools declaration
See [AI.md](AI.md).

## Licence
Code: [MIT](LICENSE). The dataset keeps its own CC BY 4.0 licence (Yeh & Lien, UCI).

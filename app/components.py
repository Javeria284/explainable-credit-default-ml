"""Plot helpers for the Streamlit app."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
from matplotlib.patches import Patch

RISK_UP, RISK_DOWN = "#d62728", "#1f77b4"


def lime_bar(table, title="LIME local explanation for P(default)"):
    t = table.iloc[::-1]
    colors = [RISK_UP if w > 0 else RISK_DOWN for w in t["weight"]]
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(t) + 1.5))
    ax.barh(t["condition"], t["weight"], color=colors)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("LIME weight (change in predicted probability of default)")
    ax.set_title(title)
    ax.legend(handles=[Patch(color=RISK_UP, label="Raises default risk"),
                       Patch(color=RISK_DOWN, label="Lowers default risk")], loc="lower right")
    fig.tight_layout()
    return fig


def shap_waterfall(explanation, title="SHAP waterfall (log-odds of default)"):
    plt.figure()
    shap.plots.waterfall(explanation, max_display=12, show=False)
    fig = plt.gcf()
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def shap_bar(table, column="shap_probability", k=10, title="SHAP contributions (probability scale)"):
    t = table.reindex(table[column].abs().sort_values(ascending=False).index).head(k).iloc[::-1]
    colors = [RISK_UP if v > 0 else RISK_DOWN for v in t[column]]
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(t) + 1.5))
    ax.barh(t["feature"], t[column], color=colors)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("SHAP value (change in predicted probability of default vs baseline)")
    ax.set_title(title)
    ax.legend(handles=[Patch(color=RISK_UP, label="Raises default risk"),
                       Patch(color=RISK_DOWN, label="Lowers default risk")], loc="lower right")
    fig.tight_layout()
    return fig
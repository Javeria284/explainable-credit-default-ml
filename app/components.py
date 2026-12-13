"""HTML building blocks for the Streamlit app. They only draw values that are passed in."""
from html import escape

import numpy as np

RISK_UP, RISK_DOWN = "#E5566B", "#2B95D6"      # checked for contrast and colour-blind separation on the dark surface
LEGEND = (f'<div class="key"><span style="--c:{RISK_UP}">Raises default risk</span>'
          f'<span style="--c:{RISK_DOWN}">Lowers default risk</span></div>')


def _chart(title: str, rows: list, zero: float, foot: str) -> str:
    """rows = (label_html, left %, width %, value); zero = position of the reference line in %."""
    body = "".join(
        f'<div class="row"><div class="lab">{lab}</div><div class="plot">'
        f'<div class="bar" style="left:{left:.2f}%;width:{width:.2f}%;background:{RISK_UP if v > 0 else RISK_DOWN}"></div>'
        f'</div><div class="val">{text}</div></div>' for lab, left, width, v, text in rows)
    return (f'<div class="x-chart" style="--z:{zero:.2f}%"><div class="head"><b>{escape(title)}</b>{LEGEND}</div>'
            f'{body}<div class="foot">{foot}</div></div>')


def _diverging(labels, values, title, foot) -> str:
    values = [float(v) for v in values]
    lo, hi = min(0.0, *values), max(0.0, *values)
    span = (hi - lo) or 1.0
    rows = [(escape(str(l)), (min(v, 0) - lo) / span * 100, abs(v) / span * 100, v, f"{v:+.4f}")
            for l, v in zip(labels, values)]
    return _chart(title, rows, -lo / span * 100, foot)


def lime_bar(table, title="LIME local explanation for P(default)") -> str:
    return _diverging(table["condition"], table["weight"], title,
                      "LIME weight (change in predicted probability of default)")


def shap_bar(table, column="shap_probability", k=10, title="SHAP contributions (probability scale)") -> str:
    t = table.reindex(table[column].abs().sort_values(ascending=False).index).head(k)
    return _diverging(t["feature"], t[column], title,
                      "SHAP value (change in predicted probability of default vs baseline)")


def shap_waterfall(explanation, title="SHAP waterfall (log-odds of default)", max_display=12) -> str:
    """Same reading as shap.plots.waterfall: start at the baseline (bottom) and add features up to f(x) (top)."""
    vals = np.asarray(explanation.values, dtype=float)
    data, names = np.asarray(explanation.data, dtype=float), list(explanation.feature_names)
    base = float(np.ravel(explanation.base_values)[0])
    order = np.argsort(-np.abs(vals))
    shown = order if len(order) <= max_display else order[:max_display - 1]
    rest = order[len(shown):]
    steps = [(f'{escape(names[i])} <small>= {data[i]:,.0f}</small>', vals[i]) for i in shown]
    if len(rest):
        steps.append((f"{len(rest)} other features", float(vals[rest].sum())))
    pos, placed = base, []
    for lab, v in reversed(steps):
        placed.append((lab, pos, pos + v, v))
        pos += v
    ends = [p for _, a, b, _ in placed for p in (a, b)]
    lo, hi = min(ends), max(ends)
    span = (hi - lo) or 1.0
    rows = [(lab, (min(a, b) - lo) / span * 100, abs(v) / span * 100, v, f"{v:+.3f}")
            for lab, a, b, v in reversed(placed)]
    foot = (f"Read from bottom to top: the bars start at the baseline E[f(X)] = {base:.3f} (vertical line) and end at "
            f"this client's output f(x) = {pos:.3f}, in log-odds.")
    return _chart(title, rows, (base - lo) / span * 100, foot)


def risk_meter(prob: float, threshold: float) -> str:
    p = min(max(prob, 0.0), 1.0) * 100
    color = RISK_UP if prob >= threshold else RISK_DOWN
    return (f'<div class="x-risk" role="img" aria-label="Default probability {prob:.1%}, threshold {threshold:.0%}">'
            f'<div class="top"><span>Default probability <b>{prob:.1%}</b></span>'
            f'<span>{"At or above" if prob >= threshold else "Below"} the {threshold:.0%} threshold</span></div>'
            f'<div class="track"><div class="fill" style="width:{p:.2f}%;background:{color}"></div>'
            f'<div class="mark" style="left:{threshold * 100:.2f}%"><span>threshold {threshold:.0%}</span></div></div>'
            '<div class="ends"><span>0%</span><span>100%</span></div></div>')


def top3_cards(lime_top, shap_top, shared) -> str:
    def ranked(items):
        return "<ol>" + "".join(f'<li{" class=shared" if f in shared else ""}>{i}. {escape(f)}</li>'
                                for i, f in enumerate(items, 1)) + "</ol>"
    both = "".join(f"<li class=shared>{escape(f)}</li>" for f in shared) or "<li class=none>None</li>"
    return (f'<div class="x-top3"><div><b>LIME top 3</b>{ranked(lime_top)}</div>'
            f'<div><b>SHAP top 3</b>{ranked(shap_top)}</div><div><b>Shared</b><ul>{both}</ul></div></div>')


def hero(title: str, text_html: str) -> str:
    return f'<div class="x-hero"><h1>{escape(title)}</h1><p>{text_html}</p></div>'


def facts(rows) -> str:
    return '<dl class="x-facts">' + "".join(f"<div><dt>{k}</dt><dd>{v}</dd></div>" for k, v in rows) + "</dl>"


BRAND = '<div class="x-brand"><i></i><b>Credit Default XAI</b></div>'

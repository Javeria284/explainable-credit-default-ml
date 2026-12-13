"""Dark indigo look of the app: one stylesheet, applied once per page run. Presentation only."""
import streamlit as st

CSS = """
<style>
:root {
  --bg: #0B0D17; --surface: #131625; --raised: #1B1F33; --line: #2A2F4A;
  --ink: #E8EAF6; --muted: #A3A9C6;
  --indigo: #4F46E5; --indigo-mid: #6366F1; --indigo-soft: #A5B4FC;
  --up: #E5566B; --down: #2B95D6;
  --ease: 180ms cubic-bezier(.2, .7, .3, 1);
}

/* ---------- page ---------- */
[data-testid="stMainBlockContainer"] { max-width: 1180px; padding: 5rem 2rem 4rem; }
[data-testid="stHeader"] { background: rgba(11, 13, 23, .82); backdrop-filter: blur(10px); }
[data-testid="stMain"] h1 { font-size: clamp(1.75rem, 1.2rem + 2vw, 2.5rem); letter-spacing: -.02em; line-height: 1.15; }
[data-testid="stMain"] h2, [data-testid="stMain"] h3 { letter-spacing: -.01em; margin-top: .75rem; }
[data-testid="stMain"] p, [data-testid="stMain"] li { line-height: 1.65; }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p { color: var(--muted) !important; opacity: 1; }

/* ---------- sidebar navigation ---------- */
[data-testid="stSidebar"] [role="radiogroup"] { gap: .25rem; width: 100%; }
[data-testid="stSidebar"] [data-testid="stRadio"], [data-testid="stSidebar"] [data-testid="stElementContainer"] { width: 100%; }
[data-testid="stSidebar"] [role="radiogroup"] > div { width: 100%; }
[data-testid="stSidebar"] [data-testid="stRadioOption"] > div > div:first-child:not([data-testid]) { display: none; }
[data-testid="stSidebar"] [role="radiogroup"] label {
  width: 100%; margin: 0; padding: .6rem .85rem; border-radius: .75rem; cursor: pointer;
  border: 1px solid transparent; transition: background var(--ease), border-color var(--ease);
}
[data-testid="stSidebar"] [role="radiogroup"] label:hover { background: var(--raised); }
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
  background: rgba(99, 102, 241, .18); border-color: rgba(129, 140, 248, .5);
}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p { color: #fff; font-weight: 600; }
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:focus-visible) { outline: 2px solid var(--indigo-soft); outline-offset: 2px; }

/* ---------- metrics ---------- */
[data-testid="stMetric"] {
  background: var(--surface); border: 1px solid var(--line); border-radius: 1rem; padding: 1rem 1.15rem; height: 100%;
  transition: border-color var(--ease), transform var(--ease);
}
[data-testid="stMetric"]:hover { border-color: var(--indigo-mid); transform: translateY(-2px); }
[data-testid="stMetricLabel"] { color: var(--muted); }
[data-testid="stColumn"]:has([data-testid="stMetric"]) > [data-testid="stVerticalBlock"],
[data-testid="stColumn"] [data-testid="stElementContainer"]:only-child:has(> [data-testid="stMetric"]) { height: 100%; }
[data-testid="stMetricLabel"] * { white-space: normal !important; overflow: visible !important; }
[data-testid="stMetricValue"] * { overflow: visible !important; }
[data-testid="stMetricValue"] { font-size: clamp(1.25rem, .9rem + .8vw, 1.6rem); font-weight: 600; font-variant-numeric: tabular-nums; }

/* ---------- buttons ---------- */
[data-testid="stMain"] .stButton button, [data-testid="stFormSubmitButton"] button {
  min-height: 2.9rem; font-weight: 600; transition: background var(--ease), border-color var(--ease), transform var(--ease), box-shadow var(--ease);
}
[data-testid="stMain"] .stButton button:hover { border-color: var(--indigo-mid); color: #fff; background: rgba(99, 102, 241, .16); }
button[data-testid="stBaseButton-primary"], button[data-testid="stBaseButton-primaryFormSubmit"] {
  background: var(--indigo) !important; border-color: var(--indigo) !important; color: #fff !important;
}
button[data-testid="stBaseButton-primary"]:hover, button[data-testid="stBaseButton-primaryFormSubmit"]:hover {
  background: #5B53EE !important; box-shadow: 0 8px 24px -8px rgba(99, 102, 241, .7); transform: translateY(-1px);
}
[data-testid="stMain"] button:active { transform: translateY(0) scale(.99); }
[data-testid="stMain"] button:focus-visible { outline: 2px solid var(--indigo-soft); outline-offset: 2px; }

/* ---------- form ---------- */
[data-testid="stForm"] { background: var(--surface); border: 1px solid var(--line); border-radius: 1.25rem; padding: 1.5rem; }
[data-testid="stForm"] h5 { margin-top: .5rem; color: var(--indigo-soft); }
[data-testid="stForm"] [data-testid="stHorizontalBlock"] { flex-wrap: wrap; align-items: flex-end; }
[data-testid="stForm"] [data-testid="stColumn"] { min-width: 145px; flex: 1 1 145px; }
[data-testid="stForm"] [data-testid="stHorizontalBlock"]:has(> :nth-child(6)) > [data-testid="stColumn"] { flex: 1 1 30%; }
[data-testid="stForm"] [data-baseweb="select"] > div, [data-testid="stNumberInputContainer"] { transition: border-color var(--ease), box-shadow var(--ease); }
[data-testid="stNumberInputContainer"]:focus-within, [data-testid="stForm"] [data-baseweb="select"]:focus-within > div {
  box-shadow: 0 0 0 3px rgba(99, 102, 241, .28);
}

/* ---------- containers ---------- */
[data-testid="stExpander"] details { background: var(--surface); border: 1px solid var(--line); border-radius: 1rem; transition: border-color var(--ease); }
[data-testid="stExpander"] details:hover { border-color: rgba(129, 140, 248, .6); }
[data-testid="stMain"] [data-testid="stImage"] img { background: #fff; border-radius: 1rem; padding: .75rem; }

/* ---------- own components ---------- */
.x-brand { display: flex; align-items: center; gap: .7rem; padding: .25rem 0 .5rem; }
.x-brand i { width: 2.25rem; height: 2.25rem; border-radius: .7rem; background: var(--indigo); display: grid; place-items: center; }
.x-brand i::before { content: ""; width: 1.1rem; height: .78rem; border: 2px solid #fff; border-radius: .2rem; border-top-width: 5px; box-sizing: border-box; }
.x-brand b { font: 600 1.1rem 'Space Grotesk', sans-serif; color: var(--ink); line-height: 1.2; }
.x-hero { background: radial-gradient(90% 140% at 100% 0%, rgba(99, 102, 241, .38), transparent 60%), var(--surface);
  border: 1px solid var(--line); border-radius: 1.5rem; padding: clamp(1.4rem, 1rem + 2.4vw, 2.75rem); }
.x-hero h1 { font-family: 'Space Grotesk', sans-serif !important; margin: 0 0 .75rem; padding: 0; max-width: 18ch; color: #fff; }
.x-hero p { margin: 0; max-width: 62ch; color: #C9CEE6; }
.x-facts { margin: 0 !important; padding: 0 !important; display: grid; border: 1px solid var(--line); border-radius: 1.25rem; background: var(--surface); overflow: hidden; }
.x-facts > div { display: grid; grid-template-columns: 11rem 1fr; gap: 1rem; padding: .95rem 1.25rem; line-height: 1.55; transition: background var(--ease); }
.x-facts > div + div { border-top: 1px solid var(--line); }
.x-facts > div:hover { background: var(--raised); }
.x-facts dt, .x-facts dd { padding: 0 !important; margin: 0 !important; } .x-facts dt { color: var(--muted); font-weight: 500; } .x-facts dd { margin: 0; color: var(--ink); }

.x-risk { background: var(--surface); border: 1px solid var(--line); border-radius: 1.25rem; padding: 1.25rem 1.4rem 1.1rem; }
.x-risk .top { display: flex; flex-wrap: wrap; justify-content: space-between; gap: .25rem 1rem; margin-bottom: 1.9rem; color: var(--muted); }
.x-risk .top b { color: var(--ink); font-weight: 600; }
.x-risk .track { position: relative; height: .75rem; border-radius: 1rem; background: #262B45; }
.x-risk .fill { height: 100%; border-radius: 1rem; min-width: .75rem; animation: x-grow .7s cubic-bezier(.2, .7, .3, 1); transform-origin: left; }
.x-risk .mark { position: absolute; top: -.4rem; bottom: -.4rem; width: 2px; background: #fff; }
.x-risk .mark span { position: absolute; bottom: 100%; left: 50%; transform: translateX(-50%); white-space: nowrap; font-size: .78rem; color: var(--ink); padding-bottom: .15rem; }
.x-risk .ends { display: flex; justify-content: space-between; font-size: .78rem; color: var(--muted); margin-top: .6rem; }

.x-chart { background: var(--surface); border: 1px solid var(--line); border-radius: 1.25rem; padding: 1.25rem 1.4rem; }
.x-chart .head { display: flex; flex-wrap: wrap; justify-content: space-between; gap: .4rem 1.5rem; margin-bottom: .9rem; }
.x-chart .head b { font: 600 1.05rem 'Space Grotesk', sans-serif; color: var(--ink); }
.x-chart .key { display: flex; flex-wrap: wrap; gap: .2rem 1rem; font-size: .82rem; color: var(--muted); }
.x-chart .key span::before { content: ""; display: inline-block; width: .65rem; height: .65rem; border-radius: .2rem; margin-right: .4rem; background: var(--c); }
.x-chart .row { display: grid; grid-template-columns: minmax(9rem, 17rem) 1fr 4.5rem; gap: .9rem; align-items: center; padding: .34rem .5rem; margin: 0 -.5rem; border-radius: .5rem; transition: background var(--ease); }
.x-chart .row:hover { background: var(--raised); }
.x-chart .lab { color: var(--ink); font-size: .88rem; line-height: 1.3; overflow-wrap: anywhere; } .x-chart .lab small { color: var(--muted); font-size: .8rem; }
.x-chart .val { text-align: right; font-size: .88rem; color: var(--ink); font-variant-numeric: tabular-nums; }
.x-chart .plot { position: relative; height: 1.15rem; }
.x-chart .plot::before { content: ""; position: absolute; left: var(--z); top: -.34rem; bottom: -.34rem; width: 1px; background: #565D82; }
.x-chart .bar { position: absolute; top: 0; bottom: 0; min-width: 2px; border-radius: .25rem; animation: x-fade .45s ease-out; }
.x-chart .foot { margin-top: .8rem; font-size: .82rem; color: var(--muted); line-height: 1.5; }

.x-top3 { display: grid; grid-template-columns: repeat(3, 1fr); gap: 1rem; }
.x-top3 > div { background: var(--surface); border: 1px solid var(--line); border-radius: 1.25rem; padding: 1.15rem 1.25rem; }
.x-top3 b { display: block; font: 600 1.05rem 'Space Grotesk', sans-serif; margin-bottom: .6rem; color: var(--ink); }
.x-top3 ol, .x-top3 ul { list-style: none; margin: 0; padding: 0; display: grid; gap: .45rem; }
.x-top3 li { margin: 0; padding: .5rem .8rem; border-radius: .6rem; background: var(--raised); border: 1px solid transparent; color: var(--ink); font-size: .92rem; }
.x-top3 li.shared { background: rgba(99, 102, 241, .2); border-color: rgba(129, 140, 248, .55); }
.x-top3 li.none { color: var(--muted); }

@keyframes x-grow { from { transform: scaleX(0); } }
@keyframes x-fade { from { opacity: 0; } }

/* ---------- small screens ---------- */
@media (max-width: 640px) {
  [data-testid="stMainBlockContainer"] { padding: 4.5rem 1rem 3rem; }
  [data-testid="stForm"] { padding: 1rem; }
  [data-testid="stForm"] [data-testid="stColumn"] { min-width: 100%; }
  [data-testid="stMetric"] { padding: .8rem 1rem; }
  .x-facts > div { grid-template-columns: 1fr; gap: .15rem; }
  .x-top3 { grid-template-columns: 1fr; }
  .x-chart { padding: 1rem; }
  .x-chart .row { grid-template-columns: 1fr auto; gap: .3rem .75rem; padding: .5rem; }
  .x-chart .plot { grid-column: 1 / -1; grid-row: 2; }
}
@media (prefers-reduced-motion: reduce) { *, *::before, *::after { animation: none !important; transition: none !important; } }
</style>
"""


def apply_theme() -> None:
    st.html(CSS)

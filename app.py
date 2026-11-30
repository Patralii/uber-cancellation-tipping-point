"""The Cancellation Tipping Point - Bengaluru ride-cancellation Command Center (ONE Streamlit app).

    streamlit run app.py

Data: SYNTHETIC. By default the app reads data/rides.csv; if the environment variable DATABASE_URL points to
the PostgreSQL database created by sql/schema.sql + sql/load.sql, it reads the `rides` table from there instead.

Look and feel: a dark dashboard (deep navy page, slate cards, steel-blue / orange / yellow accents). All colours and
CSS live in this file (class `T` below), so no other file needs to change.
"""
from __future__ import annotations

import html
import json
import math
import os
import re

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from dashboard import analytics as A
from dashboard import cards  # only its number formatters and the delta chip are reused
from ml import config as C
from ml import economics
from ml.features import build_inference_row
from ml.model_utils import group_contributions


# ============================================================ look and feel
class T:
    """Colour palette + CSS + Plotly styling (dark navy dashboard)."""
    BG, CARD, SURFACE2, BORDER = "#141A2D", "#252C40", "#2F384F", "#323D55"
    TEXT, MUTED = "#F4F6FA", "#A3ACBF"
    BLUE, SKY, YELLOW, ORANGE, RED = "#219EBC", "#8ECAE6", "#FFB703", "#FB8500", "#FF5C5C"
    LILAC = "#CAD0D2"
    LIME, GREEN, AZURE = "#B5D334", "#2EC27E", "#3A86FF"   # extra chart colours: lime-yellow, green, bright blue
    GRID = "#2B334A"

    CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@500;600;700&family=DM+Sans:wght@400;500;700&display=swap');
:root {{ --bg:{BG}; --card:{CARD}; --soft:{SURFACE2}; --border:{BORDER}; --text:{TEXT}; --muted:{MUTED};
        --blue:{BLUE}; --sky:{SKY}; --yellow:{YELLOW}; --orange:{ORANGE}; --red:{RED}; }}
html, body, .stApp {{ font-family:'DM Sans', system-ui, -apple-system, 'Segoe UI', sans-serif; }}
.stApp {{ background:var(--bg); color:var(--text); }}
[data-testid="stHeader"] {{ background:transparent; }}
#MainMenu, footer {{ visibility:hidden; }}
[data-testid="stToolbar"], .stDeployButton, [data-testid="stAppDeployButton"] {{ display:none !important; }}
.block-container {{ padding-top:1.6rem; max-width:1320px; }}

/* Text colours: forced, so the app stays readable whichever base theme .streamlit/config.toml sets */
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp p, .stApp li, .stApp label,
.stApp [data-testid="stWidgetLabel"] p, .stApp [data-testid="stMarkdownContainer"] p {{ color:var(--text); }}
.stApp h1, .stApp h2, .stApp h3, .stApp h4 {{ font-family:'Poppins','DM Sans',sans-serif; letter-spacing:-.01em; }}
.stApp [data-testid="stCaptionContainer"], .stApp [data-testid="stCaptionContainer"] p {{ color:var(--muted); }}

/* sidebar */
section[data-testid="stSidebar"] {{ background:var(--card); border-right:0; }}

/* inputs */
.stApp [data-baseweb="select"] > div, .stApp [data-baseweb="input"] > div, .stApp [data-baseweb="base-input"] {{
    background:var(--soft) !important; border-color:var(--border) !important; }}
.stApp [data-baseweb="select"] div, .stApp [data-baseweb="select"] span, .stApp input {{
    color:var(--text) !important; -webkit-text-fill-color:var(--text); }}
.stApp [data-baseweb="select"] [data-baseweb="tag"], .stApp [data-baseweb="select"] [data-baseweb="tag"] * {{
    background-color:var(--blue) !important; color:#fff !important; -webkit-text-fill-color:#fff; }}
.stApp [data-testid="stSliderThumbValue"], .stApp [data-testid="stThumbValue"],
.stApp [data-testid="stTickBarMin"], .stApp [data-testid="stTickBarMax"] {{ color:var(--text) !important; }}
[data-baseweb="popover"] ul, [data-baseweb="popover"] li, [data-baseweb="menu"], [data-baseweb="calendar"] {{
    background:var(--card) !important; color:var(--text) !important; }}
[data-baseweb="popover"] li:hover {{ background:var(--soft) !important; }}
[data-baseweb="calendar"] div, [data-baseweb="calendar"] button {{ color:var(--text); }}

/* ---------- hero ---------- */
.stApp .hero {{ display:flex; justify-content:space-between; align-items:flex-end; gap:24px; margin-bottom:.4rem; }}
.stApp .hero h1 {{ font-size:2rem; margin:0; line-height:1.1; }}
.stApp .hero h1 b {{ color:var(--blue); font-weight:700; }}
.stApp .hero .sub {{ color:var(--muted); margin-top:.35rem; font-size:.95rem; }}
.stApp .pill {{ display:inline-flex; align-items:center; gap:6px; padding:6px 14px; border-radius:999px; font-size:.74rem;
              color:var(--muted); background:var(--card); border:1px solid var(--border); white-space:nowrap; }}
.stApp .pill i {{ width:7px; height:7px; border-radius:50%; background:var(--yellow); display:inline-block; }}
.stApp .insight {{ background:linear-gradient(90deg, rgba(33,158,188,.16), var(--card) 70%); border-left:4px solid var(--blue); border-radius:14px; padding:12px 18px;
                 margin:12px 0 18px; font-size:.98rem; color:var(--text);  }}
.stApp .insight b {{ color:var(--sky); }}

/* ---------- KPI cards: icon tile + label + number (+ small change). Nothing else. ---------- */
.stApp .kpi-grid {{ display:grid; grid-template-columns:repeat(3, minmax(0,1fr)); gap:14px; margin:6px 0 14px; }}
@media (min-width: 1800px) {{ .stApp .kpi-grid {{ grid-template-columns:repeat(6, minmax(0,1fr)); }} }}
@media (max-width: 640px)  {{ .stApp .kpi-grid {{ grid-template-columns:repeat(2, minmax(0,1fr)); }} }}
.stApp .kpi {{ display:flex; align-items:center; gap:14px; background:var(--card); border-radius:8px; padding:18px 16px; min-width:0; overflow:hidden; }}
.stApp .kpi-ico {{ width:44px; height:44px; border-radius:8px; display:grid; place-items:center; flex:none;
                 background:color-mix(in srgb, var(--accent) 18%, var(--card)); }}
.stApp .kpi-ico i {{ width:16px; height:16px; border-radius:50%; background:var(--accent); display:block; }}
.stApp .kpi-body {{ min-width:0; flex:1 1 auto; text-align:left; }}
.stApp .kpi-label {{ font-size:.78rem; font-weight:500; color:var(--muted); line-height:1.25; text-align:left; }}
.stApp .kpi-value {{ font-family:'Poppins',sans-serif; font-weight:600; font-size:1.55rem; line-height:1.2; margin-top:3px;
                   color:var(--text); font-variant-numeric:tabular-nums; white-space:nowrap; }}
.stApp .kpi-unit {{ font-size:.85rem; color:var(--muted); margin-left:2px; font-weight:500; }}
.stApp .chip-row {{ margin-top:4px; }}
.stApp .chip {{ display:inline-block; padding:1px 8px; border-radius:999px; white-space:nowrap; font-size:.68rem; font-weight:700;
              font-variant-numeric:tabular-nums; }}
.stApp .chip.good {{ color:var(--sky); background:rgba(142,202,230,.15); }}
.stApp .chip.bad  {{ color:var(--red); background:rgba(255,92,92,.16); }}
.stApp .chip.flat {{ color:var(--muted); background:rgba(163,172,191,.15); }}
.stApp .chip-sub:empty {{ display:none; }}

/* ---------- generic cards, notes, section titles ---------- */
.stApp .card {{ background:var(--card); border-radius:8px; padding:16px 18px; height:100%;  }}
.stApp .card h4 {{ margin:0 0 4px; font-size:1rem; }}
.stApp .card .tag {{ font-size:.7rem; color:var(--blue); font-weight:700; text-transform:uppercase; letter-spacing:.08em; }}
.stApp .card .stat {{ display:grid; grid-template-columns:repeat(2, minmax(0,1fr)); gap:10px 14px; margin:10px 0; }}
.stApp .card .stat div {{ font-size:.72rem; color:var(--muted); }}
.stApp .card .stat b {{ display:block; font-family:'Poppins',sans-serif; font-size:1.15rem; color:var(--text); }}
.stApp .card p {{ color:var(--muted); font-size:.84rem; margin:6px 0 0; line-height:1.45; }}
.stApp .note {{ background:rgba(255,255,255,.04); border:1px dashed var(--border); border-radius:12px; padding:10px 14px; color:var(--muted); font-size:.85rem; }}
.stApp .warn {{ background:rgba(255,183,3,.10); border-left:4px solid var(--yellow); border-radius:12px; padding:10px 14px;
              color:var(--text); font-size:.85rem; }}
.stApp .section-title {{ font-family:'Poppins',sans-serif; font-size:.95rem; font-weight:700; text-transform:uppercase; letter-spacing:.05em; margin:22px 0 2px; color:var(--text); }}
.stApp .section-sub {{ color:var(--muted); font-size:.85rem; margin-bottom:8px; }}

/* ---------- charts sit on white cards ---------- */
[data-testid="stPlotlyChart"] {{ background:var(--card); border-radius:8px; padding:8px 10px;  }}

/* ---------- tabs, metrics, expanders ---------- */
.stApp button[data-baseweb="tab"] {{ font-family:'Poppins',sans-serif; font-weight:600; letter-spacing:.14em; text-transform:uppercase; font-size:.78rem; }}
.stApp button[data-baseweb="tab"] p {{ color:var(--muted); }}
.stApp button[data-baseweb="tab"][aria-selected="true"] p {{ color:var(--text); }}
.stApp div[data-baseweb="tab-highlight"] {{ background-color:var(--blue) !important; }}
.stApp div[data-baseweb="tab-border"] {{ background-color:rgba(242,245,250,.10) !important; }}
.stApp div[data-testid="stMetric"] {{ background:var(--card); border-radius:8px; padding:12px 16px;  }}
.stApp div[data-testid="stMetric"] * {{ color:var(--text); }}
.stApp div[data-testid="stMetricLabel"] * {{ color:var(--muted); }}
.stApp [data-testid="stExpander"] details {{ background:var(--card); border-radius:8px; }}
.stApp [data-testid="stExpander"] summary, .stApp [data-testid="stExpander"] summary * {{ color:var(--text); }}

/* ---------- tables (plain HTML, so they follow the palette) ---------- */
.stApp .tblwrap {{ background:var(--card); border-radius:8px; padding:6px 12px; overflow-x:auto; margin:6px 0 12px;
                  }}
.stApp table.tbl {{ width:100%; border-collapse:collapse; font-size:.86rem; }}
.stApp table.tbl th {{ text-align:left; color:var(--muted) !important; background:transparent !important; font-weight:700; font-size:.7rem;
                     text-transform:uppercase; letter-spacing:.05em; padding:10px; border:0; border-bottom:1px solid var(--border); }}
.stApp table.tbl td {{ color:var(--text) !important; background:transparent !important; padding:9px 10px; border:0; border-bottom:1px solid var(--border); }}
.stApp table.tbl tr:last-child td {{ border-bottom:0; }}
</style>
"""

    PLOT_LAYOUT = dict(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="DM Sans, system-ui, sans-serif", color=TEXT, size=12),
        margin=dict(l=10, r=10, t=78, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0, font=dict(size=11)),
        hoverlabel=dict(bgcolor=CARD, bordercolor=BORDER, font=dict(color=TEXT)),
        title=dict(font=dict(family="Poppins, sans-serif", size=13, color=TEXT), x=0.0, xanchor="left", y=0.97, yanchor="top"),
    )

    @classmethod
    def style_fig(cls, fig, title: str | None = None, height: int = 340):
        """Apply the light theme to a Plotly figure."""
        fig.update_layout(**cls.PLOT_LAYOUT, height=height)
        if title:
            fig.update_layout(title_text=f"<b>{title.upper()}</b>")
        fig.update_xaxes(gridcolor=cls.GRID, zerolinecolor=cls.GRID, linecolor=cls.BORDER, tickfont=dict(color=cls.MUTED))
        fig.update_yaxes(gridcolor=cls.GRID, zerolinecolor=cls.GRID, linecolor=cls.BORDER, tickfont=dict(color=cls.MUTED))
        return fig


st.set_page_config(page_title="Cancellation Tipping Point | Bengaluru", page_icon="🚖", layout="wide")
st.markdown(T.CSS, unsafe_allow_html=True)

DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
STAGES = ["searching", "early_post_assignment", "en_route", "after_arrival"]
STAGE_LABEL = {"searching": "Searching (no driver yet)", "early_post_assignment": "Early (<2 min after match)",
               "en_route": "Driver en route", "after_arrival": "After driver arrived"}


# ============================================================ KPI cards (simple version)
def kpi_card(label: str, value: str, unit: str, chip_html: str, accent: str, tip: str) -> str:
    """One plain card: coloured icon tile, label, big number, small change chip. The hover text explains the metric."""
    return (f'<div class="kpi" style="--accent:{accent}" title="{html.escape(tip, quote=True)}">'
            f'<div class="kpi-ico"><i></i></div>'
            f'<div class="kpi-body"><div class="kpi-label">{html.escape(label)}</div>'
            f'<div class="kpi-value">{value}<span class="kpi-unit">{unit}</span></div>{chip_html}</div></div>')


def build_kpi_html(df: pd.DataFrame, take_rate: float = C.TAKE_RATE) -> str:
    """Six headline cards for the current filter selection. (HTML is built without indentation on purpose:
    Streamlit's markdown would treat 4+ leading spaces as a code block.) The small chip is the change vs the prior 4 weeks."""
    k, d = A.kpis(df, take_rate), A.kpi_deltas(df, 28, take_rate)
    rev_n, rev_u = cards.fmt_inr(k["revenue_at_risk"])
    lift, late = k["rain_lift"], k["late_share"]
    chip = lambda key, kind, good: cards.delta_chip(d.get(key), kind, good, suffix="")  # noqa: E731
    note = " Small chip = change vs the prior 4 weeks."
    items = [
        kpi_card("Ride requests", cards.fmt_int(k["rides"]), "", chip("rides", "rel", "neutral"), T.AZURE,
                 "Number of ride requests in the current filter selection (synthetic data)." + note),
        kpi_card("Cancellation rate", f"{k['cancel_rate'] * 100:.1f}", "%", chip("cancel_rate", "pp", "down"), T.ORANGE,
                 "Cancelled requests / all requests, rider or driver, any stage. Excludes no-driver-found." + note),
        kpi_card("Failed fulfilment", f"{k['failed_rate'] * 100:.1f}", "%", chip("failed_rate", "pp", "down"), T.RED,
                 "(Cancellations + no-driver-found) / requests: the share of requests that never became a trip." + note),
        kpi_card("Revenue at risk", f"₹{rev_n}", rev_u, chip("revenue_at_risk", "rel", "down"), T.YELLOW,
                 f"{take_rate * 100:.0f}% (assumed take rate) x quoted fare of cancelled + no-driver-found requests. Gross fare is not revenue." + note),
        kpi_card("Late cancellations", "-" if math.isnan(late) else f"{late * 100:.0f}", "%", chip("late_share", "pp", "down"), T.LIME,
                 "Share of cancellations after the driver is already on the way or has arrived (wasted driver time)." + note),
        kpi_card("Rain risk multiple", "-" if math.isnan(lift) else f"{lift:.2f}", "x", chip("rain_lift", "x", "down"), T.SKY,
                 "Cancel rate of matched rides in rain >= 2.5 mm/h divided by the rate in dry or light rain. Descriptive, not causal." + note),
    ]
    return '<div class="kpi-grid">' + "".join(items) + "</div>"


# ============================================================ helpers
def show(fig):
    """Render a Plotly figure full-width (works across Streamlit versions)."""
    cfg = {"displayModeBar": False}
    try:
        st.plotly_chart(fig, use_container_width=True, config=cfg)
    except TypeError:
        st.plotly_chart(fig, width="stretch", config=cfg)


def table(df: pd.DataFrame):
    """Small tables are drawn as HTML so they follow the light palette (st.dataframe uses the config.toml theme)."""
    raw = df.to_html(index=False, border=0, classes="tbl", escape=True, na_rep="-", justify="left")
    raw = re.sub(r">\s+<", "><", raw).strip()          # no blank lines / indentation inside the HTML for markdown
    st.markdown(f'<div class="tblwrap">{raw}</div>', unsafe_allow_html=True)


def section(title: str, sub: str = ""):
    st.markdown(f'<div class="section-title">{title}</div><div class="section-sub">{sub}</div>', unsafe_allow_html=True)


def pct(x, d=1):
    return f"{x * 100:.{d}f}%"


def inr(x):
    n, u = cards.fmt_inr(x)
    return f"₹{n}{(' ' + u) if u else ''}"


def err_bars(t: pd.DataFrame):
    return dict(type="data", symmetric=False, array=((t.hi - t.rate) * 100).tolist(),
                arrayminus=((t.rate - t.lo) * 100).tolist(), color="rgba(242,245,250,.5)", thickness=1.2)


# ============================================================ data + model loading
@st.cache_data(show_spinner="Loading rides...")
def load_data():
    url = os.environ.get("DATABASE_URL")
    if url:
        try:
            from sqlalchemy import create_engine
            raw = pd.read_sql("SELECT * FROM rides", create_engine(url))
            return A.coerce_types(raw), "PostgreSQL"
        except Exception as e:  # noqa: BLE001 - fall back, but tell the user why
            return A.load_rides(), f"CSV (PostgreSQL unavailable: {type(e).__name__})"
    return A.load_rides(), "CSV file"


@st.cache_resource(show_spinner="Loading model...")
def load_model():
    report = json.loads((C.ARTIFACT_DIR / "train_report.json").read_text())
    bundle = joblib.load(C.ARTIFACT_DIR / report["deployed_bundle"])
    metrics = json.loads((C.ARTIFACT_DIR / "metrics.json").read_text())
    preds = pd.read_csv(C.ARTIFACT_DIR / "test_predictions.csv")
    return report, bundle, metrics, preds


df_all, source = load_data()

# ============================================================ sidebar filters
with st.sidebar:
    st.markdown("### Filters")
    dmin, dmax = df_all.request_date.min().date(), df_all.request_date.max().date()
    dr = st.date_input("Request date", value=(dmin, dmax), min_value=dmin, max_value=dmax)
    d0, d1 = (dr[0], dr[1]) if isinstance(dr, (tuple, list)) and len(dr) == 2 else (dr, dr)
    zone_opts = sorted(df_all.pickup_zone.unique())
    zones = st.multiselect("Pickup zone", zone_opts, default=zone_opts)
    veh_opts = sorted(df_all.vehicle_type.unique())
    vehs = st.multiselect("Vehicle type", veh_opts, default=veh_opts)
    pay_opts = sorted(df_all.payment_type.unique())
    pays = st.multiselect("Payment type", pay_opts, default=pay_opts)
    st.markdown("### Assumption")
    take_rate = st.slider("Platform take rate (%)", 5, 30, int(round(C.TAKE_RATE * 100)),
                          help="PROJECT ASSUMPTION. Used for 'revenue at risk'. The 2025 aggregator guidelines imply an "
                               "aggregator share of at most ~20% for own-vehicle drivers, but this was not verified for Uber in Karnataka.") / 100
    st.markdown(f'<div class="note">Data source: <b>{source}</b><br>All rides are <b>synthetic</b>.</div>', unsafe_allow_html=True)

f = df_all[(df_all.request_date.dt.date >= d0) & (df_all.request_date.dt.date <= d1)
           & df_all.pickup_zone.isin(zones) & df_all.vehicle_type.isin(vehs) & df_all.payment_type.isin(pays)]
if len(f) == 0:
    st.warning("No rides match these filters. Widen the date range or select more zones/vehicles.")
    st.stop()
m = f[f.is_matched == 1]

# ============================================================ hero
cp = A.changepoint(m)
st.markdown(
    '<div class="hero"><div><h1>Cancellation <b>Tipping Point</b></h1>'
    '<div class="sub">Bengaluru ride-cancellation intelligence · ORR-Bellandur, Silk Board, Whitefield, Airport and more</div></div>'
    '<span class="pill"><i></i>Synthetic dataset · not real Uber data</span></div>', unsafe_allow_html=True)
kp = A.kpis(f, take_rate)
if len(cp):
    c0 = cp.iloc[0]
    st.markdown(
        f'<div class="insight"><b>{kp["cancel_rate"] * 100:.0f}%</b> of requests end in a cancellation. '
        f'Once the assigned driver\'s ETA slips <b>{int(c0.tipping_point_min)}+ minutes</b> past the quote, the cancel rate jumps from '
        f'<b>{c0.rate_below * 100:.0f}%</b> to <b>{c0.rate_at_or_above * 100:.0f}%</b> ({c0.rate_ratio:.1f}x).</div>', unsafe_allow_html=True)

tab_over, tab_explore, tab_predict, tab_model = st.tabs(["Overview", "Explore", "Predict", "Model & impact"])

# ============================================================ OVERVIEW
with tab_over:
    st.markdown(build_kpi_html(f, take_rate), unsafe_allow_html=True)
    c1, c2 = st.columns([3, 2])
    with c1:
        w = A.weekly_series(f, take_rate)
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(go.Bar(x=w.week, y=w.pct_in_rain * 100, name="Requests in rain (%)", marker_color="rgba(33,158,188,.40)",
                             hovertemplate="%{y:.1f}% in rain<extra></extra>"), secondary_y=True)
        fig.add_trace(go.Scatter(x=w.week, y=w.failed_rate * 100, name="Failed fulfilment (%)", mode="lines",
                                 line=dict(color=T.RED, width=2, dash="dot")), secondary_y=False)
        fig.add_trace(go.Scatter(x=w.week, y=w.cancel_rate * 100, name="Cancellation rate (%)", mode="lines+markers",
                                 line=dict(color=T.ORANGE, width=3), marker=dict(size=6)), secondary_y=False)
        T.style_fig(fig, "Weekly cancellation rate vs monsoon exposure", 360)
        fig.update_yaxes(title_text="% of requests", tickformat=".0f", secondary_y=False)
        rain_max = float(max(w.pct_in_rain.max() * 100, 1.0))
        fig.update_yaxes(title_text="% requests in rain", tickformat=".0f", range=[0, rain_max * 3.2],
                         showgrid=False, secondary_y=True)
        show(fig)
    with c2:
        zs = A.zone_summary(f, take_rate).sort_values("rate")
        fig = go.Figure(go.Bar(
            y=zs.pickup_zone, x=zs.rate * 100, orientation="h", error_x=err_bars(zs),
            marker=dict(color=zs.rate, colorscale=[[0, T.GREEN], [.45, T.LIME], [.75, T.YELLOW], [1, T.ORANGE]], showscale=False),
            customdata=np.c_[zs.n, zs.failed_rate * 100, zs.revenue_at_risk / 1e5],
            hovertemplate="<b>%{y}</b><br>Cancel rate %{x:.1f}% (95% CI)<br>%{customdata[0]:,.0f} requests<br>"
                          "Failed fulfilment %{customdata[1]:.1f}%<br>Revenue at risk ₹%{customdata[2]:.1f} L<extra></extra>"))
        T.style_fig(fig, "Cancellation rate by pickup zone (95% CI)", 360)
        fig.update_xaxes(title_text="% of requests cancelled")
        show(fig)

    section("Bengaluru hotspots", "What the data says about four corridors, and the real-world pressure behind each. Numbers follow your filters.")
    spots = {
        "ORR-Bellandur": ("Tech-park shift change on a waterlogging-prone corridor",
                          "Evening log-offs create demand spikes while rain slows the corridor, so surge moves after you book."),
        "Silk Board": ("A notorious junction: drivers get stuck before the pickup",
                       "Congestion stretches ETAs after assignment, which pushes riders to cancel and re-book."),
        "Whitefield": ("Far from the city core: thin driver supply",
                       "Longer pickups and more no-driver-found outcomes than most zones."),
        "Kempegowda Airport": ("~40 km out: long trips, empty returns",
                               "Drivers weigh a long empty return. No-driver-found is the main failure here."),
    }
    cols = st.columns(4)
    for col, (z, (head, body)) in zip(cols, spots.items()):
        g, gm = f[f.pickup_zone == z], m[m.pickup_zone == z]
        with col:
            if len(g) < 30:
                st.markdown(f'<div class="card"><div class="tag">{z}</div><h4>{head}</h4><p>Not enough rides in the current filter.</p></div>', unsafe_allow_html=True)
            else:
                st.markdown(
                    f'<div class="card"><div class="tag">{z}</div><h4>{head}</h4>'
                    f'<div class="stat"><div><b>{g.is_cancelled.mean() * 100:.1f}%</b>cancelled</div>'
                    f'<div><b>{A.failed_mask(g).mean() * 100:.1f}%</b>failed</div>'
                    f'<div><b>{gm.eta_drift_min.mean():.1f}m</b>ETA drift</div>'
                    f'<div><b>{gm.pickup_distance_km.mean():.1f}km</b>pickup</div></div><p>{body}</p></div>', unsafe_allow_html=True)
    with st.expander("Real-world context and sources (public reporting)"):
        st.markdown(
            "- **Cancellations and surcharges were reported among the top consumer grievances about ride-hailing in Bengaluru** (Deccan Herald).\n"
            "- **2025 Motor Vehicle Aggregator Guidelines (MoRTH, July 2025), as reported by Business Standard, Deccan Herald and others:** surge up to 2x the base fare; "
            "a cancellation penalty of 10% of the fare, capped at ₹100; own-vehicle drivers get at least 80% of the fare. "
            "States were given time to adopt them, and applicability to Uber in Karnataka was not verified here.\n"
            "- **Oct 2022:** the Karnataka Transport Department ordered Uber, Ola and Rapido to stop app-based auto services after overcharging complaints (widely reported; the companies disputed it).\n\n"
            "These motivate the four simulated drivers (ETA drift, surge shock, driver deadhead, monsoon rain). They are context, not calibration targets: "
            "the dataset is simulated and its magnitudes are assumptions.")

# ============================================================ EXPLORE
with tab_explore:
    section("The tipping point", "Cancellation rate by ETA drift (assigned ETA minus quoted ETA). Shaded band = 95% confidence interval.")
    mm = m.dropna(subset=["eta_drift_min"]).assign(drift_bin=lambda d: A.eta_drift_bin(d.eta_drift_min))
    t = A.rate_table(mm, "drift_bin", min_n=30)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=t.drift_bin, y=t.hi * 100, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=t.drift_bin, y=t.lo * 100, mode="lines", line=dict(width=0), fill="tonexty",
                             fillcolor="rgba(251,133,0,.18)", showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=t.drift_bin, y=t.rate * 100, mode="lines+markers", name="Cancel rate", line=dict(color=T.ORANGE, width=3),
                             marker=dict(size=7), customdata=t.n, hovertemplate="Drift %{x:.0f} min<br>%{y:.1f}% cancelled<br>%{customdata:,.0f} rides<extra></extra>"))
    if len(cp):
        fig.add_vline(x=float(cp.iloc[0].tipping_point_min) - 0.5, line_dash="dash", line_color=T.RED,
                      annotation_text=f"Tipping point: {int(cp.iloc[0].tipping_point_min)}+ min", annotation_font_color=T.RED)
    T.style_fig(fig, None, 360)
    fig.update_xaxes(title_text="ETA drift, minutes (tails pooled at -2 and 20)")
    fig.update_yaxes(title_text="% cancelled")
    show(fig)
    if len(cp):
        with st.expander("How the tipping point is found (and what it is not)"):
            st.markdown("For every possible cut-off we compare **one common cancel rate** with **two rates (below / at-or-above)** using the binomial "
                        "log-likelihood gain, and keep the best cut-off (each side needs 500+ rides). This is a *descriptive change-point*, not a hypothesis test, and the "
                        "curve is smooth, so neighbouring cut-offs are nearly as good. In this synthetic data the break is built into how outcomes were simulated.")
            show_cols = cp[["tipping_point_min", "rate_below", "rate_at_or_above", "rate_ratio", "lr_statistic"]].copy()
            show_cols[["rate_below", "rate_at_or_above"]] = (show_cols[["rate_below", "rate_at_or_above"]] * 100).round(1)
            show_cols = show_cols.round(2)
            show_cols.columns = ["Cut-off (min)", "Rate below %", "Rate at/above %", "Ratio", "LR statistic"]
            table(show_cols)

    section("Drivers and how they interact", "Matched rides only (a driver was assigned). Error bars are 95% CIs.")
    mb = A.add_bands(m).assign(driver_cancel=lambda d: (d.cancelled_by == "driver").astype(int))
    a1, a2 = st.columns(2)
    for col, band, title, order in ((a1, "eta_band", "ETA drift x rain", ["< 3 min", "3-6 min", ">= 6 min"]),
                                    (a2, "shock_band", "Surge shock x rain", ["< 5%", "5-15%", ">= 15%"])):
        with col:
            tt = A.rate_table(mb, [band, "rain_band"], min_n=30)
            fig = go.Figure()
            for rb, color in (("Dry / light", T.BLUE), ("Rain >= 2.5 mm/h", T.ORANGE)):
                s = (tt[tt.rain_band == rb].assign(**{band: lambda d, b=band: d[b].astype(str)})
                     .set_index(band).reindex(order).reset_index().dropna(subset=["rate"]))
                fig.add_trace(go.Bar(x=s[band].astype(str), y=s.rate * 100, name=rb, marker_color=color, error_y=err_bars(s),
                                     customdata=s.n, hovertemplate="%{y:.1f}% cancelled<br>%{customdata:,.0f} rides<extra></extra>"))
            T.style_fig(fig, title, 330)
            fig.update_layout(barmode="group")
            fig.update_yaxes(title_text="% cancelled")
            show(fig)
    b1, b2 = st.columns(2)
    with b1:
        td = A.rate_table(mb, "deadhead_band", min_n=30)
        tdr = A.rate_table(mb, "deadhead_band", target="driver_cancel", min_n=30)
        fig = go.Figure()
        fig.add_trace(go.Bar(x=td.deadhead_band.astype(str), y=td.rate * 100, name="All cancellations", marker_color=T.ORANGE, error_y=err_bars(td)))
        fig.add_trace(go.Bar(x=tdr.deadhead_band.astype(str), y=tdr.rate * 100, name="Driver-initiated", marker_color=T.LIME))
        T.style_fig(fig, "Driver deadhead: pickup distance / trip distance", 330)
        fig.update_layout(barmode="group")
        fig.update_yaxes(title_text="% of matched rides")
        show(fig)
    with b2:
        hm = A.hour_dow_matrix(f)
        fig = go.Figure(go.Heatmap(z=(hm.values * 100), x=list(hm.columns), y=[DAYS[i] for i in hm.index],
                                   colorscale=[[0, "#1B2136"], [.35, T.BLUE], [.7, T.YELLOW], [1, T.ORANGE]], colorbar=dict(title="%", thickness=10),
                                   hovertemplate="%{y} %{x}:00<br>%{z:.1f}% cancelled<extra></extra>"))
        T.style_fig(fig, "When: cancel rate by hour and weekday (all requests)", 330)
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(title_text="Hour of request (IST)", dtick=3)
        show(fig)

    section("Early vs late cancellations and where they happen")
    d1c, d2c = st.columns(2)
    with d1c:
        cc = f[f.is_cancelled == 1].groupby(["cancellation_stage", "cancelled_by"]).size().reset_index(name="n")
        fig = go.Figure()
        for who, color in (("rider", T.AZURE), ("driver", T.ORANGE)):
            s = cc[cc.cancelled_by == who].set_index("cancellation_stage").reindex(STAGES).fillna(0)
            fig.add_trace(go.Bar(x=[STAGE_LABEL[x] for x in STAGES], y=s.n, name=f"Cancelled by {who}", marker_color=color))
        T.style_fig(fig, "Cancellations by stage and who cancelled", 330)
        fig.update_layout(barmode="stack")
        fig.update_yaxes(title_text="cancellations")
        show(fig)
    with d2c:
        zs = A.zone_summary(f, take_rate)
        lat = [C.ZONE_COORDS[z][0] for z in zs.pickup_zone]
        lon = [C.ZONE_COORDS[z][1] for z in zs.pickup_zone]
        size = (10 + 30 * (zs.n / zs.n.max())).tolist()
        hover = [f"<b>{z}</b><br>{r * 100:.1f}% cancelled<br>{n:,} requests" for z, r, n in zip(zs.pickup_zone, zs.rate, zs.n)]
        marker = dict(size=size, color=(zs.rate * 100).tolist(), colorscale=[[0, T.GREEN], [.45, T.LIME], [.75, T.YELLOW], [1, T.ORANGE]],
                      showscale=True, colorbar=dict(title="%", thickness=10))
        try:  # tiles need internet in the browser; fall back to a plain lat/lon plot if the map layer is unavailable
            trace_cls = getattr(go, "Scattermap", None)
            if trace_cls is not None:
                fig = go.Figure(trace_cls(lat=lat, lon=lon, mode="markers", marker=marker, hovertext=hover, hoverinfo="text"))
                fig.update_layout(map=dict(style="carto-darkmatter", center=dict(lat=12.99, lon=77.64), zoom=9.2))
            else:
                fig = go.Figure(go.Scattermapbox(lat=lat, lon=lon, mode="markers", marker=marker, hovertext=hover, hoverinfo="text"))
                fig.update_layout(mapbox=dict(style="carto-darkmatter", center=dict(lat=12.99, lon=77.64), zoom=9.2))
        except Exception:  # noqa: BLE001
            fig = go.Figure(go.Scatter(x=lon, y=lat, mode="markers", marker=marker, hovertext=hover, hoverinfo="text"))
        T.style_fig(fig, "Zone map: size = requests, colour = cancel rate", 330)
        show(fig)

# ============================================================ PREDICT
with tab_predict:
    try:
        report, bundle, metrics, preds = load_model()
    except Exception as e:  # noqa: BLE001
        st.error(f"Model artifacts could not be loaded ({type(e).__name__}). Run `python -m ml.train && python -m ml.evaluate` to rebuild them.")
        st.stop()
    model, thr = bundle["model"], bundle["threshold"]
    base_rate = metrics["test_period"]["train_cancel_rate"]
    zl = sorted(C.ZONE_COORDS)

    PRESETS = {
        "Calm afternoon, Indiranagar": dict(pickup_zone="Indiranagar", drop_zone="HSR Layout", vehicle_type="Go", payment_type="UPI", hour=15, is_weekend=False,
                                            rain_mm_hr=0.0, surge_request=1.0, surge_assigned=1.0, trip_distance_km=7.0, pickup_distance_km=1.0,
                                            eta_initial_min=5.0, eta_assigned_min=5.0, rider_prior_rides=25, rider_prior_cancels=2,
                                            driver_prior_assigned=40, driver_prior_cancels=2),
        "Monsoon evening, ORR-Bellandur": dict(pickup_zone="ORR-Bellandur", drop_zone="Koramangala", vehicle_type="Auto", payment_type="Cash", hour=19, is_weekend=False,
                                               rain_mm_hr=9.0, surge_request=1.4, surge_assigned=1.9, trip_distance_km=9.0, pickup_distance_km=3.4,
                                               eta_initial_min=6.0, eta_assigned_min=15.0, rider_prior_rides=6, rider_prior_cancels=2,
                                               driver_prior_assigned=30, driver_prior_cancels=5),
        "Silk Board peak, short trip, far pickup": dict(pickup_zone="Silk Board", drop_zone="HSR Layout", vehicle_type="Auto", payment_type="UPI", hour=18, is_weekend=False,
                                                        rain_mm_hr=0.0, surge_request=1.2, surge_assigned=1.3, trip_distance_km=2.5, pickup_distance_km=3.5,
                                                        eta_initial_min=7.0, eta_assigned_min=13.0, rider_prior_rides=12, rider_prior_cancels=1,
                                                        driver_prior_assigned=60, driver_prior_cancels=8),
        "Airport drop-off, late night": dict(pickup_zone="Koramangala", drop_zone="Kempegowda Airport", vehicle_type="Go", payment_type="Card", hour=23, is_weekend=False,
                                             rain_mm_hr=0.0, surge_request=1.0, surge_assigned=1.1, trip_distance_km=42.0, pickup_distance_km=2.0,
                                             eta_initial_min=6.0, eta_assigned_min=8.0, rider_prior_rides=40, rider_prior_cancels=3,
                                             driver_prior_assigned=20, driver_prior_cancels=1),
    }

    def apply_preset():
        for k, v in PRESETS[st.session_state["preset"]].items():
            st.session_state[f"in_{k}"] = v

    for k, v in PRESETS["Calm afternoon, Indiranagar"].items():
        st.session_state.setdefault(f"in_{k}", v)

    section("Predict a ride's cancellation risk",
            "Moment of prediction: a driver has just been assigned. Inputs are only what the app knows at that moment (never the outcome, stage or IDs).")
    st.selectbox("Start from a scenario", list(PRESETS), key="preset", on_change=apply_preset)
    left, right = st.columns([3, 2])
    with left:
        r1 = st.columns(4)
        pickup_zone = r1[0].selectbox("From (pickup zone)", zl, key="in_pickup_zone")
        drop_zone = r1[1].selectbox("To (drop zone)", zl, key="in_drop_zone")
        vehicle = r1[2].selectbox("Vehicle", list(C.FARE_CARD), key="in_vehicle_type")
        payment = r1[3].selectbox("Payment", ["UPI", "Cash", "Card", "Wallet"], key="in_payment_type")
        r2 = st.columns(4)
        hour = r2[0].slider("Hour (IST)", 0, 23, key="in_hour")
        weekend = r2[1].toggle("Weekend", key="in_is_weekend")
        rain = r2[2].slider("Rain (mm/h)", 0.0, 25.0, step=0.5, key="in_rain_mm_hr")
        trip_km = r2[3].number_input("Trip km", 1.5, 60.0, step=0.5, key="in_trip_distance_km")
        r3 = st.columns(4)
        surge_r = r3[0].slider("Surge at request", 1.0, 2.0, step=0.1, key="in_surge_request")
        surge_a = r3[1].slider("Surge at assignment", 1.0, 2.0, step=0.1, key="in_surge_assigned")
        eta_i = r3[2].number_input("ETA quoted (min)", 2.0, 40.0, step=0.5, key="in_eta_initial_min")
        eta_a = r3[3].number_input("ETA at assignment (min)", 2.0, 60.0, step=0.5, key="in_eta_assigned_min")
        r4 = st.columns(5)
        pick_km = r4[0].number_input("Driver pickup km", 0.2, 15.0, step=0.1, key="in_pickup_distance_km")
        rr = r4[1].number_input("Rider prior rides", 0, 300, key="in_rider_prior_rides")
        rc = r4[2].number_input("Rider prior cancels", 0, 300, key="in_rider_prior_cancels")
        dr_ = r4[3].number_input("Driver prior rides", 0, 500, key="in_driver_prior_assigned")
        dc_ = r4[4].number_input("Driver prior cancels", 0, 500, key="in_driver_prior_cancels")
    inputs = dict(pickup_zone=pickup_zone, drop_zone=drop_zone, vehicle_type=vehicle, payment_type=payment, hour=hour, is_weekend=weekend,
                  rain_mm_hr=rain, trip_distance_km=trip_km, surge_request=surge_r, surge_assigned=surge_a, eta_initial_min=eta_i,
                  eta_assigned_min=eta_a, pickup_distance_km=pick_km, rider_prior_rides=rr, rider_prior_cancels=min(rc, rr),
                  driver_prior_assigned=dr_, driver_prior_cancels=min(dc_, dr_))
    row = build_inference_row(inputs)
    p = float(model.proba(row)[0])
    with right:
        tone = T.RED if p >= 2 * thr else (T.YELLOW if p >= thr else T.GREEN)
        fig = go.Figure(go.Indicator(
            mode="gauge+number", value=p * 100, number=dict(suffix="%", font=dict(family="Poppins", size=44, color=T.TEXT), valueformat=".1f"),
            gauge=dict(axis=dict(range=[0, 80], tickcolor=T.MUTED), bar=dict(color=tone, thickness=0.28), bgcolor=T.SURFACE2, borderwidth=0,
                       steps=[dict(range=[0, thr * 100], color="rgba(33,158,188,.20)"), dict(range=[thr * 100, thr * 200], color="rgba(255,183,3,.30)"),
                              dict(range=[thr * 200, 80], color="rgba(255,92,92,.22)")],
                       threshold=dict(line=dict(color=T.TEXT, width=3), thickness=0.8, value=thr * 100))))
        T.style_fig(fig, "Calibrated cancellation probability", 290)
        fig.update_layout(margin=dict(l=34, r=34, t=78, b=10))
        show(fig)
        verdict = ("above the flag threshold" if p >= thr else "below the flag threshold")
        st.markdown(f'<div class="note">Typical matched ride: <b>{base_rate * 100:.0f}%</b>. Flag threshold (cost-based): <b>{thr * 100:.0f}%</b>. '
                    f'This ride is <b>{verdict}</b> ({p / base_rate:.1f}x the typical ride).</div>', unsafe_allow_html=True)
    e1, e2 = st.columns(2)
    with e1:
        gc = group_contributions(model, row, bundle["baseline"]).head(8).iloc[::-1]
        fig = go.Figure(go.Bar(y=gc.group, x=gc.contribution * 100, orientation="h",
                               marker_color=[T.RED if v > 0 else T.GREEN for v in gc.contribution],
                               hovertemplate="%{y}: %{x:+.1f} pp<extra></extra>"))
        T.style_fig(fig, "What moves this ride's risk vs a typical ride", 330)
        fig.update_xaxes(title_text="change in probability, percentage points")
        show(fig)
        st.caption("One-at-a-time what-if: each feature group is swapped for its typical value and the model re-scored. Not additive like SHAP.")
    with e2:
        what_ifs = {"No ETA drift (assigned ETA = quoted ETA)": dict(eta_assigned_min=eta_i),
                    "No rain": dict(rain_mm_hr=0.0),
                    "No surge shock (assignment surge = request surge)": dict(surge_assigned=surge_r),
                    "Nearby driver (1 km pickup)": dict(pickup_distance_km=1.0)}
        rows = []
        for name, change in what_ifs.items():
            p2 = float(model.proba(build_inference_row({**inputs, **change}))[0])
            rows.append({"Model what-if": name, "Risk then": f"{p2 * 100:.1f}%", "Change": f"{(p2 - p) * 100:+.1f} pp"})
        section("Model what-ifs")
        table(pd.DataFrame(rows))
        if all(abs(float(r_["Change"].split()[0])) < 0.05 for r_ in rows):
            st.caption("No change because this ride has no ETA drift, rain, surge shock or long pickup to remove. "
                       "Try the 'Monsoon evening' scenario above to see the what-ifs move.")
        st.markdown('<div class="warn"><b>Prediction is not causation.</b> A high score says rides like this tend to cancel in the training data. '
                    'It does not prove that fixing the ETA, price or distance would prevent the cancellation; that needs an experiment (see Model &amp; impact).</div>',
                    unsafe_allow_html=True)

# ============================================================ MODEL & IMPACT
with tab_model:
    dep = report["deployed_model"]
    mt = metrics["models"][dep]
    tp_ = metrics["test_period"]
    backend = report["gbm_backend"]
    gbm_label = "XGBoost" if backend == "xgboost" else "Gradient boosting (scikit-learn HistGradientBoosting)"
    section("Model check on the untouched test period",
            f"Trained on rides before {C.TEST_START}; tested on {tp_['rides']:,} matched rides from {tp_['start'][:10]} to {tp_['end'][:10]}. "
            f"Deployed model: <b>{'Logistic regression' if dep == 'logistic_regression' else gbm_label}</b> (chosen on the validation slice, never on test).")
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("ROC-AUC", f"{mt['roc_auc']:.3f}")
    k1.caption(f"95% CI {mt['roc_auc_ci95'][0]:.2f} to {mt['roc_auc_ci95'][1]:.2f}")
    k2.metric("PR-AUC", f"{mt['pr_auc']:.3f}")
    k2.caption(f"a no-skill model scores {tp_['cancel_rate']:.2f}")
    k3.metric("Precision @ threshold", f"{mt['precision']:.2f}")
    k3.caption("of flagged rides, share that cancel")
    k4.metric("Recall @ threshold", f"{mt['recall']:.2f}")
    k4.caption("of cancels, share that get flagged")
    k5.metric("Brier (calibrated)", f"{mt['brier']:.3f}")
    k5.caption(f"before calibration {mt['brier_raw_uncalibrated']:.3f}; lower is better")

    comp = pd.DataFrame([{"Model": ("Logistic regression" if n == "logistic_regression" else gbm_label),
                          "ROC-AUC": round(v["roc_auc"], 3), "AUC 95% CI": f"{v['roc_auc_ci95'][0]:.3f}-{v['roc_auc_ci95'][1]:.3f}",
                          "PR-AUC": round(v["pr_auc"], 3), "Brier": round(v["brier"], 4), "Precision": round(v["precision"], 2),
                          "Recall": round(v["recall"], 2), "F1": round(v["f1"], 2),
                          "Deployed": "yes" if n == dep else ""} for n, v in metrics["models"].items()])
    table(comp)
    g1, g2, g3 = st.columns(3)
    with g1:
        fig = go.Figure()
        for n, color in (("logistic_regression", T.BLUE), ("gradient_boosting", T.ORANGE)):
            rc_ = metrics["models"][n]["roc_curve"]
            fig.add_trace(go.Scatter(x=rc_["fpr"], y=rc_["tpr"], mode="lines", name=f"{'Logistic' if n.startswith('log') else 'Boosting'} (AUC {metrics['models'][n]['roc_auc']:.3f})",
                                     line=dict(color=color, width=2.5)))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=T.MUTED, dash="dot"), showlegend=False))
        T.style_fig(fig, "ROC curve (test period)", 320)
        fig.update_xaxes(title_text="False positive rate")
        fig.update_yaxes(title_text="True positive rate")
        show(fig)
    with g2:
        cal = mt["calibration"]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=[0, .8], y=[0, .8], mode="lines", line=dict(color=T.MUTED, dash="dot"), name="Perfect"))
        fig.add_trace(go.Scatter(x=cal["mean_predicted_raw"], y=cal["observed_raw"], mode="lines+markers", name="Raw", line=dict(color=T.MUTED)))
        fig.add_trace(go.Scatter(x=cal["mean_predicted"], y=cal["observed"], mode="lines+markers", name="Calibrated", line=dict(color=T.GREEN, width=2.5)))
        T.style_fig(fig, "Calibration: predicted vs observed", 320)
        fig.update_xaxes(title_text="Mean predicted probability")
        fig.update_yaxes(title_text="Observed cancel rate")
        show(fig)
    with g3:
        cf = mt["confusion"]
        z = [[cf["tn"], cf["fp"]], [cf["fn"], cf["tp"]]]
        fig = go.Figure(go.Heatmap(z=z, x=["Predicted: stays", "Predicted: cancels"], y=["Actually stays", "Actually cancels"],
                                   text=[[f"{v:,}" for v in r_] for r_ in z], texttemplate="%{text}", showscale=False,
                                   colorscale=[[0, "#1B2136"], [1, "#2E7D5B"]]))
        T.style_fig(fig, f"Confusion matrix @ {mt['threshold'] * 100:.0f}% threshold", 320)
        fig.update_yaxes(autorange="reversed")
        show(fig)

    imp = pd.DataFrame(metrics["deployed_group_importance"]).sort_values("auc_drop")
    fig = go.Figure(go.Bar(y=imp.group, x=imp.auc_drop, orientation="h", marker_color=T.GREEN,
                           error_x=dict(type="data", array=imp.auc_drop_sd.tolist(), color="rgba(242,245,250,.5)")))
    T.style_fig(fig, "What the model relies on: AUC lost when a feature group is shuffled", 360)
    fig.update_xaxes(title_text="drop in ROC-AUC (larger = more important)")
    show(fig)
    st.caption("Rain has low direct importance because its effect flows through ETA drift, surge shock and deadhead, which the model already sees. "
               "On synthetic data this reflects how outcomes were simulated, not a finding about real riders.")

    section("Impact scenario: is intervening worth it?",
            "Flag rides whose risk is above a threshold and spend a small amount on each (e.g. a proactive nudge or a closer-driver re-dispatch). "
            "Every blue input is an ASSUMPTION you can change; the save rate is what a real experiment must measure.")
    s1, s2, s3, s4 = st.columns(4)
    tr = s1.slider("Take rate (%)", 5, 30, int(round(take_rate * 100)), key="imp_take") / 100
    sv = s2.slider("Save rate: % of flagged would-be cancels rescued", 0, 50, int(C.ASSUMED_SAVE_RATE * 100), key="imp_save") / 100
    cost = s3.slider("Cost per flagged ride (₹)", 0.0, 10.0, C.INTERVENTION_COST_INR, 0.5, key="imp_cost")
    thr_sel = s4.slider("Flag rides above risk (%)", 5, 90, int(round(mt["threshold"] * 100)), key="imp_thr") / 100
    pcol = f"p_{dep}"
    y, pp, fare = preds["is_cancelled"].values, preds[pcol].values, preds["fare_quoted_assigned_inr"].values
    curve = economics.net_value_curve(y, pp, fare, take_rate=tr, cost=cost, save_rate=sv)
    res = economics.net_value_for_flags(pp >= thr_sel, y, fare, take_rate=tr, cost=cost, save_rate=sv)
    best = curve.loc[curve.net_value.idxmax()]
    n_days = max((pd.to_datetime(preds.request_ts).max().normalize() - pd.to_datetime(preds.request_ts).min().normalize()).days + 1, 1)
    q1, q2, q3, q4 = st.columns(4)
    q1.metric("Rides flagged", f"{res['flagged']:,}")
    q1.caption(f"{res['flagged'] / len(preds) * 100:.0f}% of test rides")
    q2.metric("Would-be cancels reached", f"{res['true_cancels_flagged']:,}")
    q2.caption(f"{res['true_cancels_flagged'] / max(y.sum(), 1) * 100:.0f}% of all cancels")
    q3.metric("Recovered platform revenue", inr(res["recovered_revenue"]))
    q3.caption("save rate x take rate x fare")
    q4.metric("Net value after cost", inr(res["net_value"]))
    q4.caption(f"over {n_days} test days")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=curve.threshold * 100, y=curve.net_value, mode="lines", line=dict(color=T.GREEN, width=3), name="Net value (₹)"))
    fig.add_hline(y=0, line_color=T.MUTED, line_dash="dot")
    fig.add_vline(x=thr_sel * 100, line_color=T.YELLOW, line_dash="dash", annotation_text="your threshold", annotation_font_color=T.YELLOW)
    T.style_fig(fig, f"Net value vs flag threshold (best here: {best.threshold * 100:.0f}%)", 320)
    fig.update_xaxes(title_text="flag rides with predicted risk above (%)")
    fig.update_yaxes(title_text="net value on test rides (₹)")
    show(fig)
    gross_tp = res["gross_fare_of_flagged_cancels"]
    breakeven = (res["intervention_cost"] / (tr * gross_tp)) if gross_tp > 0 else float("nan")
    calc = pd.DataFrame([
        ("Flagged rides", f"{res['flagged']:,}"),
        ("... of which would really have cancelled", f"{res['true_cancels_flagged']:,}"),
        ("Gross quoted fare of those rides", inr(gross_tp)),
        (f"x take rate {tr * 100:.0f}%  =  platform revenue at risk in flagged cancels", inr(gross_tp * tr)),
        (f"x save rate {sv * 100:.0f}%  =  recovered platform revenue", inr(res["recovered_revenue"])),
        (f"- intervention cost ({res['flagged']:,} x ₹{cost:.1f})", inr(res["intervention_cost"])),
        ("= Net value", inr(res["net_value"])),
        ("Break-even save rate (net = 0)", f"{breakeven * 100:.1f}%" if breakeven == breakeven else "-"),
    ], columns=["Step", "Value"])
    table(calc)
    st.markdown('<div class="warn"><b>How to read this.</b> The model tells you <i>who is at risk</i>; the save rate says <i>whether acting helps</i>. '
                'Nothing in this dataset measures the save rate, so the result is a what-if, not a forecast. Proving it needs a randomised experiment, e.g. a '
                '<b>switchback A/B test</b> that alternates the intervention on and off by zone and time window (design in CASE_STUDY.md). '
                'Gross fare is never counted as revenue here, and synthetic-data performance will not transfer to real operations.</div>', unsafe_allow_html=True)
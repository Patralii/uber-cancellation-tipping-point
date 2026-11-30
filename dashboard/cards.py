"""KPI card rendering (pure Python -> HTML string, easy to unit-test).

IMPORTANT: Streamlit's markdown treats lines indented by 4+ spaces as code blocks, so every HTML
string below is built WITHOUT leading whitespace / blank lines.
"""
from __future__ import annotations

import html
import math

import pandas as pd

from dashboard import analytics as A
from dashboard import theme as T
from ml import config as C


# ------------------------------------------------------------------ formatting
def fmt_int(x) -> str:
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{int(round(x)):,}"


def fmt_inr(x: float) -> tuple[str, str]:
    """Indian-style compact rupees: (number, unit) -> ('10.3', 'L') meaning ₹10.3 lakh."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "-", ""
    if x >= 1e7:
        return f"{x / 1e7:.2f}", "Cr"
    if x >= 1e5:
        return f"{x / 1e5:.1f}", "L"
    if x >= 1e3:
        return f"{x / 1e3:.1f}", "K"
    return f"{x:.0f}", ""


def sparkline(values, color: str, uid: str) -> str:
    v = [float(x) for x in values if x is not None and not (isinstance(x, float) and math.isnan(x))]
    if len(v) < 3:
        return '<svg viewBox="0 0 200 42"></svg>'
    lo, hi = min(v), max(v)
    span = (hi - lo) or 1.0
    xs = [i * 200 / (len(v) - 1) for i in range(len(v))]
    ys = [38 - (x - lo) / span * 32 for x in v]          # 6px top/bottom padding
    line = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))
    area = f"0,42 {line} 200,42"
    gid = f"g{uid}"
    return (f'<svg viewBox="0 0 200 42" preserveAspectRatio="none" aria-hidden="true">'
            f'<defs><linearGradient id="{gid}" x1="0" y1="0" x2="0" y2="1">'
            f'<stop offset="0%" stop-color="{color}" stop-opacity=".38"/>'
            f'<stop offset="100%" stop-color="{color}" stop-opacity="0"/></linearGradient></defs>'
            f'<polygon points="{area}" fill="url(#{gid})"/>'
            f'<polyline points="{line}" fill="none" stroke="{color}" stroke-width="2" '
            f'stroke-linejoin="round" stroke-linecap="round" vector-effect="non-scaling-stroke"/>'
            f'<line x1="{xs[-1]:.1f}" y1="{ys[-1]:.1f}" x2="{xs[-1]:.1f}" y2="{ys[-1] + .01:.2f}" stroke="{color}" '
            f'stroke-width="7" stroke-linecap="round" vector-effect="non-scaling-stroke"/></svg>')


def delta_chip(delta, kind: str, good_when: str, suffix: str = "vs prior 4 wks") -> str:
    """kind: 'pp' (percentage points), 'rel' (relative %), 'x' (multiple). good_when: 'down' | 'up' | 'neutral'."""
    if delta is None or (isinstance(delta, float) and math.isnan(delta)):
        return '<div class="chip-row"><span class="chip flat">&ndash;</span><span class="chip-sub">not enough data</span></div>'
    arrow = "▲" if delta > 0 else ("▼" if delta < 0 else "■")
    txt = {"pp": f"{abs(delta):.1f} pp", "rel": f"{abs(delta) * 100:.1f}%", "x": f"{abs(delta):.2f}x"}[kind]
    small = abs(delta) < {"pp": 0.15, "rel": 0.005, "x": 0.03}[kind]
    if small or good_when == "neutral":
        tone = "flat"
    else:
        tone = "good" if ((delta < 0) == (good_when == "down")) else "bad"
    return f'<div class="chip-row"><span class="chip {tone}">{arrow} {txt}</span><span class="chip-sub">{suffix}</span></div>'


def kpi_card(label, value, unit, chip_html, spark_html, accent, icon, foot, tip) -> str:
    return (f'<div class="kpi" style="--accent:{accent}" title="{html.escape(tip, quote=True)}">'
            f'<div class="kpi-top"><span class="kpi-label">{html.escape(label)}</span><span class="kpi-ico">{icon}</span></div>'
            f'<div class="kpi-value">{value}<span class="kpi-unit">{unit}</span></div>'
            f'{chip_html}{spark_html}<div class="kpi-foot">{html.escape(foot)}</div></div>')


def build_kpi_html(df: pd.DataFrame, take_rate: float = C.TAKE_RATE) -> str:
    """Six headline cards for the current filter selection."""
    k, d, w = A.kpis(df, take_rate), A.kpi_deltas(df, 28, take_rate), A.weekly_series(df, take_rate)
    s = (lambda col: w[col].tolist() if len(w) else [])
    rev_n, rev_u = fmt_inr(k["revenue_at_risk"])
    lift = k["rain_lift"]
    cards = [
        kpi_card("Ride requests", fmt_int(k["rides"]), "", delta_chip(d.get("rides"), "rel", "neutral"),
                 sparkline(s("rides"), T.BLUE, "a"), T.BLUE, "⌁", "weekly volume",
                 "Number of ride requests in the current filter selection (synthetic data)."),
        kpi_card("Cancellation rate", f"{k['cancel_rate'] * 100:.1f}", "%", delta_chip(d.get("cancel_rate"), "pp", "down"),
                 sparkline(s("cancel_rate"), T.ORANGE, "b"), T.ORANGE, "✕", "rider + driver, any stage",
                 "Cancelled requests / all requests. Includes cancellations while still searching. Excludes no-driver-found."),
        kpi_card("Failed fulfilment", f"{k['failed_rate'] * 100:.1f}", "%", delta_chip(d.get("failed_rate"), "pp", "down"),
                 sparkline(s("failed_rate"), T.RED, "c"), T.RED, "!", "cancelled + no driver found",
                 "(Cancellations + no-driver-found) / requests: the share of requests that never became a trip."),
        kpi_card("Revenue at risk", f"₹{rev_n}", rev_u, delta_chip(d.get("revenue_at_risk"), "rel", "down"),
                 sparkline(s("revenue_at_risk"), T.AMBER, "d"), T.AMBER, "₹", f"platform share, {take_rate * 100:.0f}% assumed",
                 f"{take_rate * 100:.0f}% (assumed take rate) x quoted fare of cancelled + no-driver-found requests. Gross fare is not revenue."),
        kpi_card("Late cancellations", f"{k['late_share'] * 100:.0f}" if not math.isnan(k["late_share"]) else "-", "%",
                 delta_chip(d.get("late_share"), "pp", "down"),
                 sparkline(s("late_share"), T.PURPLE, "e"), T.PURPLE, "◷", "of cancels after driver en route",
                 "Share of cancellations that happen after the driver is already on the way or has arrived (wasted driver time)."),
        kpi_card("Rain risk multiple", f"{lift:.2f}" if not math.isnan(lift) else "-", "x",
                 delta_chip(d.get("rain_lift"), "x", "down"),
                 sparkline(s("pct_in_rain"), T.GREEN, "f"), T.GREEN, "☂", "line = share of requests in rain",
                 "Cancel rate of matched rides in rain >= 2.5 mm/h divided by the rate in dry or light rain. Descriptive, not causal."),
    ]
    return '<div class="kpi-grid">' + "".join(cards) + "</div>"

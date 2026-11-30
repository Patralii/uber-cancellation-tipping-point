"""Pure-pandas analytics (no Streamlit / Plotly imports) so everything here is unit-testable.

The definitions mirror sql/analysis.sql one-to-one; tests/test_sql_sqlite.py checks
that the two implementations return the same numbers.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ml import config as C

LATE_STAGES = ("en_route", "after_arrival")
RAIN_THRESHOLD = 2.5  # mm/hour: "meaningful rain" used in KPI + interaction charts


# ------------------------------------------------------------------ loading
def load_rides(path=C.DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    for c in ("request_ts", "assignment_ts", "cancel_ts", "completed_ts", "resolved_ts"):
        df[c] = pd.to_datetime(df[c])
    df["request_date"] = pd.to_datetime(df["request_date"])
    df["request_week"] = pd.to_datetime(df["request_week"])
    return df


_TEXT_COLS = {"ride_id", "rider_id", "driver_id", "pickup_zone", "drop_zone", "vehicle_type", "payment_type",
              "rain_category", "ride_status", "cancelled_by", "cancellation_stage"}
_TS_COLS = ["request_ts", "assignment_ts", "cancel_ts", "completed_ts", "resolved_ts", "request_date", "request_week"]


def coerce_types(df: pd.DataFrame) -> pd.DataFrame:
    """Make a frame from PostgreSQL (Decimal / date objects) look exactly like the CSV frame."""
    d = df.copy()
    for c in _TS_COLS:
        if c in d:
            d[c] = pd.to_datetime(d[c])
    for c in d.columns:
        if c not in _TEXT_COLS and c not in _TS_COLS:
            d[c] = pd.to_numeric(d[c], errors="coerce")
    return d


def failed_mask(df: pd.DataFrame) -> pd.Series:
    """Cancelled OR no-driver-found = the request did not become a trip."""
    return (df.is_cancelled == 1) | (df.ride_status == "no_driver_found")


# ------------------------------------------------------------------ statistics
def wilson(k, n, z: float = 1.96):
    """Wilson score interval for a proportion k/n (vectorised). Same formula as sql wilson_lo/hi."""
    k = np.asarray(k, dtype=float)
    n = np.asarray(n, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = k / n
        denom = 1 + z * z / n
        centre = (p + z * z / (2 * n)) / denom
        half = z * np.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return centre - half, centre + half


def rate_table(df: pd.DataFrame, by, target: str = "is_cancelled", min_n: int = 0) -> pd.DataFrame:
    """n, events, rate and 95% Wilson CI per group."""
    g = df.groupby(by, observed=True)[target].agg(n="size", k="sum").reset_index()
    g = g[g.n >= min_n].copy()
    g["rate"] = g.k / g.n
    g["lo"], g["hi"] = wilson(g.k, g.n)
    return g


# ------------------------------------------------------------------ economics
def revenue_at_risk(df: pd.DataFrame, take_rate: float = C.TAKE_RATE) -> dict:
    f = df[failed_mask(df)]
    gross = float(f.fare_quoted_assigned_inr.sum())
    return {"failed_requests": int(len(f)), "gross_fare_inr": gross, "platform_revenue_inr": gross * take_rate}


# ------------------------------------------------------------------ KPIs
def _rain_lift(df: pd.DataFrame):
    m = df[df.is_matched == 1]
    wet, dry = m[m.rain_mm_hr >= RAIN_THRESHOLD], m[m.rain_mm_hr < RAIN_THRESHOLD]
    if len(wet) < 30 or len(dry) < 30 or dry.is_cancelled.mean() == 0:
        return np.nan
    return wet.is_cancelled.mean() / dry.is_cancelled.mean()


def kpis(df: pd.DataFrame, take_rate: float = C.TAKE_RATE) -> dict:
    if len(df) == 0:
        return {k: np.nan for k in ("rides", "cancel_rate", "failed_rate", "revenue_at_risk", "late_share", "rain_lift")}
    canc = df[df.is_cancelled == 1]
    return {
        "rides": len(df),
        "cancel_rate": df.is_cancelled.mean(),
        "failed_rate": failed_mask(df).mean(),
        "revenue_at_risk": revenue_at_risk(df, take_rate)["platform_revenue_inr"],
        "late_share": (canc.cancellation_stage.isin(LATE_STAGES).mean() if len(canc) else np.nan),
        "rain_lift": _rain_lift(df),
    }


def kpi_deltas(df: pd.DataFrame, window_days: int = 28, take_rate: float = C.TAKE_RATE) -> dict:
    """Last `window_days` of the selection vs the `window_days` before it. Returns {} if not enough data."""
    if len(df) == 0:
        return {}
    end = df.request_ts.max()
    cut1, cut0 = end - pd.Timedelta(days=window_days), end - pd.Timedelta(days=2 * window_days)
    cur, prev = df[df.request_ts > cut1], df[(df.request_ts > cut0) & (df.request_ts <= cut1)]
    if len(cur) < 200 or len(prev) < 200:
        return {}
    a, b = kpis(cur, take_rate), kpis(prev, take_rate)
    out = {}
    for k in ("rides", "revenue_at_risk"):
        out[k] = (a[k] / b[k] - 1) if b[k] else np.nan            # relative change
    for k in ("cancel_rate", "failed_rate", "late_share"):
        out[k] = (a[k] - b[k]) * 100                              # percentage-point change
    out["rain_lift"] = a["rain_lift"] - b["rain_lift"]            # absolute change in the multiple
    return out


def weekly_series(df: pd.DataFrame, take_rate: float = C.TAKE_RATE) -> pd.DataFrame:
    """One row per week for sparklines / trend. Drops stub weeks at the edges of the window."""
    if len(df) == 0:
        return pd.DataFrame()
    rows = []
    for wk, g in df.groupby("request_week"):
        canc = g[g.is_cancelled == 1]
        rows.append({
            "week": wk, "rides": len(g), "cancel_rate": g.is_cancelled.mean(),
            "failed_rate": failed_mask(g).mean(),
            "revenue_at_risk": revenue_at_risk(g, take_rate)["platform_revenue_inr"],
            "late_share": canc.cancellation_stage.isin(LATE_STAGES).mean() if len(canc) else np.nan,
            "pct_in_rain": (g.rain_mm_hr >= RAIN_THRESHOLD).mean(),
        })
    w = pd.DataFrame(rows).sort_values("week")
    return w[w.rides >= 0.4 * w.rides.median()].reset_index(drop=True)


# ------------------------------------------------------------------ the tipping point
def eta_drift_bin(x: pd.Series) -> pd.Series:
    """1-minute bins, tails pooled at -2 and 20 (identical to the CASE expression in analysis.sql)."""
    return np.floor(x).clip(-2, 20)


def _ll(k, n):
    k, n = np.asarray(k, float), np.asarray(n, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        a = np.where(k > 0, k * np.log(k / n), 0.0)
        b = np.where(n - k > 0, (n - k) * np.log((n - k) / n), 0.0)
    return np.where(n == 0, 0.0, a + b)


def changepoint(matched: pd.DataFrame, col: str = "eta_drift_min", min_side: int = 500, top: int = 5) -> pd.DataFrame:
    """Best single cut-off on `col` by binomial log-likelihood gain (see q07 in analysis.sql)."""
    m = matched.dropna(subset=[col])
    bins = m.assign(b=eta_drift_bin(m[col])).groupby("b").is_cancelled.agg(n="size", k="sum").sort_index()
    bins["n_left"], bins["k_left"] = bins.n.cumsum(), bins.k.cumsum()
    n_all, k_all = bins.n.sum(), bins.k.sum()
    bins["n_right"], bins["k_right"] = n_all - bins.n_left, k_all - bins.k_left
    s = bins[(bins.n_left >= min_side) & (bins.n_right >= min_side)].copy()
    if s.empty:
        return pd.DataFrame()
    s["ll_gain"] = _ll(s.k_left, s.n_left) + _ll(s.k_right, s.n_right) - _ll(k_all, n_all)
    s["tipping_point_min"] = s.index + 1
    s["rate_below"], s["rate_at_or_above"] = s.k_left / s.n_left, s.k_right / s.n_right
    s["rate_ratio"] = s.rate_at_or_above / s.rate_below
    s["lr_statistic"] = 2 * s.ll_gain
    return s.sort_values("ll_gain", ascending=False).head(top).reset_index(drop=True)


# ------------------------------------------------------------------ explore helpers
def add_bands(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["eta_band"] = pd.cut(d.eta_drift_min, [-100, 3, 6, 1000], right=False, labels=["< 3 min", "3-6 min", ">= 6 min"])
    d["shock_band"] = pd.cut(d.surge_shock_pct, [-100, 5, 15, 1000], right=False, labels=["< 5%", "5-15%", ">= 15%"])
    d["deadhead_band"] = pd.cut(d.deadhead_ratio, [-1, 0.25, 0.5, 1.0, 1000], right=False,
                                labels=["< 0.25", "0.25-0.5", "0.5-1.0", ">= 1.0"])
    d["rain_band"] = np.where(d.rain_mm_hr >= RAIN_THRESHOLD, "Rain >= 2.5 mm/h", "Dry / light")
    return d


def hour_dow_matrix(df: pd.DataFrame, min_n: int = 20) -> pd.DataFrame:
    g = df.groupby(["request_dow", "request_hour"]).is_cancelled.agg(n="size", rate="mean").reset_index()
    g.loc[g.n < min_n, "rate"] = np.nan
    return g.pivot(index="request_dow", columns="request_hour", values="rate")


def zone_summary(df: pd.DataFrame, take_rate: float = C.TAKE_RATE) -> pd.DataFrame:
    """Zone table used by Overview: rate, CI, failed rate and platform revenue at risk."""
    t = rate_table(df, "pickup_zone")
    f = df[failed_mask(df)].groupby("pickup_zone").fare_quoted_assigned_inr.sum().rename("gross_at_risk")
    t = t.merge(f, on="pickup_zone", how="left").fillna({"gross_at_risk": 0})
    t["revenue_at_risk"] = t.gross_at_risk * take_rate
    fr = df.assign(_failed=failed_mask(df)).groupby("pickup_zone")["_failed"].mean()
    t["failed_rate"] = fr.reindex(t.pickup_zone).values
    return t.sort_values("rate", ascending=False).reset_index(drop=True)

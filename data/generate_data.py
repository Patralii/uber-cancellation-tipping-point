"""Generate the canonical SYNTHETIC Bengaluru ride dataset  ->  data/rides.csv

THIS IS NOT REAL UBER DATA. Every row is simulated. The simulator encodes
plausible *mechanisms* (traffic, monsoon rain, surge, driver deadhead) so that
SQL, modelling and the dashboard can be practised on something that behaves
like a ride-hailing marketplace. Coefficients below are invented assumptions,
not estimates from any real platform.

Run:  python data/generate_data.py            (about 10 seconds, deterministic)

Design notes (why the data is not trivially predictable)
  * Outcomes come from a logistic model with substantial unobserved noise,
    rider/driver "propensities" and several interacting drivers.
  * Rider/driver history is computed AFTER the fact with a strict point-in-time
    rule: a past ride only counts if it was *resolved* before the current request.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ml import config as C  # noqa: E402

SEED = 42
START, END = pd.Timestamp("2025-06-01"), pd.Timestamp("2025-11-30")
NDF_TIMEOUT_SEC = 180  # a search with no driver ends after 3 minutes (project assumption)

# zone, lat, lon, congestion, supply_tightness, waterlogging, demand_weight, evening_tilt, is_airport
ZONE_ROWS = [
    ("ORR-Bellandur",      12.9260, 77.6762, 0.88, 0.60, 0.95, 1.35,  0.8, 0),
    ("Silk Board",         12.9177, 77.6233, 0.97, 0.65, 0.75, 1.00,  0.2, 0),
    ("Whitefield",         12.9698, 77.7500, 0.72, 0.70, 0.45, 0.95,  0.7, 0),
    ("Kempegowda Airport", 13.1986, 77.7066, 0.40, 0.85, 0.20, 0.45, -0.1, 1),
    ("Koramangala",        12.9352, 77.6245, 0.82, 0.55, 0.55, 1.25,  0.3, 0),
    ("Indiranagar",        12.9784, 77.6408, 0.78, 0.50, 0.45, 1.10, -0.1, 0),
    ("Electronic City",    12.8452, 77.6602, 0.62, 0.60, 0.35, 0.90,  0.6, 0),
    ("HSR Layout",         12.9116, 77.6389, 0.72, 0.55, 0.55, 1.00, -0.3, 0),
    ("Majestic",           12.9767, 77.5713, 0.92, 0.45, 0.50, 0.95,  0.0, 0),
    ("Jayanagar",          12.9250, 77.5938, 0.66, 0.45, 0.40, 0.85, -0.3, 0),
]
ZONES = pd.DataFrame(ZONE_ROWS, columns=["zone", "lat", "lon", "cong", "tight", "waterlog",
                                         "demand_w", "eve_tilt", "is_airport"])
ZIDX = {z: i for i, z in enumerate(ZONES.zone)}

# weekday request intensity by hour (relative), IST
HOUR_W = np.array([.6, .4, .3, .3, .5, 1.0, 1.8, 3.2, 5.0, 5.5, 4.2, 3.4, 3.4, 3.4, 3.2, 3.4,
                   4.0, 5.4, 6.4, 6.2, 5.0, 3.8, 2.4, 1.3])
VEHICLES = ["Auto", "Go", "Moto", "Premier", "XL"]
VEH_P = [0.30, 0.30, 0.18, 0.14, 0.08]
PAYMENTS = ["UPI", "Cash", "Card", "Wallet"]
PAY_P = [0.50, 0.22, 0.18, 0.10]
FARE = C.FARE_CARD  # fare = base + per_km * km + per_min * min (see ml/config.py)
MONTH_WET_P = {6: .45, 7: .50, 8: .50, 9: .60, 10: .55, 11: .25}


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def solve_intercept(logit_wo, target, lo=-14.0, hi=8.0):
    """Bisection: intercept so that mean(sigmoid(logit_wo + b)) == target."""
    for _ in range(60):
        mid = (lo + hi) / 2
        if sigmoid(logit_wo + mid).mean() > target:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def haversine_km(lat1, lon1, lat2, lon2):
    p = np.pi / 180
    a = (np.sin((lat2 - lat1) * p / 2) ** 2
         + np.cos(lat1 * p) * np.cos(lat2 * p) * np.sin((lon2 - lon1) * p / 2) ** 2)
    return 12742 * np.arcsin(np.sqrt(a))


def rain_category(r):
    # project-defined bins (mm per hour)
    return np.select([r < 0.1, r < 2.5, r < 7.5], ["none", "light", "moderate"], "heavy")


def point_in_time_counts(df, key, event_mask, count_mask):
    """For every ride: number of PRIOR rides for `key` and how many of them had
    `event_mask`, counting only rides RESOLVED strictly before this request.
    `count_mask` restricts which rides count as history at all (e.g. matched rides)."""
    hist = df.loc[count_mask, [key, "resolved_ts"]].copy()
    hist["ev"] = event_mask[count_mask].astype(int).values
    hist["resolved_ts"] = hist["resolved_ts"].astype("datetime64[ns]")
    hist = hist.sort_values("resolved_ts")
    g = hist.groupby(key)
    hist["cum_n"] = g.cumcount() + 1
    hist["cum_ev"] = g["ev"].cumsum()
    q = df.loc[count_mask, [key, "request_ts"]].reset_index()
    q["request_ts"] = q["request_ts"].astype("datetime64[ns]")
    q = q.sort_values("request_ts")
    m = pd.merge_asof(q, hist[[key, "resolved_ts", "cum_n", "cum_ev"]],
                      left_on="request_ts", right_on="resolved_ts", by=key,
                      direction="backward", allow_exact_matches=False)
    m = m.set_index("index")
    n = pd.Series(0, index=df.index, dtype="float64")
    e = pd.Series(0, index=df.index, dtype="float64")
    n.loc[m.index] = m["cum_n"].fillna(0).values
    e.loc[m.index] = m["cum_ev"].fillna(0).values
    return n.astype(int), e.astype(int)


def generate(n_rides: int = 60_000, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = n_rides
    nz = len(ZONES)

    # ------------------------------------------------------------ when
    days = pd.date_range(START, END, freq="D")
    nd = len(days)
    month = days.month.values
    wet = rng.random(nd) < np.array([MONTH_WET_P[m] for m in month])
    storm_start = rng.choice(np.arange(13, 23), nd, p=np.array([1, 1, 2, 3, 4, 4, 4, 3, 2, 1], float) / 25)
    storm_dur = rng.integers(1, 6, nd)
    storm_peak = np.clip(rng.gamma(2.0, 3.0, nd), 1, 30)
    day_w = (1 + 0.15 * wet) * np.where(days.dayofweek >= 5, 0.92, 1.0)
    day_idx = rng.choice(nd, n, p=day_w / day_w.sum())
    weekend_day = (days.dayofweek.values >= 5)
    hour = np.empty(n, int)
    for wk in (False, True):
        m = weekend_day[day_idx] == wk
        prof = HOUR_W if not wk else 0.5 * HOUR_W + 0.5 * HOUR_W.mean()
        hour[m] = rng.choice(24, m.sum(), p=prof / prof.sum())
    sec = rng.integers(0, 3600, n)
    request_ts = (days[day_idx] + pd.to_timedelta(hour, unit="h") + pd.to_timedelta(sec, unit="s"))
    order = np.argsort(request_ts.values, kind="stable")
    day_idx, hour, sec = day_idx[order], hour[order], sec[order]
    request_ts = request_ts[order]
    is_weekend = weekend_day[day_idx].astype(int)
    traffic = HOUR_W / HOUR_W.max()
    traffic_norm = np.where(is_weekend == 1, 0.5 * traffic[hour] + 0.5 * traffic.mean(), traffic[hour])

    # ------------------------------------------------------------ where
    ev = ((hour >= 17) & (hour <= 21)).astype(float)
    mo = ((hour >= 7) & (hour <= 10)).astype(float)
    pz = np.empty(n, int)
    for h in range(24):
        m = hour == h
        if not m.any():
            continue
        w = ZONES.demand_w.values * np.clip(1 + ZONES.eve_tilt.values * (1.0 if 17 <= h <= 21 else 0.0)
                                            - ZONES.eve_tilt.values * (1.0 if 7 <= h <= 10 else 0.0), 0.2, None)
        if h <= 4:
            w = w * np.where(ZONES.is_airport.values == 1, 2.5, 1.0)
        pz[m] = rng.choice(nz, m.sum(), p=w / w.sum())
    lat, lon = ZONES.lat.values, ZONES.lon.values
    road = haversine_km(lat[:, None], lon[:, None], lat[None, :], lon[None, :]) * 1.35
    airport = ZONES.is_airport.values == 1
    dz = np.empty(n, int)
    trip_km = np.empty(n)
    for z in range(nz):
        m = pz == z
        if not m.any():
            continue
        w = ZONES.demand_w.values / (road[z] + 6.0)
        w = w * np.where(airport | airport[z], 6.0, 1.0)
        w[z] = ZONES.demand_w.values[z] / 6.0 * 0.5  # some within-zone hops
        dz[m] = rng.choice(nz, m.sum(), p=w / w.sum())
    same = dz == pz
    trip_km = np.where(same, rng.lognormal(np.log(2.8), 0.45, n),
                       road[pz, dz] * rng.uniform(0.9, 1.15, n))
    trip_km = np.clip(trip_km, 1.5, None)
    airport_trip = airport[pz] | airport[dz]

    # ------------------------------------------------------------ rain (monsoon)
    d = day_idx
    in_storm = wet[d] & (hour >= storm_start[d]) & (hour < storm_start[d] + storm_dur[d])
    drizzle = wet[d] & ~in_storm & (rng.random(n) < 0.35)
    rain = np.where(in_storm, storm_peak[d] * rng.uniform(0.4, 1.2, n),
                    np.where(drizzle, rng.uniform(0.1, 1.5, n), 0.0))
    rain = rain * (0.8 + 0.4 * ZONES.waterlog.values[pz]) * rng.uniform(0.85, 1.15, n)
    rain = np.round(np.clip(rain, 0, 40), 1)
    rain_c = np.minimum(rain, 10.0)

    # ------------------------------------------------------------ vehicle / payment
    veh = rng.choice(VEHICLES, n, p=VEH_P)
    veh = np.where(airport_trip & np.isin(veh, ["Auto", "Moto"]) & (trip_km > 25), "Go", veh)
    pay = rng.choice(PAYMENTS, n, p=PAY_P)
    is_auto, is_moto = (veh == "Auto"), (veh == "Moto")
    is_cash = (pay == "Cash")

    # ------------------------------------------------------------ marketplace state
    tight = ZONES.tight.values[pz]
    cong_t = np.clip(ZONES.cong.values[pz] * (0.40 + 0.60 * traffic_norm) + 0.02 * rain_c, 0, 1)
    pressure = np.clip(0.28 * traffic_norm + 0.45 * tight + 0.05 * rain_c + rng.normal(0, 0.07, n), 0, 1.5)
    speed = np.where(airport_trip, 38.0, 30.0) * (1 - 0.55 * cong_t) * (1 - 0.015 * rain_c)
    speed = np.clip(speed, 8, None)
    pick_speed = np.clip(30.0 * (1 - 0.55 * cong_t) * (1 - 0.015 * rain_c), 8, None)
    trip_min = trip_km / speed * 60 + 3

    surge_req = np.round(np.clip(1 + 1.7 * np.maximum(pressure - 0.48, 0), 1.0, 2.0), 1)
    shock = (rng.normal(0.01, 0.07, n) + 0.9 * np.maximum(pressure - 0.5, 0) * rng.exponential(1, n)
             + 0.022 * rain_c * rng.exponential(1, n))
    surge_asg = np.round(np.clip(surge_req + shock, 1.0, 2.0), 1)  # MVAG 2025 cap: 2x base
    shock_pct = np.round((surge_asg / surge_req - 1) * 100, 1)

    base, pkm, pmin = (np.array([FARE[v][i] for v in veh]) for i in range(3))
    fare0 = base + pkm * trip_km + pmin * trip_min
    fare_req = np.round(fare0 * surge_req)
    fare_asg = np.round(fare0 * surge_asg)

    wait_med = 20 + 90 * np.clip(0.5 * tight + 0.5 * pressure, 0, 1.2)
    wait = np.clip(rng.lognormal(np.log(wait_med), 0.55), 5, NDF_TIMEOUT_SEC - 5)

    # ------------------------------------------------------------ stage 1: no driver found
    night = (hour <= 4).astype(float)
    ndf_logit = (2.0 * (tight - 0.5) + 1.2 * (pressure - 0.5) + 0.04 * rain_c + 0.25 * night
                 + 0.2 * is_auto + 0.1 * is_moto)
    p_ndf = sigmoid(ndf_logit + solve_intercept(ndf_logit, 0.05))
    is_ndf = rng.random(n) < p_ndf
    # ------------------------------------------------------------ stage 2: rider cancels while searching
    srch_logit = 1.6 * (surge_req - 1) + 0.7 * np.log(wait / 45)
    p_srch = sigmoid(srch_logit + solve_intercept(srch_logit[~is_ndf], 0.04))
    is_srch_cancel = (~is_ndf) & (rng.random(n) < p_srch)
    matched = ~(is_ndf | is_srch_cancel)

    # ------------------------------------------------------------ people
    n_riders, n_drivers = 14_000, 2_600
    r_w = rng.lognormal(0, 1.0, n_riders)
    rider_u = rng.normal(0, 0.70, n_riders) + 1.2 * (rng.random(n_riders) < 0.08)
    rider = rng.choice(n_riders, n, p=r_w / r_w.sum())
    drv_home = rng.choice(nz, n_drivers, p=ZONES.demand_w.values / ZONES.demand_w.sum())
    d_w = rng.lognormal(0, 0.5, n_drivers)
    driver_u = rng.normal(0, 0.55, n_drivers) + 1.1 * (rng.random(n_drivers) < 0.06)
    driver = np.full(n, -1)
    for z in range(nz):
        m = np.where(matched & (pz == z))[0]
        if len(m) == 0:
            continue
        home = np.where(drv_home == z)[0]
        use_home = rng.random(len(m)) < 0.65
        ph = d_w[home] / d_w[home].sum()
        driver[m[use_home]] = rng.choice(home, use_home.sum(), p=ph)
        driver[m[~use_home]] = rng.choice(n_drivers, (~use_home).sum(), p=d_w / d_w.sum())

    # ------------------------------------------------------------ driver friction at assignment
    mean_km = 0.8 + 2.4 * tight * (0.7 + 0.6 * pressure)
    pickup_km = np.clip(mean_km * rng.lognormal(-0.15, 0.55, n), 0.2, 15.0)
    deadhead = pickup_km / trip_km
    eta_init = np.clip(2.0 + mean_km / pick_speed * 60 + rng.normal(0, 0.8, n), 2, 30)
    eta_asg = np.clip(1.5 + pickup_km / pick_speed * 60 * (1 + 0.5 * cong_t * rng.uniform(0, 2, n))
                      + 0.1 * rain_c + rng.normal(0, 1.0, n), 2, 60)
    eta_drift = eta_asg - eta_init
    dcl = np.clip(eta_drift, -5, 30)
    sc = np.clip(shock_pct, -20, 60)

    # ------------------------------------------------------------ stage 3: cancellation after assignment
    f_eta = 0.045 * dcl + 0.85 * sigmoid((eta_drift - 6) / 1.1)           # ETA drift (non-linear)
    f_surge = 0.018 * sc + 0.45 * sigmoid((shock_pct - 15) / 5)           # surge shock
    f_dead = 0.9 * np.log1p(deadhead) + 0.06 * pickup_km                  # driver deadhead friction
    f_rain = 0.05 * rain_c                                                # monsoon, direct effect
    f_inter = (0.035 * dcl * np.minimum(rain, 8) / 4                      # rain amplifies ETA drift
               + 0.012 * np.clip(sc, 0, 60) * (rain >= 2.5)               # ...and surge shock
               + 0.35 * airport[pz] * np.log1p(deadhead))                 # airport deadhead
    f_veh = np.select([is_auto, is_moto, veh == "Premier", veh == "XL"], [0.45, 0.10, -0.35, -0.15], 0.0)
    f_pay = np.select([is_cash, pay == "Card", pay == "Wallet"], [0.20, -0.15, -0.05], 0.0)
    f_time = 0.15 * ev + 0.20 * (hour >= 22) + 0.20 * (hour <= 4)
    zone_eff = np.array([0.10, 0.10, 0.0, 0.05, 0.0, 0.0, 0.0, 0.0, 0.05, -0.05])[pz]
    f_air_drop = 0.5 * airport[dz]                                        # long, empty-return airport drops
    cl = (f_eta + f_surge + f_dead + f_rain + f_inter + f_veh + f_pay + f_time + zone_eff + f_air_drop
          + rider_u[rider] + np.where(driver >= 0, driver_u[np.maximum(driver, 0)], 0)
          + rng.normal(0, 0.6, n))
    b0 = solve_intercept(cl[matched], 0.19)
    cancel_m = matched & (rng.random(n) < sigmoid(cl + b0))

    p_drv = sigmoid(-0.3 + 0.9 * np.log1p(deadhead) + 0.35 * is_auto + 0.25 * is_cash
                    + 0.5 * np.where(driver >= 0, driver_u[np.maximum(driver, 0)], 0)
                    + 0.4 * airport[dz]
                    - 0.9 * sigmoid((eta_drift - 6) / 1.1) - 0.6 * sigmoid((shock_pct - 15) / 5))
    by_driver = cancel_m & (rng.random(n) < p_drv)
    by_rider = cancel_m & ~by_driver

    u = rng.random(n)
    stage = np.full(n, "", dtype=object)
    early_p = np.where(by_driver, 0.45, 0.30)
    route_p = np.where(by_driver, 0.35, 0.50)
    stage[cancel_m] = np.where(u < early_p, "early_post_assignment",
                               np.where(u < early_p + route_p, "en_route", "after_arrival"))[cancel_m]
    delay = np.full(n, np.nan)
    uu = rng.random(n)
    e = cancel_m & (stage == "early_post_assignment")
    r_ = cancel_m & (stage == "en_route")
    a = cancel_m & (stage == "after_arrival")
    delay[e] = 8 + uu[e] * 112
    delay[r_] = 120 + uu[r_] * np.maximum(30, eta_asg[r_] * 60 * 0.95 - 120)
    delay[a] = eta_asg[a] * 60 + 20 + uu[a] * 400

    # ------------------------------------------------------------ assemble outcome columns
    status = np.where(is_ndf, "no_driver_found", np.where(is_srch_cancel | cancel_m, "cancelled", "completed"))
    cancelled_by = np.where(is_srch_cancel | by_rider, "rider", np.where(by_driver, "driver", None))
    stage[is_srch_cancel] = "searching"
    stage_out = np.where(stage == "", None, stage)
    search_wait = np.where(is_ndf, NDF_TIMEOUT_SEC,
                           np.where(is_srch_cancel, np.round(np.minimum(wait, 170) * rng.uniform(0.3, 1.0, n)),
                                    np.round(wait)))
    rts = pd.DatetimeIndex(request_ts)
    assign_ts = rts + pd.to_timedelta(search_wait, unit="s")
    completed = status == "completed"
    done_ts = assign_ts + pd.to_timedelta(np.round(eta_asg * 60 + trip_min * 60), unit="s")
    cancel_ts = assign_ts + pd.to_timedelta(np.nan_to_num(np.round(delay)), unit="s")
    resolved = pd.Series(pd.NaT, index=range(n), dtype="datetime64[ns]")
    resolved[is_ndf] = (rts + pd.to_timedelta(NDF_TIMEOUT_SEC, unit="s"))[is_ndf]
    resolved[is_srch_cancel] = assign_ts[is_srch_cancel]
    resolved[cancel_m] = cancel_ts[cancel_m]
    resolved[completed] = done_ts[completed]

    nul = lambda arr, mask: pd.Series(np.where(mask, arr, np.nan))  # noqa: E731
    df = pd.DataFrame({
        "ride_id": [f"RD{i:06d}" for i in range(1, n + 1)],
        "request_ts": rts,
        "request_date": rts.normalize(),
        "request_week": (rts.normalize() - pd.to_timedelta(rts.dayofweek, unit="D")),
        "request_month": rts.month,
        "request_hour": hour,
        "request_dow": rts.dayofweek,
        "is_weekend": is_weekend,
        "rider_id": [f"R{r:05d}" for r in rider],
        "driver_id": [f"D{x:04d}" if x >= 0 else None for x in driver],
        "pickup_zone": ZONES.zone.values[pz],
        "drop_zone": ZONES.zone.values[dz],
        "vehicle_type": veh,
        "payment_type": pay,
        "trip_distance_km": np.round(trip_km, 2),
        "pickup_distance_km": nul(np.round(pickup_km, 2), matched).values,
        "deadhead_ratio": nul(np.round(deadhead, 3), matched).values,
        "rain_mm_hr": rain,
        "rain_category": rain_category(rain),
        "eta_initial_min": np.round(eta_init, 1),
        "eta_assigned_min": nul(np.round(eta_asg, 1), matched).values,
        "eta_drift_min": nul(np.round(eta_asg - eta_init, 1), matched).values,
        "surge_request": surge_req,
        "surge_assigned": surge_asg,
        "surge_shock_pct": shock_pct,
        "fare_quoted_request_inr": fare_req,
        "fare_quoted_assigned_inr": fare_asg,
        "search_wait_sec": search_wait.astype(int),
        "assignment_ts": pd.Series(assign_ts).where(pd.Series(matched)),
        "cancel_ts": pd.Series(np.where(is_srch_cancel, assign_ts, cancel_ts)).where(pd.Series(is_srch_cancel | cancel_m)),
        "completed_ts": pd.Series(done_ts).where(pd.Series(completed)),
        "resolved_ts": resolved,
        "cancel_delay_sec": nul(np.round(delay), cancel_m).values,
        "ride_status": status,
        "cancelled_by": cancelled_by,
        "cancellation_stage": stage_out,
        "fare_final_inr": nul(np.round(fare_asg * rng.normal(1.0, 0.05, n)), completed).values,
    })
    # searching-stage cancels: cancel_ts is request + wait; the assignment never happened
    df["is_cancelled"] = (df.ride_status == "cancelled").astype(int)
    df["is_matched"] = matched.astype(int)

    # ------------------------------------------------------------ point-in-time history
    all_mask = pd.Series(True, index=df.index)
    rn, rc = point_in_time_counts(df, "rider_id", (df.cancelled_by == "rider"), all_mask)
    mm = df.is_matched == 1
    dn, dc = point_in_time_counts(df, "driver_id", (df.cancelled_by == "driver"), mm)
    df["rider_prior_rides"], df["rider_prior_cancels"] = rn, rc
    df["rider_prior_cancel_rate_smoothed"] = np.round(
        C.smoothed_rate(rc, rn, C.RIDER_PRIOR_RATE, C.RIDER_PRIOR_K), 4)
    df["driver_prior_assigned"] = dn.where(mm)
    df["driver_prior_cancels"] = dc.where(mm)
    df["driver_prior_cancel_rate_smoothed"] = pd.Series(
        np.round(C.smoothed_rate(dc.values, dn.values, C.DRIVER_PRIOR_RATE, C.DRIVER_PRIOR_K), 4),
        index=df.index).where(mm)

    for c in ("request_date", "request_week"):
        df[c] = df[c].dt.strftime("%Y-%m-%d")
    for c in ("request_ts", "assignment_ts", "cancel_ts", "completed_ts", "resolved_ts"):
        df[c] = pd.to_datetime(df[c]).dt.strftime("%Y-%m-%d %H:%M:%S")
    for c in ("driver_prior_assigned", "driver_prior_cancels"):
        df[c] = df[c].astype("Int64")
    for c in ("cancel_delay_sec", "fare_final_inr"):
        df[c] = df[c].round().astype("Int64")
    return df


def summarise(df: pd.DataFrame) -> None:
    m = df[df.is_matched == 1]
    print(f"rows={len(df):,}  {df.request_ts.min()} -> {df.request_ts.max()}")
    print(df.ride_status.value_counts(normalize=True).round(4).to_dict())
    print(f"cancel rate (all requests)={df.is_cancelled.mean():.3f}  matched cancel rate={m.is_cancelled.mean():.3f}")
    print("cancelled_by:", df.cancelled_by.value_counts(dropna=True).to_dict())
    print("stage:", df.cancellation_stage.value_counts().to_dict())
    print(m[["eta_drift_min", "surge_shock_pct", "deadhead_ratio", "pickup_distance_km", "rain_mm_hr"]]
          .describe(percentiles=[.5, .9, .99]).round(2).T.to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rides", type=int, default=60_000)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--out", default=str(C.DATA_PATH))
    a = ap.parse_args()
    data = generate(a.rides, a.seed)
    data.to_csv(a.out, index=False)
    summarise(data)
    print("wrote", a.out)

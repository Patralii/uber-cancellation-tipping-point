"""Automated leakage and validity checks.   python -m ml.leakage_checks

Each check returns (name, passed, detail). tests/test_ml.py asserts that all pass."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline

from ml import config as C
from ml.features import calibration_split, chronological_split, load_frame, make_preprocessor, matched_only


def check_feature_list():
    bad = sorted(set(C.FEATURES) & set(C.EXCLUDED_FIELDS))
    ids = [c for c in C.FEATURES if c.endswith("_id")]
    return [("no excluded/post-outcome field is a model input", not bad, f"overlap={bad}"),
            ("no identifier column is a model input", not ids, f"ids={ids}")]


def check_every_column_classified(df):
    derived = {"hour_sin", "hour_cos"}
    unknown = sorted(set(df.columns) - set(C.FEATURES) - set(C.EXCLUDED_FIELDS) - derived)
    return [("every dataset column is explicitly a feature or an excluded field", not unknown, f"unclassified={unknown}")]


def check_chronology(df):
    m = matched_only(df)
    train, test = chronological_split(m)
    fit, cal = calibration_split(train)
    ok = train.request_ts.max() < test.request_ts.min() and fit.request_ts.max() <= cal.request_ts.min()
    return [("train < calibration < test in time", ok, f"fit_end={fit.request_ts.max()} cal=[{cal.request_ts.min()}..{cal.request_ts.max()}] test_start={test.request_ts.min()}")]


def check_point_in_time(df, n_sample=300, seed=0):
    """Brute force: recompute history from raw rows using only rides RESOLVED before the request."""
    rng = np.random.default_rng(seed)
    s = df[df.is_matched == 1].sample(n_sample, random_state=seed)
    bad = 0
    for _, r in s.iterrows():
        rp = df[(df.rider_id == r.rider_id) & (df.resolved_ts < r.request_ts)]
        dp = df[(df.driver_id == r.driver_id) & (df.resolved_ts < r.request_ts)]
        rc = (rp.cancelled_by == "rider").sum()
        dc = (dp.cancelled_by == "driver").sum()
        if not (len(rp) == r.rider_prior_rides and rc == r.rider_prior_cancels
                and len(dp) == r.driver_prior_assigned and dc == r.driver_prior_cancels):
            bad += 1
    return [(f"rider/driver history is point-in-time correct ({n_sample} rides re-derived)", bad == 0, f"mismatches={bad}")]


def check_no_future_in_history(df):
    first = df[df.rider_prior_rides == 0]
    ok = (first.rider_prior_cancel_rate_smoothed.round(4) == round(C.RIDER_PRIOR_RATE, 4)).all()
    return [("new riders start exactly at the fixed prior (no data-derived prior)", bool(ok), f"n_new_rider_rows={len(first)}")]


def check_shuffled_target(df, seeds=(0, 1, 2, 3, 4)):
    """Average over several shuffles: a single shuffled model can drift a few points from 0.5 purely by
    chance (random coefficients on strong features), so one draw is not a fair test."""
    m = matched_only(df)
    train, test = chronological_split(m)
    aucs = []
    for sd in seeds:
        y = train[C.TARGET].sample(frac=1, random_state=sd).values
        pipe = Pipeline([("pre", make_preprocessor()), ("clf", LogisticRegression(max_iter=2000))])
        pipe.fit(train[C.FEATURES], y)
        aucs.append(roc_auc_score(test[C.TARGET], pipe.predict_proba(test[C.FEATURES])[:, 1]))
    mean = float(np.mean(aucs))
    return [("models trained on SHUFFLED labels average ~0.5 AUC on test (5 shuffles)", 0.47 <= mean <= 0.53,
             f"mean_auc={mean:.3f} (range {min(aucs):.3f}-{max(aucs):.3f})")]


def check_no_single_feature_giveaway(df, limit=0.80):
    m = matched_only(df)
    worst = max(((abs(roc_auc_score(m[C.TARGET], m[c].fillna(m[c].median())) - 0.5) + 0.5, c) for c in C.NUMERIC_FEATURES))
    return [(f"no single numeric feature has AUC > {limit} (no giveaway column)", worst[0] <= limit, f"max={worst[0]:.3f} ({worst[1]})")]


def check_preprocessing_fit_on_train(df):
    m = matched_only(df)
    train, _ = chronological_split(m)
    fit, _ = calibration_split(train)
    pre = make_preprocessor().fit(fit[C.FEATURES])
    scaler = pre.named_transformers_["num"].named_steps["scale"]
    j = C.NUMERIC_FEATURES.index("eta_drift_min")
    ok = np.isclose(scaler.mean_[j], fit["eta_drift_min"].mean(), atol=1e-6) and not np.isclose(scaler.mean_[j], m["eta_drift_min"].mean(), atol=1e-6)
    return [("scaler statistics come from training rows only", bool(ok), f"scaler_mean={scaler.mean_[j]:.4f}, all_rows_mean={m['eta_drift_min'].mean():.4f}")]


def run_all(df=None):
    df = load_frame() if df is None else df
    res = []
    for f in (check_feature_list,):
        res += f()
    for f in (check_every_column_classified, check_chronology, check_point_in_time, check_no_future_in_history,
              check_shuffled_target, check_no_single_feature_giveaway, check_preprocessing_fit_on_train):
        res += f(df)
    return res


if __name__ == "__main__":
    results = run_all()
    for name, ok, detail in results:
        print(("PASS " if ok else "FAIL ") + name + "  |  " + detail)
    raise SystemExit(0 if all(ok for _, ok, _ in results) else 1)

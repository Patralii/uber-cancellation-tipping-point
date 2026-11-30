"""Single source of truth for paths, business assumptions and feature lists.

Every number here that is an ASSUMPTION (not a measurement) is labelled as such,
and the same values are used by the data generator, the model training code and
the dashboard - so the project can never quietly disagree with itself.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "rides.csv"
ARTIFACT_DIR = ROOT / "artifacts"

# ---------------------------------------------------------------- economics
# ASSUMPTION (not a verified legal requirement). See CASE_STUDY.md section 6:
# the 2025 Motor Vehicle Aggregator Guidelines say an own-vehicle driver must
# receive at least 80% of the fare, which caps the aggregator's *retained share*
# at roughly 20% for that driver type. It is a ceiling, not Uber's actual take,
# and its applicability to Uber in Karnataka was NOT verified here.
TAKE_RATE = 0.20
# ASSUMPTIONS for the intervention scenario (all adjustable in the dashboard):
INTERVENTION_COST_INR = 2.0   # cost of one proactive nudge / re-dispatch check
ASSUMED_SAVE_RATE = 0.15      # share of flagged would-be cancellations an intervention rescues.
                              # NOT measured - this is what a switchback A/B test must estimate.

# ------------------------------------------------- point-in-time history priors
# Fixed constants (NOT computed from the data, so they cannot leak the future).
# New riders/drivers start at the prior; evidence pulls them away as history grows.
RIDER_PRIOR_RATE, RIDER_PRIOR_K = 0.14, 8      # rider-initiated cancels per prior request
DRIVER_PRIOR_RATE, DRIVER_PRIOR_K = 0.085, 15  # driver-initiated cancels per prior assigned ride

def smoothed_rate(prior_events, prior_n, prior_rate, k):
    """(events + k*prior) / (n + k). With n=0 it returns the prior."""
    return (prior_events + k * prior_rate) / (prior_n + k)

# ------------------------------------------------------------------ modelling
TEST_START = "2025-10-16"      # chronological split: everything before = training period
CALIBRATION_FRACTION = 0.15    # last 15% (by time) of the training period: calibration + threshold
RANDOM_STATE = 42
CV_SPLITS = 4                  # forward-chaining CV folds inside the training period

NUMERIC_FEATURES = [
    "trip_distance_km", "pickup_distance_km", "deadhead_ratio",
    "eta_initial_min", "eta_assigned_min", "eta_drift_min",
    "surge_request", "surge_assigned", "surge_shock_pct",
    "fare_quoted_assigned_inr", "rain_mm_hr",
    "hour_sin", "hour_cos", "is_weekend",
    "rider_prior_rides", "rider_prior_cancel_rate_smoothed",
    "driver_prior_assigned", "driver_prior_cancel_rate_smoothed",
]
CATEGORICAL_FEATURES = ["pickup_zone", "drop_zone", "vehicle_type", "payment_type"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "is_cancelled"

# Why each field is NOT a model input (shown in the case study and checked by tests)
EXCLUDED_FIELDS = {
    "ride_id": "identifier",
    "rider_id": "identifier - would let the model memorise individual riders",
    "driver_id": "identifier - would let the model memorise individual drivers",
    "request_ts": "raw timestamp; used only to order/split time. Hour/weekend are derived instead",
    "assignment_ts": "post-request event time",
    "cancel_ts": "known only after the outcome",
    "resolved_ts": "known only after the outcome",
    "completed_ts": "known only after the outcome",
    "cancel_delay_sec": "known only after the outcome",
    "cancellation_stage": "known only after the ride has progressed (outcome leakage)",
    "cancelled_by": "outcome",
    "ride_status": "outcome",
    "is_cancelled": "the target",
    "is_matched": "defines the modelling population (rides that reached driver assignment)",
    "search_wait_sec": "known only at/after assignment and partly outcome-linked",
    "fare_final_inr": "exists only for completed rides (outcome leakage)",
    "fare_quoted_request_inr": "redundant with surge_request x trip",
    "rider_prior_cancels": "redundant with the smoothed rate + prior ride count",
    "driver_prior_cancels": "redundant with the smoothed rate + prior ride count",
    "rain_category": "redundant with rain_mm_hr",
    "request_date": "time proxy", "request_week": "time proxy", "request_month": "time proxy",
    "request_hour": "replaced by hour_sin / hour_cos", "request_dow": "replaced by is_weekend",
}

# ------------------------------------------------------------------ fare card
# Illustrative synthetic rate card (rupees): base + per_km * km + per_min * min. NOT Uber's rate card.
FARE_CARD = {"Auto": (30, 15, 1.0), "Go": (50, 12, 1.6), "Moto": (25, 7.5, 0.5),
             "Premier": (70, 16, 2.0), "XL": (90, 20, 2.0)}

# Zone centroids (lat, lon) used only for the dashboard map. data/generate_data.py uses the same values
# (tests/test_data.py asserts they match).
ZONE_COORDS = {
    "ORR-Bellandur": (12.9260, 77.6762), "Silk Board": (12.9177, 77.6233), "Whitefield": (12.9698, 77.7500),
    "Kempegowda Airport": (13.1986, 77.7066), "Koramangala": (12.9352, 77.6245), "Indiranagar": (12.9784, 77.6408),
    "Electronic City": (12.8452, 77.6602), "HSR Layout": (12.9116, 77.6389), "Majestic": (12.9767, 77.5713),
    "Jayanagar": (12.9250, 77.5938),
}

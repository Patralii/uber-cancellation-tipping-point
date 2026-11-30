"""Feature preparation shared by training, evaluation, tests and the Predict page."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ml import config as C


def load_frame(path=C.DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    for c in ("request_ts", "assignment_ts", "cancel_ts", "completed_ts", "resolved_ts"):
        df[c] = pd.to_datetime(df[c])
    return add_features(df)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["hour_sin"] = np.sin(2 * np.pi * d["request_hour"] / 24)
    d["hour_cos"] = np.cos(2 * np.pi * d["request_hour"] / 24)
    return d


def matched_only(df: pd.DataFrame) -> pd.DataFrame:
    """Modelling population = rides that reached driver assignment (the prediction moment)."""
    return df[df.is_matched == 1].sort_values("request_ts").reset_index(drop=True)


def chronological_split(m: pd.DataFrame, test_start: str = C.TEST_START):
    ts = pd.Timestamp(test_start)
    return m[m.request_ts < ts].copy(), m[m.request_ts >= ts].copy()


def calibration_split(train: pd.DataFrame, frac: float = C.CALIBRATION_FRACTION):
    """Time-ordered: the LAST `frac` of the training period is held out for calibration/threshold."""
    train = train.sort_values("request_ts")
    cut = int(len(train) * (1 - frac))
    return train.iloc[:cut].copy(), train.iloc[cut:].copy()


def make_preprocessor() -> ColumnTransformer:
    """Imputation, scaling and one-hot encoding. Always fitted INSIDE a Pipeline on training rows only."""
    num = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    cat = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    return ColumnTransformer([("num", num, C.NUMERIC_FEATURES), ("cat", cat, C.CATEGORICAL_FEATURES)])


# ---------------------------------------------------------------- single-ride inference
def estimate_trip_min(trip_km: float) -> float:
    """Rough city trip time used only to quote a fare in the Predict form (~22 km/h average + 3 min)."""
    return trip_km / 22.0 * 60 + 3


def build_inference_row(i: dict) -> pd.DataFrame:
    """Turn raw form inputs into ONE model-ready row, deriving the same fields the dataset derives."""
    base, pkm, pmin = C.FARE_CARD[i["vehicle_type"]]
    fare = round((base + pkm * i["trip_distance_km"] + pmin * estimate_trip_min(i["trip_distance_km"])) * i["surge_assigned"])
    shock = round((i["surge_assigned"] / i["surge_request"] - 1) * 100, 1)
    row = {
        "trip_distance_km": i["trip_distance_km"], "pickup_distance_km": i["pickup_distance_km"],
        "deadhead_ratio": i["pickup_distance_km"] / max(i["trip_distance_km"], 0.1),
        "eta_initial_min": i["eta_initial_min"], "eta_assigned_min": i["eta_assigned_min"],
        "eta_drift_min": i["eta_assigned_min"] - i["eta_initial_min"],
        "surge_request": i["surge_request"], "surge_assigned": i["surge_assigned"], "surge_shock_pct": shock,
        "fare_quoted_assigned_inr": fare, "rain_mm_hr": i["rain_mm_hr"],
        "hour_sin": np.sin(2 * np.pi * i["hour"] / 24), "hour_cos": np.cos(2 * np.pi * i["hour"] / 24),
        "is_weekend": int(i["is_weekend"]),
        "rider_prior_rides": i["rider_prior_rides"],
        "rider_prior_cancel_rate_smoothed": C.smoothed_rate(i["rider_prior_cancels"], i["rider_prior_rides"],
                                                            C.RIDER_PRIOR_RATE, C.RIDER_PRIOR_K),
        "driver_prior_assigned": i["driver_prior_assigned"],
        "driver_prior_cancel_rate_smoothed": C.smoothed_rate(i["driver_prior_cancels"], i["driver_prior_assigned"],
                                                             C.DRIVER_PRIOR_RATE, C.DRIVER_PRIOR_K),
        "pickup_zone": i["pickup_zone"], "drop_zone": i["drop_zone"],
        "vehicle_type": i["vehicle_type"], "payment_type": i["payment_type"],
    }
    return pd.DataFrame([row])[C.FEATURES]

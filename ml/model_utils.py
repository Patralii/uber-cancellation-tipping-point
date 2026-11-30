"""Model definitions, calibration wrapper and model-agnostic explanation tools."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score

from ml import config as C

# Related columns are explained TOGETHER (e.g. ETA drift is made of three columns; changing one
# alone would create an impossible ride).
FEATURE_GROUPS = {
    "ETA drift": ["eta_initial_min", "eta_assigned_min", "eta_drift_min"],
    "Surge shock": ["surge_request", "surge_assigned", "surge_shock_pct"],
    "Driver deadhead": ["pickup_distance_km", "deadhead_ratio"],
    "Monsoon rain": ["rain_mm_hr"],
    "Rider history": ["rider_prior_rides", "rider_prior_cancel_rate_smoothed"],
    "Driver history": ["driver_prior_assigned", "driver_prior_cancel_rate_smoothed"],
    "Trip & fare": ["trip_distance_km", "fare_quoted_assigned_inr"],
    "Time of day": ["hour_sin", "hour_cos", "is_weekend"],
    "Zones": ["pickup_zone", "drop_zone"],
    "Vehicle type": ["vehicle_type"],
    "Payment type": ["payment_type"],
}


class CalibratedModel:
    """A fitted sklearn Pipeline + an isotonic calibrator fitted on a LATER time slice.

    predict_proba returns calibrated probabilities, so 0.30 really means ~30% of such rides cancel."""

    def __init__(self, pipeline, calibrator: IsotonicRegression):
        self.pipeline, self.calibrator = pipeline, calibrator

    def raw_proba(self, X) -> np.ndarray:
        return self.pipeline.predict_proba(X)[:, 1]

    def predict_proba(self, X) -> np.ndarray:
        p = self.calibrator.predict(self.raw_proba(X))
        return np.column_stack([1 - p, p])

    def proba(self, X) -> np.ndarray:
        return self.predict_proba(X)[:, 1]


def _xgboost_usable() -> bool:
    """True only if xgboost imports AND works inside an sklearn Pipeline/GridSearchCV on this machine
    (xgboost and scikit-learn occasionally disagree after upgrades). Checked with a tiny dummy fit."""
    try:
        from sklearn.base import clone
        from xgboost import XGBClassifier
        rng = np.random.default_rng(0)
        X, y = rng.normal(size=(60, 3)), rng.integers(0, 2, 60)
        clone(XGBClassifier(n_estimators=3, n_jobs=1)).fit(X, y).predict_proba(X)
        return True
    except Exception as e:  # noqa: BLE001
        print(f"[ml] XGBoost unavailable ({type(e).__name__}: {str(e)[:80]}); using scikit-learn HistGradientBoosting instead.")
        return False


def make_gbm(seed: int = C.RANDOM_STATE):
    """XGBoost when it is installed and working (requirements.txt installs it); otherwise scikit-learn's
    histogram gradient boosting, the same family of model. The backend used is recorded in the report."""
    if _xgboost_usable():
        from xgboost import XGBClassifier
        est = XGBClassifier(tree_method="hist", eval_metric="logloss", random_state=seed, n_jobs=1,
                            subsample=0.8, colsample_bytree=0.8, min_child_weight=10)
        grid = {"clf__max_depth": [3, 5], "clf__learning_rate": [0.05, 0.1], "clf__n_estimators": [200, 400]}
        return "xgboost", est, grid
    est = HistGradientBoostingClassifier(random_state=seed, early_stopping=False, min_samples_leaf=40)
    grid = {"clf__max_depth": [3, 5], "clf__learning_rate": [0.05, 0.1], "clf__max_iter": [200, 400]}
    return "hist_gradient_boosting", est, grid


def baseline_row(train: pd.DataFrame) -> dict:
    """A 'typical ride' (training medians / modes) used as the reference for explanations."""
    b = {c: float(train[c].median()) for c in C.NUMERIC_FEATURES}
    b.update({c: train[c].mode().iloc[0] for c in C.CATEGORICAL_FEATURES})
    return b


def group_contributions(model: CalibratedModel, row: pd.DataFrame, baseline: dict, groups=FEATURE_GROUPS) -> pd.DataFrame:
    """For ONE ride: replace each feature group by its typical value and see how the predicted risk moves.

    contribution > 0  ->  this group pushes the ride's risk UP relative to a typical ride.
    It is a one-at-a-time substitution (a simple what-if), not an additive decomposition like SHAP."""
    p0 = float(model.proba(row)[0])
    rows = []
    for g, cols in groups.items():
        alt = row.copy()
        for c in cols:
            alt[c] = baseline[c]
        rows.append({"group": g, "contribution": p0 - float(model.proba(alt)[0])})
    return pd.DataFrame(rows).sort_values("contribution", key=np.abs, ascending=False).reset_index(drop=True)


def grouped_permutation_importance(model: CalibratedModel, X: pd.DataFrame, y, groups=FEATURE_GROUPS,
                                   n_repeats: int = 5, seed: int = C.RANDOM_STATE) -> pd.DataFrame:
    """AUC lost when a feature GROUP is shuffled (all its columns together). Computed on held-out data."""
    rng = np.random.default_rng(seed)
    base = roc_auc_score(y, model.proba(X))
    out = []
    for g, cols in groups.items():
        drops = []
        for _ in range(n_repeats):
            Xp = X.copy()
            perm = rng.permutation(len(X))
            Xp[cols] = X[cols].iloc[perm].values
            drops.append(base - roc_auc_score(y, model.proba(Xp)))
        out.append({"group": g, "auc_drop": float(np.mean(drops)), "auc_drop_sd": float(np.std(drops))})
    return pd.DataFrame(out).sort_values("auc_drop", ascending=False).reset_index(drop=True)

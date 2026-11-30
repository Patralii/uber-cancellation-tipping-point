"""Train and tune Logistic Regression and gradient boosting (XGBoost if installed).

    python -m ml.train

Rules this script follows (and tests/test_ml.py verifies):
  * the TEST period (>= config.TEST_START) is never touched here - only evaluate.py reads it;
  * tuning uses forward-chaining (TimeSeriesSplit) folds INSIDE the training period;
  * imputation / scaling / encoding live inside the Pipeline, so they are fitted on training rows only;
  * calibration + the cost-based threshold use the LAST slice of the training period, which no model was fitted on.
"""
from __future__ import annotations

import json
import time

import joblib
import numpy as np
import sklearn
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline

from ml import config as C
from ml import economics
from ml.features import calibration_split, chronological_split, load_frame, make_preprocessor, matched_only
from ml.model_utils import CalibratedModel, baseline_row, make_gbm


def main(verbose: bool = True) -> dict:
    C.ARTIFACT_DIR.mkdir(exist_ok=True)
    m = matched_only(load_frame())
    train, _test_untouched = chronological_split(m)          # the test frame is NOT used below
    fit, cal = calibration_split(train)
    gbm_name, gbm_est, gbm_grid = make_gbm()
    specs = {
        "logistic_regression": (LogisticRegression(max_iter=3000), {"clf__C": [0.01, 0.1, 1, 10]}),
        "gradient_boosting": (gbm_est, gbm_grid),
    }
    report = {
        "split": {"train_start": str(train.request_ts.min()), "train_end": str(train.request_ts.max()),
                  "fit_rows": len(fit), "calibration_rows": len(cal), "test_start": C.TEST_START,
                  "test_rows_untouched_until_evaluate": len(_test_untouched)},
        "gbm_backend": gbm_name, "sklearn": sklearn.__version__, "models": {},
        "assumptions": {"take_rate": C.TAKE_RATE, "intervention_cost_inr": C.INTERVENTION_COST_INR,
                        "assumed_save_rate": C.ASSUMED_SAVE_RATE},
    }
    for name, (est, grid) in specs.items():
        t0 = time.time()
        pipe = Pipeline([("pre", make_preprocessor()), ("clf", est)])
        gs = GridSearchCV(pipe, grid, cv=TimeSeriesSplit(n_splits=C.CV_SPLITS), scoring="roc_auc", n_jobs=1, refit=True)
        gs.fit(fit[C.FEATURES], fit[C.TARGET])
        raw_cal = gs.predict_proba(cal[C.FEATURES])[:, 1]
        iso = IsotonicRegression(out_of_bounds="clip").fit(raw_cal, cal[C.TARGET])
        model = CalibratedModel(gs.best_estimator_, iso)
        p_cal = model.proba(cal[C.FEATURES])
        thr = economics.best_threshold(cal[C.TARGET].values, p_cal, cal.fare_quoted_assigned_inr.values)
        report["models"][name] = {
            "best_params": {k.replace("clf__", ""): v for k, v in gs.best_params_.items()},
            "cv_auc_mean": float(gs.best_score_),
            "cv_auc_sd": float(gs.cv_results_["std_test_score"][gs.best_index_]),
            "calibration_slice_auc": float(roc_auc_score(cal[C.TARGET], raw_cal)),
            "calibration_slice_brier_raw": float(brier_score_loss(cal[C.TARGET], raw_cal)),
            "calibration_slice_brier_calibrated": float(brier_score_loss(cal[C.TARGET], p_cal)),
            "cost_threshold": thr, "seconds": round(time.time() - t0, 1),
        }
        joblib.dump({"model": model, "name": name, "features": C.FEATURES, "threshold": thr,
                     "baseline": baseline_row(fit), "backend": gbm_name if name == "gradient_boosting" else "sklearn"},
                    C.ARTIFACT_DIR / f"bundle_{name}.joblib", compress=3)
        if verbose:
            print(name, json.dumps(report["models"][name], default=str))
    # Deployed model = better AUC on the calibration slice (never the test period).
    deployed = max(report["models"], key=lambda k: report["models"][k]["calibration_slice_auc"])
    report["deployed_model"] = deployed
    report["deployed_bundle"] = f"bundle_{deployed}.joblib"
    (C.ARTIFACT_DIR / "train_report.json").write_text(json.dumps(report, indent=2, default=str))
    if verbose:
        print("deployed:", deployed, "| gbm backend:", gbm_name)
    return report


if __name__ == "__main__":
    main()

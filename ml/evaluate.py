"""Final evaluation on the untouched chronological TEST period.

    python -m ml.evaluate

Writes artifacts/metrics.json (everything the dashboard's "Model & impact" tab shows) and
artifacts/test_predictions.csv (per-ride calibrated probabilities for the interactive cost scenario).
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix, f1_score,
                             log_loss, precision_score, recall_score, roc_auc_score, roc_curve,
                             precision_recall_curve)

from ml import config as C
from ml import economics
from ml.features import chronological_split, load_frame, matched_only
from ml.model_utils import grouped_permutation_importance


def bootstrap_ci(y, p, fn, n=300, seed=C.RANDOM_STATE):
    rng = np.random.default_rng(seed)
    idx = np.arange(len(y))
    vals = [fn(y[b], p[b]) for b in (rng.choice(idx, len(idx)) for _ in range(n))]
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def evaluate_model(bundle: dict, test: pd.DataFrame) -> dict:
    model, thr = bundle["model"], bundle["threshold"]
    X, y = test[C.FEATURES], test[C.TARGET].values
    p, p_raw = model.proba(X), model.raw_proba(X)
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    fpr, tpr, _ = roc_curve(y, p)
    keep = np.unique(np.linspace(0, len(fpr) - 1, 80).astype(int))
    prec, rec, _ = precision_recall_curve(y, p)
    keep_pr = np.unique(np.linspace(0, len(prec) - 1, 80).astype(int))
    fr_cal, mp_cal = calibration_curve(y, p, n_bins=10, strategy="quantile")
    fr_raw, mp_raw = calibration_curve(y, p_raw, n_bins=10, strategy="quantile")
    return {
        "roc_auc": float(roc_auc_score(y, p)), "roc_auc_ci95": bootstrap_ci(y, p, roc_auc_score),
        "pr_auc": float(average_precision_score(y, p)), "pr_auc_ci95": bootstrap_ci(y, p, average_precision_score),
        "brier": float(brier_score_loss(y, p)), "brier_raw_uncalibrated": float(brier_score_loss(y, p_raw)),
        "log_loss": float(log_loss(y, p)),
        "threshold": thr,
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred)), "f1": float(f1_score(y, pred)),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "at_0.5": {"precision": float(precision_score(y, p >= .5, zero_division=0)),
                   "recall": float(recall_score(y, p >= .5)), "f1": float(f1_score(y, p >= .5))},
        "roc_curve": {"fpr": fpr[keep].round(4).tolist(), "tpr": tpr[keep].round(4).tolist()},
        "pr_curve": {"precision": prec[keep_pr].round(4).tolist(), "recall": rec[keep_pr].round(4).tolist()},
        "calibration": {"mean_predicted": mp_cal.round(4).tolist(), "observed": fr_cal.round(4).tolist(),
                        "mean_predicted_raw": mp_raw.round(4).tolist(), "observed_raw": fr_raw.round(4).tolist()},
    }


def main(verbose: bool = True) -> dict:
    report = json.loads((C.ARTIFACT_DIR / "train_report.json").read_text())
    m = matched_only(load_frame())
    train, test = chronological_split(m)
    assert train.request_ts.max() < test.request_ts.min()
    out = {
        "test_period": {"start": str(test.request_ts.min()), "end": str(test.request_ts.max()),
                        "rides": len(test), "cancel_rate": float(test[C.TARGET].mean()),
                        "train_cancel_rate": float(train[C.TARGET].mean()),
                        "test_share_rain_ge_2_5": float((test.rain_mm_hr >= 2.5).mean()),
                        "train_share_rain_ge_2_5": float((train.rain_mm_hr >= 2.5).mean())},
        "deployed_model": report["deployed_model"], "gbm_backend": report["gbm_backend"],
        "assumptions": report["assumptions"], "models": {},
    }
    preds = test[["ride_id", "request_ts", "pickup_zone", "fare_quoted_assigned_inr", C.TARGET]].copy()
    for name in report["models"]:
        bundle = joblib.load(C.ARTIFACT_DIR / f"bundle_{name}.joblib")
        out["models"][name] = evaluate_model(bundle, test)
        preds[f"p_{name}"] = bundle["model"].proba(test[C.FEATURES]).round(5)
        if name == report["deployed_model"]:
            imp = grouped_permutation_importance(bundle["model"], test[C.FEATURES], test[C.TARGET].values)
            out["deployed_group_importance"] = imp.to_dict(orient="records")
        if verbose:
            r = out["models"][name]
            print(f"{name:22s} AUC {r['roc_auc']:.3f} {np.round(r['roc_auc_ci95'], 3)}  PR-AUC {r['pr_auc']:.3f}  "
                  f"Brier {r['brier']:.4f} (raw {r['brier_raw_uncalibrated']:.4f})  "
                  f"P/R/F1 @{r['threshold']:.2f}: {r['precision']:.2f}/{r['recall']:.2f}/{r['f1']:.2f}")
    # Economic result at the cost-chosen threshold (assumption-driven; see CASE_STUDY.md)
    d = out["deployed_model"]
    thr = out["models"][d]["threshold"]
    out["economics_default"] = economics.net_value_for_flags(
        preds[f"p_{d}"].values >= thr, preds[C.TARGET].values, preds.fare_quoted_assigned_inr.values)
    out["economics_default"]["threshold"] = thr
    preds.to_csv(C.ARTIFACT_DIR / "test_predictions.csv", index=False)
    (C.ARTIFACT_DIR / "metrics.json").write_text(json.dumps(out, indent=2))
    if verbose:
        print("economics @ default assumptions:", {k: round(v, 1) if isinstance(v, float) else v
                                                  for k, v in out["economics_default"].items()})
        print(pd.DataFrame(out["deployed_group_importance"]).round(4).to_string(index=False))
    return out


if __name__ == "__main__":
    main()

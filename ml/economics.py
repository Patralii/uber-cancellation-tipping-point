"""Transparent unit economics. Gross fare is NOT revenue; platform revenue = take_rate x fare."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ml import config as C


def net_value_for_flags(flagged, y, fare, take_rate=C.TAKE_RATE, cost=C.INTERVENTION_COST_INR,
                        save_rate=C.ASSUMED_SAVE_RATE) -> dict:
    """Retrospective value of intervening on `flagged` rides.

    recovered revenue = save_rate x take_rate x fare, counted only for flagged rides that really cancelled
    (we assume an intervention can rescue a fraction `save_rate` of them - an ASSUMPTION, not a result).
    cost = intervention_cost for EVERY flagged ride (including the ones that would not have cancelled).
    """
    flagged, y, fare = np.asarray(flagged, bool), np.asarray(y, int), np.asarray(fare, float)
    tp = flagged & (y == 1)
    recovered = float(save_rate * take_rate * fare[tp].sum())
    spend = float(cost * flagged.sum())
    return {"flagged": int(flagged.sum()), "true_cancels_flagged": int(tp.sum()),
            "gross_fare_of_flagged_cancels": float(fare[tp].sum()),
            "recovered_revenue": recovered, "intervention_cost": spend, "net_value": recovered - spend}


def net_value_curve(y, p, fare, thresholds=None, **kw) -> pd.DataFrame:
    thresholds = np.linspace(0.05, 0.95, 91) if thresholds is None else thresholds
    p = np.asarray(p, float)
    rows = [{"threshold": float(t), **net_value_for_flags(p >= t, y, fare, **kw)} for t in thresholds]
    return pd.DataFrame(rows)


def best_threshold(y, p, fare, **kw) -> float:
    c = net_value_curve(y, p, fare, **kw)
    return float(c.loc[c.net_value.idxmax(), "threshold"])

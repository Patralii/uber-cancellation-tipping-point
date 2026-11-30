"""Run every query in sql/analysis.sql (SQLite stand-in, see sql_runner.py) and cross-check against pandas."""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
import sql_runner  # noqa: E402
from dashboard import analytics as A  # noqa: E402
from ml import config as C  # noqa: E402


class SqlMatchesPandas(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.res = sql_runner.run_all()
        cls.df = A.load_rides()
        cls.m = cls.df[cls.df.is_matched == 1]

    def test_every_query_returns_rows(self):
        self.assertGreaterEqual(len(self.res), 15)
        for name, r in self.res.items():
            self.assertGreater(len(r), 0, name)

    def test_funnel(self):
        r = self.res["q01_funnel"]
        self.assertEqual(int(r.requests.sum()), len(self.df))
        self.assertEqual(int(r.set_index("ride_status").requests["cancelled"]), int(self.df.is_cancelled.sum()))

    def test_zone_rates_and_wilson_ci(self):
        r = self.res["q02_zone_cancellation"].set_index("pickup_zone")
        t = A.rate_table(self.df, "pickup_zone").set_index("pickup_zone")
        for z in t.index:
            self.assertAlmostEqual(r.loc[z, "cancel_rate_pct"], round(t.loc[z, "rate"] * 100, 2), places=2)
            self.assertAlmostEqual(r.loc[z, "ci_low_pct"], round(t.loc[z, "lo"] * 100, 2), places=2)
            self.assertAlmostEqual(r.loc[z, "ci_high_pct"], round(t.loc[z, "hi"] * 100, 2), places=2)

    def test_tipping_point_matches_pandas(self):
        sql = self.res["q07_tipping_point"]
        py = A.changepoint(self.m)
        self.assertEqual(list(sql.tipping_point_min.astype(int)), list(py.tipping_point_min.astype(int)))
        self.assertAlmostEqual(sql.cancel_rate_below_pct.iloc[0], round(py.rate_below.iloc[0] * 100, 2), places=2)
        self.assertAlmostEqual(sql.cancel_rate_at_or_above_pct.iloc[0], round(py.rate_at_or_above.iloc[0] * 100, 2), places=2)

    def test_eta_bins_cover_all_matched_rides(self):
        self.assertEqual(int(self.res["q06_eta_drift_bins"].matched_rides.sum()), len(self.m))

    def test_revenue_at_risk_uses_take_rate_not_full_fare(self):
        r = self.res["q11_revenue_at_risk"]
        py = A.revenue_at_risk(self.df, C.TAKE_RATE)
        self.assertAlmostEqual(r.platform_revenue_at_risk_k_inr.sum() * 1000, py["platform_revenue_inr"], delta=r.shape[0] * 100)
        ratio = r.platform_revenue_at_risk_k_inr.sum() / r.gross_fare_at_risk_k_inr.sum()
        self.assertAlmostEqual(ratio, C.TAKE_RATE, places=2)

    def test_stage_counts(self):
        r = self.res["q10_stage_timing"]
        self.assertEqual(int(r.cancellations.sum()), int(self.df.is_cancelled.sum()))

    def test_interaction_grid_is_complete(self):
        self.assertEqual(len(self.res["q08a_eta_drift_x_rain"]), 6)
        self.assertEqual(len(self.res["q08b_surge_shock_x_rain"]), 6)


if __name__ == "__main__":
    unittest.main()

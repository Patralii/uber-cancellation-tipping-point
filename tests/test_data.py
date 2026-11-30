"""Data-quality and reproducibility tests for data/rides.csv and its generator."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "data"))
from dashboard import analytics as A  # noqa: E402
from ml import config as C  # noqa: E402
import generate_data as G  # noqa: E402


class DataQuality(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = A.load_rides()

    def test_shape_and_keys(self):
        d = self.df
        self.assertEqual(len(d), 60_000)
        self.assertTrue(d.ride_id.is_unique)
        self.assertEqual(d.pickup_zone.nunique(), 10)
        for z in ("ORR-Bellandur", "Silk Board", "Whitefield", "Kempegowda Airport"):
            self.assertIn(z, set(d.pickup_zone))

    def test_status_consistency(self):
        d = self.df
        canc = d.ride_status == "cancelled"
        self.assertTrue((canc == d.cancelled_by.notna()).all())
        self.assertTrue((canc == d.cancellation_stage.notna()).all())
        self.assertTrue((canc == (d.is_cancelled == 1)).all())
        ndf = d.ride_status == "no_driver_found"
        self.assertTrue(d.loc[ndf, "driver_id"].isna().all())
        self.assertTrue(((d.driver_id.notna()) == (d.is_matched == 1)).all())
        self.assertTrue(d.loc[d.cancellation_stage == "searching", "driver_id"].isna().all())
        self.assertTrue(d.loc[d.ride_status != "completed", "fare_final_inr"].isna().all())
        self.assertTrue(d.loc[d.ride_status == "completed", "fare_final_inr"].notna().all())

    def test_value_ranges_and_derived_fields(self):
        d, m = self.df, self.df[self.df.is_matched == 1]
        self.assertTrue(d.surge_request.between(1.0, 2.0).all() and d.surge_assigned.between(1.0, 2.0).all())  # MVAG 2x cap
        shock = (d.surge_assigned / d.surge_request - 1) * 100
        self.assertLess((shock - d.surge_shock_pct).abs().max(), 0.1)
        self.assertLess((m.eta_assigned_min - m.eta_initial_min - m.eta_drift_min).abs().max(), 0.11)
        # distances are stored rounded to 0.01 km, so the stored ratio can differ by the rounding error of each term
        bound = (0.005 + m.deadhead_ratio * 0.005) / m.trip_distance_km + 0.0006
        self.assertTrue(((m.pickup_distance_km / m.trip_distance_km - m.deadhead_ratio).abs() <= bound).all())
        self.assertTrue((d.trip_distance_km >= 1.5).all() and (d.rain_mm_hr >= 0).all())
        self.assertTrue(m.eta_drift_min.notna().all() and d.loc[d.is_matched == 0, "eta_drift_min"].isna().all())

    def test_timestamps_are_ordered(self):
        d = self.df
        a = d[d.assignment_ts.notna()]
        self.assertTrue((a.assignment_ts >= a.request_ts).all())
        c = d[d.completed_ts.notna()]
        self.assertTrue((c.completed_ts > c.assignment_ts).all())
        pc = d[d.cancel_delay_sec.notna()]
        self.assertTrue((pc.cancel_ts >= pc.assignment_ts).all())
        self.assertTrue((d.resolved_ts >= d.request_ts).all() and d.resolved_ts.notna().all())
        self.assertTrue(d.request_ts.is_monotonic_increasing)

    def test_plausible_rates(self):
        d = self.df
        self.assertTrue(0.15 < d.is_cancelled.mean() < 0.30)
        self.assertTrue(0.02 < (d.ride_status == "no_driver_found").mean() < 0.10)
        self.assertEqual(set(d.cancelled_by.dropna()), {"rider", "driver"})

    def test_history_starts_at_the_fixed_prior(self):
        new = self.df[self.df.rider_prior_rides == 0]
        self.assertTrue((new.rider_prior_cancel_rate_smoothed == C.RIDER_PRIOR_RATE).all())
        newd = self.df[self.df.driver_prior_assigned == 0]
        self.assertTrue((newd.driver_prior_cancel_rate_smoothed == C.DRIVER_PRIOR_RATE).all())

    def test_generator_is_deterministic(self):
        a, b = G.generate(3000, seed=7), G.generate(3000, seed=7)
        pd.testing.assert_frame_equal(a, b)
        self.assertFalse(a.equals(G.generate(3000, seed=8)))

    def test_zone_coords_match_generator(self):
        for r in G.ZONE_ROWS:
            self.assertEqual(C.ZONE_COORDS[r[0]], (r[1], r[2]))

    def test_repo_hygiene(self):
        for bad in ("_generator_truth.csv", "planted_effects.json", "study_notes", ".env", ".venv"):
            self.assertFalse(any(ROOT.rglob(bad)), f"{bad} must not be in the project")
        import re
        pattern = re.compile(r"(password|passwd|secret|api_key)\s*=\s*['\"][^'\"<\s]{3,}", re.I)
        for f in list(ROOT.rglob("*.py")) + list(ROOT.rglob("*.sql")) + list(ROOT.rglob("*.sh")):
            if f.name == "test_data.py":
                continue  # this file contains the pattern text itself
            self.assertIsNone(pattern.search(f.read_text()), f"possible hard-coded secret in {f}")


if __name__ == "__main__":
    unittest.main()

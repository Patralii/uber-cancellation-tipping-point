"""ML tests: leakage checks, artifact integrity, behaviour sanity. Run `python -m ml.train && python -m ml.evaluate` first."""
import json
import sys
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ml import config as C  # noqa: E402
from ml import economics, leakage_checks  # noqa: E402
from ml.features import chronological_split, load_frame, matched_only  # noqa: E402


class LeakageChecks(unittest.TestCase):
    def test_all_leakage_checks_pass(self):
        results = leakage_checks.run_all()
        failed = [(n, d) for n, ok, d in results if not ok]
        self.assertEqual(failed, [], failed)


class Artifacts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = json.loads((C.ARTIFACT_DIR / "train_report.json").read_text())
        cls.metrics = json.loads((C.ARTIFACT_DIR / "metrics.json").read_text())
        cls.bundle = joblib.load(C.ARTIFACT_DIR / cls.report["deployed_bundle"])
        cls.test = chronological_split(matched_only(load_frame()))[1]

    def test_training_ended_before_test_started(self):
        self.assertLess(pd.Timestamp(self.report["split"]["train_end"]), pd.Timestamp(C.TEST_START))
        self.assertEqual(self.metrics["test_period"]["rides"], len(self.test))

    def test_model_outputs_valid_probabilities(self):
        p = self.bundle["model"].proba(self.test[C.FEATURES])
        self.assertTrue(((p >= 0) & (p <= 1)).all())
        self.assertGreater(p.std(), 0.05)

    def test_metrics_are_credible_not_perfect(self):
        for name, m in self.metrics["models"].items():
            self.assertTrue(0.62 < m["roc_auc"] < 0.90, f"{name} AUC {m['roc_auc']}")
            lo, hi = m["roc_auc_ci95"]
            self.assertTrue(lo < m["roc_auc"] < hi)
            self.assertLessEqual(m["brier"], m["brier_raw_uncalibrated"] + 0.003)

    def test_model_responds_in_the_right_direction(self):
        X = self.test[C.FEATURES].sample(800, random_state=1).copy()
        base = self.bundle["model"].proba(X).mean()
        worse = X.copy()
        worse["eta_assigned_min"] += 8
        worse["eta_drift_min"] += 8
        self.assertGreater(self.bundle["model"].proba(worse).mean(), base + 0.03)
        dry = X.copy()
        wetter = X.copy()
        wetter["rain_mm_hr"] = 10.0
        self.assertGreaterEqual(self.bundle["model"].proba(wetter).mean(), self.bundle["model"].proba(dry).mean() - 1e-9)

    def test_economics_accounting(self):
        y, p, fare = np.array([1, 0, 1, 0]), np.array([.9, .8, .1, .2]), np.array([100., 200., 300., 400.])
        r = economics.net_value_for_flags(p >= .5, y, fare, take_rate=.2, cost=2.0, save_rate=.5)
        self.assertEqual((r["flagged"], r["true_cancels_flagged"]), (2, 1))
        self.assertAlmostEqual(r["recovered_revenue"], .5 * .2 * 100)
        self.assertAlmostEqual(r["net_value"], 10 - 4)


if __name__ == "__main__":
    unittest.main()

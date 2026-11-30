"""Headless smoke tests: run app.py top to bottom with a fake Streamlit/Plotly (see fake_streamlit.py).

What this proves: no Python errors in our data, KPI, filtering, model-loading, prediction, explanation and
economics code across several filter/preset combinations. What it does NOT prove: real Streamlit/Plotly
API compatibility or how the page looks. Verify those once with `streamlit run app.py`."""
import runpy
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
import fake_streamlit as fs  # noqa: E402


def run_app(overrides=None, session=None):
    st = fs.install(overrides)
    if session:
        st.session_state.update(session)
    try:
        runpy.run_path(str(ROOT / "app.py"), run_name="__main__")
        stopped = False
    except fs.StopApp:
        stopped = True
    finally:
        fs.uninstall()
    return st, stopped


class DashboardSmoke(unittest.TestCase):
    def test_default_render(self):
        st, stopped = run_app()
        self.assertFalse(stopped)
        self.assertEqual(st.calls["errors"], [])
        self.assertEqual(st.calls["plotly_chart"], 16)
        self.assertTrue(any("kpi-grid" in m and m.count('class="kpi"') == 6 for m in st.calls["markdown"]))

    def test_single_zone_filter(self):
        st, stopped = run_app({"Pickup zone": ["Silk Board"], "Vehicle type": ["Auto", "Go"]})
        self.assertFalse(stopped)
        self.assertEqual(st.calls["errors"], [])

    def test_empty_filter_stops_cleanly(self):
        st, stopped = run_app({"Pickup zone": []})
        self.assertTrue(stopped)
        self.assertTrue(st.calls["warnings"])

    def test_each_prediction_preset_runs(self):
        """Seed session state like the preset callback does, then render the page."""
        presets = {
            "Monsoon evening, ORR-Bellandur": dict(pickup_zone="ORR-Bellandur", drop_zone="Koramangala", vehicle_type="Auto", payment_type="Cash",
                                                   hour=19, is_weekend=False, rain_mm_hr=9.0, surge_request=1.4, surge_assigned=1.9,
                                                   trip_distance_km=9.0, pickup_distance_km=3.4, eta_initial_min=6.0, eta_assigned_min=15.0,
                                                   rider_prior_rides=6, rider_prior_cancels=2, driver_prior_assigned=30, driver_prior_cancels=5),
            "Airport drop-off, late night": dict(pickup_zone="Koramangala", drop_zone="Kempegowda Airport", vehicle_type="Go", payment_type="Card",
                                                 hour=23, is_weekend=True, rain_mm_hr=0.0, surge_request=1.0, surge_assigned=1.1,
                                                 trip_distance_km=42.0, pickup_distance_km=2.0, eta_initial_min=6.0, eta_assigned_min=8.0,
                                                 rider_prior_rides=0, rider_prior_cancels=0, driver_prior_assigned=0, driver_prior_cancels=0),
        }
        for name, vals in presets.items():
            st, stopped = run_app(session={f"in_{k}": v for k, v in vals.items()})
            self.assertFalse(stopped)
            self.assertEqual(st.calls["errors"], [])

    def test_extreme_inputs(self):
        st, stopped = run_app({"Rain (mm/h)": 25.0, "Surge at assignment": 2.0, "ETA at assignment (min)": 60.0,
                               "Rider prior rides": 0, "Rider prior cancels": 5, "Platform take rate (%)": 30})
        self.assertFalse(stopped)
        self.assertEqual(st.calls["errors"], [])


if __name__ == "__main__":
    unittest.main()

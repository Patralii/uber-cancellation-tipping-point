"""A tiny stand-in for `streamlit` + `plotly` so app.py can be executed headlessly in a test.

It returns widget defaults exactly like Streamlit would on a first run, records what was rendered,
and lets a test override widget values by label. It checks OUR Python/pandas/model logic;
it cannot validate real Streamlit/Plotly API usage or visual layout.
"""
import sys
import types
from unittest.mock import MagicMock


class StopApp(Exception):
    pass


class _CM:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class State(dict):
    def __getattr__(self, k):
        return self[k]

    def __setattr__(self, k, v):
        self[k] = v


class FakeSt(types.ModuleType):
    def __init__(self, overrides=None):
        super().__init__("streamlit")
        self.session_state = State()
        self.overrides = overrides or {}
        self.calls = {"plotly_chart": 0, "markdown": [], "dataframe": 0, "metric": 0, "errors": [], "warnings": []}
        self.sidebar = _CM()

    # --- plumbing
    def set_page_config(self, **kw): pass
    def markdown(self, body, **kw): self.calls["markdown"].append(body)
    def caption(self, *a, **kw): pass
    def error(self, msg, **kw): self.calls["errors"].append(msg)
    def warning(self, msg, **kw): self.calls["warnings"].append(msg)
    def stop(self): raise StopApp()
    def plotly_chart(self, fig, **kw): self.calls["plotly_chart"] += 1
    def dataframe(self, df, **kw): self.calls["dataframe"] += 1
    def metric(self, *a, **kw): self.calls["metric"] += 1
    def expander(self, *a, **kw): return _CM()
    def tabs(self, labels): return [_CM() for _ in labels]
    def columns(self, spec, **kw):
        n = spec if isinstance(spec, int) else len(spec)
        return [_Col(self) for _ in range(n)]

    def cache_data(self, *a, **kw):
        return a[0] if a and callable(a[0]) else (lambda fn: fn)
    cache_resource = cache_data

    # --- widgets (return what Streamlit returns on first render)
    def _val(self, label, key, default):
        if label in self.overrides:
            v = self.overrides[label]
        elif key and key in self.session_state:
            v = self.session_state[key]
        else:
            v = default
        if key:
            self.session_state[key] = v
        return v

    def date_input(self, label, value=None, **kw): return self._val(label, None, value)
    def multiselect(self, label, options, default=None, **kw): return self._val(label, None, default if default is not None else [])
    def slider(self, label, min_value=None, max_value=None, value=None, step=None, key=None, **kw):
        return self._val(label, key, min_value if value is None else value)
    def number_input(self, label, min_value=None, max_value=None, value=None, step=None, key=None, **kw):
        return self._val(label, key, min_value if value is None else value)
    def selectbox(self, label, options, index=0, key=None, **kw): return self._val(label, key, list(options)[index])
    def toggle(self, label, value=False, key=None, **kw): return self._val(label, key, value)


class _Col(_CM):
    def __init__(self, st): self._st = st
    def __getattr__(self, name): return getattr(self._st, name)


def install(overrides=None):
    st = FakeSt(overrides)
    sys.modules["streamlit"] = st
    plotly = types.ModuleType("plotly")
    go, sub = MagicMock(name="graph_objects"), MagicMock(name="subplots")
    plotly.graph_objects, plotly.subplots = go, sub
    sys.modules.update({"plotly": plotly, "plotly.graph_objects": go, "plotly.subplots": sub})
    return st


def uninstall():
    for k in ("streamlit", "plotly", "plotly.graph_objects", "plotly.subplots"):
        sys.modules.pop(k, None)

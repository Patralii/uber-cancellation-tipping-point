"""Run sql/analysis.sql against an in-memory SQLite copy of data/rides.csv.

WHY SQLite? It lets the logic of every query be checked anywhere (no server needed). It is NOT
PostgreSQL: the PostgreSQL run is described in README.md. The queries are written in the common
subset (CTEs, window functions, CASE, ln/floor/sqrt) and the three helper functions from
schema.sql are re-registered here as Python functions with identical formulas.
"""
import math
import re
import sqlite3
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def _wilson(k, n, sign):
    if not n:
        return None
    k, n = float(k), float(n)
    p = k / n
    return ((p + 1.9208 / n) + sign * 1.96 * math.sqrt((p * (1 - p) + 0.9604 / n) / n)) / (1 + 3.8416 / n)


def _ll(k, n):
    if not n:
        return 0.0
    k, n = float(k), float(n)
    return (k * math.log(k / n) if k > 0 else 0.0) + ((n - k) * math.log((n - k) / n) if n - k > 0 else 0.0)


def connect(csv=ROOT / "data" / "rides.csv"):
    con = sqlite3.connect(":memory:")
    pd.read_csv(csv).to_sql("rides", con, index=False)
    con.create_function("wilson_lo", 2, lambda k, n: _wilson(k, n, -1))
    con.create_function("wilson_hi", 2, lambda k, n: _wilson(k, n, +1))
    con.create_function("binom_ll", 2, _ll)
    return con


def load_queries(path=ROOT / "sql" / "analysis.sql") -> dict:
    text = Path(path).read_text()
    parts = re.split(r"^-- name: (\w+)\s*$", text, flags=re.M)
    return {parts[i]: parts[i + 1].strip().rstrip(";") for i in range(1, len(parts), 2)}


def run_all(con=None):
    con = con or connect()
    return {name: pd.read_sql_query(sql, con) for name, sql in load_queries().items()}


if __name__ == "__main__":
    pd.set_option("display.width", 220, "display.max_columns", 30)
    for name, df in run_all().items():
        print(f"\n=== {name} ({len(df)} rows)")
        print(df.head(12).to_string(index=False))

"""
Automated checks that no feature uses information from after the forecast date.

Run with:  .venv/bin/python tests/test_no_lookahead.py
(about 2 minutes; it rebuilds a small panel twice)

Test 1  "truncation test": build the panel for 1988-1994 twice, once with all
        data and once after deleting every daily and monthly observation after
        June 1992. If a feature for June 1992 changes, it must have used future
        data. Only the target (BETA_FWD), which is the future by design, may differ.
Test 2  accounting lag: every Compustat report used in month t must have its
        fiscal year-end at least 6 months before t.
Test 3  target timing: the target at month t must equal the historical 1-year
        beta measured 12 months later (same days, t+1 ... t+12), proving that
        the target window starts after the forecast date.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("features", ROOT / "scripts" / "02_features.py")
F = importlib.util.module_from_spec(spec)
spec.loader.exec_module(F)

CUTOFF = pd.Timestamp("1992-06-30")
CUTOFF_MI = CUTOFF.year * 12 + CUTOFF.month - 1
FUTURE_COLS = ["BETA_FWD", "N_FWD"]                  # allowed to differ


def test_truncation():
    full = F.build(1988, 1994)
    trunc = F.build(1988, 1994, cutoff_mi=CUTOFF_MI)
    a = full[full["mi"] == CUTOFF_MI].set_index("permno").sort_index()
    b = trunc[trunc["mi"] == CUTOFF_MI].set_index("permno").sort_index()
    assert list(a.index) == list(b.index), "different stocks in the sample at the cutoff month"
    cols = [c for c in a.columns if c not in FUTURE_COLS]
    for c in cols:
        x, y = a[c], b[c]
        if pd.api.types.is_numeric_dtype(x):
            same = np.isclose(x.astype(float), y.astype(float), equal_nan=True, rtol=1e-9, atol=1e-12)
        else:
            same = (x == y) | (x.isna() & y.isna())
        assert same.all(), f"column {c} changes when future data is removed"
    print(f"Test 1 passed: {len(a):,} stocks, {len(cols)} columns identical with and without data after {CUTOFF:%Y-%m}")


def test_accounting_lag(panel):
    used = panel.dropna(subset=["datadate"])
    fye_mi = used["datadate"].dt.year * 12 + used["datadate"].dt.month - 1
    lag = used["mi"] - fye_mi
    assert (lag >= F.ACCOUNTING_LAG).all(), "accounting data used before it was available"
    print(f"Test 2 passed: {len(used):,} stock-months, smallest gap between fiscal year-end and use = {lag.min()} months")


def test_target_timing(panel):
    p = panel[["permno", "mi", "BETA_FWD", "OLS_1Y_D"]]
    later = p[["permno", "mi", "OLS_1Y_D"]].assign(mi=p["mi"] - 12)   # beta measured 12 months later
    m = p.merge(later, on=["permno", "mi"], suffixes=("", "_LATER")).dropna(subset=["BETA_FWD", "OLS_1Y_D_LATER"])
    assert np.allclose(m["BETA_FWD"], m["OLS_1Y_D_LATER"], rtol=1e-8), "target window is not t+1 ... t+12"
    print(f"Test 3 passed: target equals the 1-year beta 12 months later for all {len(m):,} comparable rows")


if __name__ == "__main__":
    test_truncation()
    panel_path = ROOT / "data" / "processed" / "panel.parquet"
    panel = pd.read_parquet(panel_path) if panel_path.exists() else F.build(1988, 1994)
    test_accounting_lag(panel)
    test_target_timing(panel)
    print("All look-ahead checks passed.")

"""Precedent: base rates are read against the target's own drift, and the
matcher is graded against assuming that drift (analytics.analogs)."""
import numpy as np
import pandas as pd

from analytics.analogs import (CALIB_BAND, analog_skill_by_horizon, pool_drift,
                               summarize_forward)


def _ts(n=900, drift=0.0008, seed=5, flat_share=0.0):
    rng = np.random.default_rng(seed)
    r = drift + rng.normal(0, 0.01, n)
    r[rng.random(n) < flat_share] = 0.0                      # stale prints
    price = 100 * np.exp(np.cumsum(r))
    return pd.DataFrame({"Date": pd.bdate_range("2018-01-01", periods=n), "Price": price,
                         "FVO": rng.normal(0, 1, n), "Valid": True})


def test_pool_drift_is_the_share_of_settled_windows_that_rose():
    price = np.linspace(100, 200, 50)                         # rises every session
    d = pool_drift(price, np.arange(30), (1, 5))
    assert d[1]["positive_pct"] == 100.0 and d[5]["positive_pct"] == 100.0
    assert d[5]["n"] == 30 and d[5]["median"] > 0


def test_a_base_rate_carries_its_drift_and_the_difference():
    base = {10: {"positive_pct": 65.0, "median": 1.0, "n": 900}}
    periods = [{"fwd": {10: v}, "similarity": 1.0, "_base": base, "_unprecedented": False}
               for v in (2.0, 1.0, -1.0, 3.0, 0.5, 1.5, -0.5, 2.5, 1.2, 0.8)]
    s = summarize_forward(periods, (10,))[10]
    assert s["positive_pct"] == 80.0 and s["base_positive_pct"] == 65.0
    assert s["excess_positive"] == 15.0
    assert np.isfinite(s["excess_median"])


def test_the_matcher_is_graded_against_drift_with_its_own_noise():
    sk = analog_skill_by_horizon(_ts(), "T", (10,), mom_window=20)[10]
    for k in ("hit", "base", "edge", "edge_se", "edge_t", "majority", "ic"):
        assert np.isfinite(sk[k]), k
    assert abs(sk["edge"] - (sk["hit"] - sk["base"])) < 1e-9
    assert sk["edge_se"] > 0
    # A random walk with drift has nothing for the matcher to find.
    assert abs(sk["edge_t"]) < 2.0
    for c in sk["calib"].values():
        assert c["n"] > 0 and 0 <= c["rose"] <= 100
    assert CALIB_BAND == 10.0


def test_flat_windows_do_not_flatter_the_matcher():
    # Half the sessions unchanged: one-session windows are often flat. A drift
    # rule built on a zero median used to never score, which made the matcher
    # look skilled on stale-print series. Flat windows are not scored, and the
    # drift rule always takes a side.
    sk = analog_skill_by_horizon(_ts(flat_share=0.5, n=700), "T", (1,), mom_window=20)[1]
    assert sk["base"] > 35.0
    assert abs(sk["edge_t"]) < 4.0

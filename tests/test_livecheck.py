"""The live record against the backtest's."""

import numpy as np
import pandas as pd

from pipeline import livecheck

RECORD = {"horizon": 10, "lag": 1, "breadth_discount": 2.0,
          "classes": {"crypto": {"long": {"hit": 55.0}, "short": {"hit": 50.0}}}}


def _prints(days=400, drift=0.0, seed=1):
    ix = pd.bdate_range("2025-01-01", periods=days)
    rng = np.random.default_rng(seed)
    px = 100 * np.exp(np.cumsum(drift + rng.normal(0, 0.01, days)))
    return pd.DataFrame({"Bitcoin": px, "Ethereum": px * 0.03}, index=ix)


def _reads(prints, direction, n, target="Bitcoin"):
    days = prints.index[:n]
    return pd.DataFrame({"date": days, "target": target, "direction": direction, "issued_by": "close"})


def test_too_few_calls_are_not_judged():
    p = _prints()
    r = livecheck.live_vs_backtest(_reads(p, "bullish", 60), p, RECORD)
    j = r["crypto"]["long"]
    assert j["status"] == "too few" and j["n_calls"] == 60


def test_a_long_side_that_keeps_losing_is_below():
    p = _prints(drift=-0.004)                     # every long loses
    kept = pd.concat([_reads(p, "bullish", 380), _reads(p, "bullish", 380, "Ethereum")])
    j = livecheck.live_vs_backtest(kept, p, RECORD)["crypto"]["long"]
    assert j["status"] == "below" and j["live_hit"] < 10 and j["z"] <= -2
    assert j["n_effective"] == (38 + 38) / 2
    n = livecheck.notice(livecheck.live_vs_backtest(kept, p, RECORD), "Bitcoin")
    assert n["kind"] == "warning" and "crypto long calls" in n["body"]
    assert livecheck.notice(livecheck.live_vs_backtest(kept, p, RECORD), "Gold") is None


def test_calls_in_line_with_the_backtest_say_nothing():
    p = _prints(seed=4)
    kept = pd.concat([_reads(p, "bearish", 380), _reads(p, "bearish", 380, "Ethereum")])
    r = livecheck.live_vs_backtest(kept, p, RECORD)
    assert r["crypto"]["short"]["status"] in ("in line", "above")
    assert livecheck.below(r) == [] and livecheck.notice(r) is None


def test_the_app_and_neutral_reads_are_left_out_and_the_move_starts_a_session_late():
    p = _prints()
    kept = _reads(p, "bullish", 1)
    kept = pd.concat([kept, kept.assign(issued_by="app"), kept.assign(direction="neutral")])
    calls = livecheck.live_calls(kept, p, horizon=10, lag=1)
    assert len(calls) == 1
    fwd = np.log(p["Bitcoin"].iloc[11] / p["Bitcoin"].iloc[1])
    assert bool(calls["hit"].iloc[0]) == (fwd > 0)


def test_a_read_whose_horizon_has_not_passed_is_not_graded():
    p = _prints(days=20)
    assert livecheck.live_calls(_reads(p, "bullish", 20), p, 10, 1)["date"].max() == p.index[8]


def test_the_summary_names_every_side():
    p = _prints()
    s = livecheck.summary(livecheck.live_vs_backtest(_reads(p, "bullish", 30), p, RECORD))
    assert "crypto long too few (30 calls)" in s and "crypto short too few (0 calls)" in s

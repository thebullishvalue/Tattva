"""Closes rebuilt from hourly bars where the source posted no daily bar."""

import numpy as np
import pandas as pd

from data.fetcher import pack_mask, unpack_mask, with_fills
from core.config import GLOBAL_MACRO_MAP
from data.hourly import close_from_bars, never_rebuilt, session_window

A, B = list(GLOBAL_MACRO_MAP)[:2]


def test_currencies_futures_yields_and_volatility_are_never_rebuilt():
    for t in ("EURUSD=X", "GC=F", "^TNX", "^VIX", "^MOVE"):
        assert never_rebuilt(t) and session_window(t, "2026-12-22") is None
    assert not never_rebuilt("SPY")


def test_the_session_window_comes_from_the_venue():
    o, c = session_window("SPY", "2026-12-22")
    assert (o, c) == (pd.Timestamp("2026-12-22 14:30", tz="UTC"), pd.Timestamp("2026-12-22 21:00", tz="UTC"))
    assert session_window("SPY", "2025-12-25") is None                       # NYSE shut
    assert session_window("BTC-USD", "2026-12-22") == (pd.Timestamp("2026-12-22", tz="UTC"),
                                                        pd.Timestamp("2026-12-23", tz="UTC"))


def _bars(last_start):
    ix = pd.date_range("2026-12-22 14:30", last_start, freq="1h", tz="UTC")
    return pd.Series(np.arange(len(ix), dtype=float) + 100, index=ix)


def test_the_close_is_the_last_bar_of_a_session_the_bars_reach_the_end_of():
    w = session_window("SPY", "2026-12-22")
    assert close_from_bars(_bars("2026-12-22 20:30"), w) == 106.0
    # the afternoon is missing: no close rather than a midday price
    assert close_from_bars(_bars("2026-12-22 18:30"), w) is None
    # a bar of the next session is not this one's
    nxt = pd.concat([_bars("2026-12-22 20:30"), pd.Series([1.0], index=[pd.Timestamp("2026-12-23 14:30", tz="UTC")])])
    assert close_from_bars(nxt, w) == 106.0


def _panel():
    days = pd.bdate_range("2026-12-14", "2026-12-23")
    df = pd.DataFrame({"DATE": days, A: np.arange(len(days), dtype=float) + 1.0,
                       B: np.arange(len(days), dtype=float) + 10.0})
    mask = pd.DataFrame(True, index=df.index, columns=[A, B])
    # A has no print on 22 Dec (carried from the 21st)
    i = int(np.flatnonzero(days == "2026-12-22")[0])
    df.loc[i, A] = df.loc[i - 1, A]
    mask.loc[i, A] = False
    df.attrs = {"printed": pack_mask(mask), "source": "live", "panel_fingerprint": "x"}
    return df, i


def test_a_fill_takes_the_place_of_a_missing_print_only():
    df, i = _panel()
    fills = pd.DataFrame({A: [99.0], B: [55.0]}, index=pd.DatetimeIndex(["2026-12-22"], name="DATE"))
    out = with_fills(df, fills)
    assert out.loc[i, A] == 99.0                      # the gap is filled
    assert out.loc[i, B] == df.loc[i, B]            # the source's print wins
    assert unpack_mask(out.attrs["printed"], out.index).loc[i, A]
    assert out.attrs["hourly"] == {A: ["2026-12-22"]}
    assert out.attrs["panel_fingerprint"] != "x" and out.attrs["source"] == "live"
    other = out.drop(index=i)
    pd.testing.assert_frame_equal(other.reset_index(drop=True), df.drop(index=i).reset_index(drop=True),
                                  check_dtype=False)


def test_a_daily_bar_posted_later_replaces_the_fill():
    df, i = _panel()
    mask = unpack_mask(df.attrs["printed"], df.index)
    df.loc[i, A] = 42.0
    mask.loc[i, A] = True
    df.attrs["printed"] = pack_mask(mask)
    fills = pd.DataFrame({A: [99.0]}, index=pd.DatetimeIndex(["2026-12-22"], name="DATE"))
    assert with_fills(df, fills) is df


def test_no_fills_leaves_the_panel_alone():
    df, _ = _panel()
    assert with_fills(df, None) is df
    assert with_fills(df, pd.DataFrame()) is df

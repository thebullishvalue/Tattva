"""The closing run keeps a Read only for a session every market has closed."""

import numpy as np
import pandas as pd
import pytest

from data.fetcher import pack_mask, unpack_mask
from pipeline.closing import closed_through, settled_panel, _upto


@pytest.mark.parametrize("now, expected", [
    ("2026-12-16T22:31:00Z", "2026-12-16"),   # the schedule (04:01 IST): the day just ending
    ("2026-12-16T23:59:00Z", "2026-12-16"),   # a late scheduled start
    ("2026-12-17T04:15:00Z", "2026-12-16"),   # by hand at 09:45 IST: Asia is open on the 17th
    ("2026-12-16T15:09:00Z", "2026-12-15"),   # by hand at 20:39 IST: the US is open on the 16th
    ("2026-12-16T22:29:00Z", "2026-12-15"),   # just before the cut, the 16th is not yet closed
    ("2026-06-16T22:31:00Z", "2026-06-16"),   # US summer: futures reopen at 22:00 UTC, dated the 17th
])
def test_closed_through(now, expected):
    assert closed_through(pd.Timestamp(now)) == pd.Timestamp(expected)


def test_closed_through_takes_a_naive_time_as_utc():
    assert closed_through(pd.Timestamp("2026-12-17 04:15")) == pd.Timestamp("2026-12-16")


def _panel():
    dates = pd.bdate_range("2026-12-10", "2026-12-17")
    df = pd.DataFrame({"DATE": dates, "Gold": np.arange(len(dates), dtype=float),
                       "Nifty 50": np.arange(len(dates), dtype=float) * 2})
    mask = pd.DataFrame(True, index=df.index, columns=["Gold", "Nifty 50"])
    mask.loc[len(dates) - 1, "Gold"] = False          # the open session: Gold carried
    df.attrs = {"printed": pack_mask(mask), "panel_fingerprint": "abc", "source": "live"}
    return df, mask


def test_the_open_session_is_left_out_and_the_mask_follows():
    df, mask = _panel()
    out = settled_panel(df, pd.Timestamp("2026-12-16"))
    assert out["DATE"].max() == pd.Timestamp("2026-12-16")
    assert len(out) == len(df) - 1
    cut = unpack_mask(out.attrs["printed"], out.index)
    assert cut is not None and cut.equals(mask.iloc[:-1])
    assert out.attrs["source"] == "live" and out.attrs["panel_fingerprint"] == "abc"
    assert out.attrs["closed_through"] == "2026-12-16"
    assert "closed_through" not in df.attrs                # the fetched panel is untouched


def test_a_closed_panel_is_kept_as_it_is():
    df, _ = _panel()
    assert settled_panel(df, pd.Timestamp("2026-12-17")) is df


def test_the_targets_own_bars_stop_at_the_same_session():
    ix = pd.date_range("2026-12-14", "2026-12-17", tz="America/New_York")
    ohlcv = pd.DataFrame({"Close": [1.0, 2.0, 3.0, 4.0]}, index=ix)
    assert list(_upto(ohlcv, pd.Timestamp("2026-12-16"))["Close"]) == [1.0, 2.0, 3.0]
    assert _upto(None, pd.Timestamp("2026-12-16")) is None

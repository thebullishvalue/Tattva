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


# ── The record: Reads are computed from, and replayed on, what was kept ─────

from data import store as data_store                               # noqa: E402
from pipeline import closing, replay                               # noqa: E402
from tests.test_store import FakeGitHub, _live, _restart          # noqa: E402


@pytest.fixture
def gh(tmp_path, monkeypatch):
    monkeypatch.setattr(data_store, "MIRROR_DIR", tmp_path / "mirror")
    fake = FakeGitHub()
    data_store.configure(repo="o/tattva-data", token="t", http=fake)
    yield fake
    data_store.wait()
    data_store.configure(repo=None, token=None)
    data_store._state.clear()


@pytest.fixture
def order(monkeypatch):
    import data.fetcher as fetcher
    monkeypatch.setattr(fetcher, "_canonical_order", lambda: ["Gold", "Copper", "VIX"])
    monkeypatch.setattr(fetcher, "CATALOGUE_TARGETS", {"Gold": "GC=F"})
    monkeypatch.setattr(closing, "EPOCH", "2026-10-01")


def _prints_panel(days=40, seed=3):
    rng = np.random.default_rng(seed)
    ix = pd.bdate_range("2026-10-01", periods=days, name="DATE")
    return pd.DataFrame(rng.normal(100, 1, (days, 3)), index=ix, columns=["Gold", "Copper", "VIX"])


T0 = pd.Timestamp("2026-12-01 22:40", tz="UTC")


def test_the_record_as_of_a_time_ignores_later_revisions(gh, order):
    p = _prints_panel()
    data_store.save("panel", p, background=False, seen=T0)
    through = p.index[-1]
    first = closing.record_panel(T0 + pd.Timedelta(minutes=1), through)
    assert first is not None and len(first) == len(p)
    assert first.attrs["source"] == "record"
    rev = p.copy()
    rev.iloc[-3, 0] += 2.0
    data_store.save("panel", rev, background=False, seen=T0 + pd.Timedelta(days=1))
    _restart(gh)
    again = closing.record_panel(T0 + pd.Timedelta(minutes=1), through)
    pd.testing.assert_frame_equal(first, again)
    assert again.attrs["panel_fingerprint"] == first.attrs["panel_fingerprint"]
    now = closing.record_panel(T0 + pd.Timedelta(days=2), through)
    assert now["Gold"].iloc[-3] == rev["Gold"].iloc[-3]
    assert now.attrs["panel_fingerprint"] != first.attrs["panel_fingerprint"]


def test_the_record_matches_the_live_merge(gh, order):
    import data.fetcher as fetcher
    p = _prints_panel()
    data_store.save("panel", p, background=False, seen=T0)
    live = fetcher._merge_archive(_live(p), p.iloc[:0], p.index[0])
    rec = closing.record_panel(T0, p.index[-1])
    np.testing.assert_array_equal(rec.drop(columns="DATE").to_numpy(), live.drop(columns="DATE").to_numpy())
    assert list(rec.columns) == list(live.columns)


def test_bars_come_back_as_fetched(gh):
    ix = pd.DatetimeIndex(pd.bdate_range("2026-11-02", periods=30), name="Date")
    rng = np.random.default_rng(5)
    bars = pd.DataFrame({"Open": rng.normal(10, 1, 30), "High": rng.normal(11, 1, 30),
                         "Low": rng.normal(9, 1, 30), "Close": rng.normal(10, 1, 30),
                         "Adj Close": rng.normal(10, 1, 30), "Volume": rng.integers(1, 9, 30),
                         "Dividends": 0.0, "Stock Splits": 0.0}, index=ix)
    data_store.save("ohlcv", closing.ohlcv_wide({"GC=F": bars, "BTC-USD": bars * 2}),
                    background=False, seen=T0)
    _restart(gh)
    back = closing.ohlcv_of(closing.record_bars(T0, ix[-1]), "GC=F")
    pd.testing.assert_frame_equal(back, bars.astype("float64"), check_freq=False)
    assert closing.ohlcv_of(closing.record_bars(T0, ix[9]), "BTC-USD").shape[0] == 10
    assert closing.ohlcv_of(closing.record_bars(T0, ix[-1]), "SI=F") is None


def _fake_row(df, target, *, issued_at=None, through=None, ohlcv=None):
    """A stand-in for the engines: a deterministic function of exactly the inputs."""
    from pipeline import ledger
    s = df[target]
    verdict = {"valuation": {"fvo": float(s.mean()), "pct": float(s.iloc[-1]), "state": "FAIR"},
               "direction": "neutral", "signal": "FAIR", "horizon_days": 10,
               "action": {"label": "NO CALL"}}
    if ohlcv is not None:
        verdict["valuation"]["pct"] += float(ohlcv["Close"].sum())
    return ledger.read_row(verdict=verdict, target=target, ticker="GC=F", asof=df["DATE"].iloc[-1],
                           price=float(s.iloc[-1]), panel=df.attrs.get("panel_fingerprint"),
                           issued_at=issued_at, issued_by="close")


def test_a_kept_read_replays_identically_after_the_source_revises(gh, order, monkeypatch):
    monkeypatch.setattr(closing, "closing_row", _fake_row)
    p = _prints_panel()
    data_store.save("panel", p, background=False, seen=T0)
    issued = pd.Timestamp("2026-12-01 22:45", tz="UTC")
    through = closing.closed_through(issued)
    row = _fake_row(closing.record_panel(issued, through), "Gold", issued_at=issued)
    data_store.save("reads", pd.DataFrame([row]), background=False)
    rev = p.copy()
    rev.iloc[-2:, 0] += 3.0                                  # the source revises after the Read
    data_store.save("panel", rev, background=False, seen=T0 + pd.Timedelta(days=1))
    _restart(gh)
    kept = data_store.archived("reads").iloc[-1]
    assert replay.differences(kept, replay.replay(kept)) == {}
    check = replay.nightly_check(T0 + pd.Timedelta(days=1))
    assert not check["mismatch"] and "identical" in check["message"]


def test_a_record_that_no_longer_reproduces_the_read_fails_the_check(gh, order, monkeypatch):
    monkeypatch.setattr(closing, "closing_row", _fake_row)
    p = _prints_panel()
    data_store.save("panel", p, background=False, seen=T0)
    issued = pd.Timestamp("2026-12-01 22:45", tz="UTC")
    row = _fake_row(closing.record_panel(issued, closing.closed_through(issued)), "Gold", issued_at=issued)
    row["fvo"] += 0.5                                        # what was kept is not what the record gives
    data_store.save("reads", pd.DataFrame([row]), background=False)
    check = replay.nightly_check(T0 + pd.Timedelta(days=1))
    assert check["mismatch"] and "fvo" in check["message"]


def test_the_check_rotates_through_the_last_runs_reads(gh):
    from core.config import VERSION
    held = pd.DataFrame({"target": ["A", "B", "C", "A"], "issued_by": ["close"] * 4,
                         "version": [VERSION] * 3 + ["0.0.1"],
                         "issued_at": pd.to_datetime(["2026-12-02"] * 3 + ["2026-12-03"], utc=True),
                         "date": pd.to_datetime(["2026-12-01"] * 4)})
    picked = {replay.pick(held, pd.Timestamp("2026-12-05", tz="UTC"), on=pd.Timestamp("2026-12-05") + pd.Timedelta(days=d))["target"]
              for d in range(3)}
    assert picked == {"A", "B", "C"}
    assert replay.pick(held[held["version"] != VERSION], pd.Timestamp("2026-12-05", tz="UTC")) is None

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


# ── waiting for the source's final bars ──────────────────────────────────────
from core.config import GLOBAL_MACRO_MAP                            # noqa: E402

_NYSE = [n for n, t in GLOBAL_MACRO_MAP.items() if "." not in t and not t.startswith("^")][:40]


def _session_panel(last, printed_last):
    """300 sessions of 40 NYSE-listed inputs, all printed, then ``last`` with the first
    ``printed_last`` printed (a weekday holiday leaves the row in, nothing printed)."""
    days = pd.bdate_range(end=pd.Timestamp(last) - pd.Timedelta(days=1), periods=300).append(
        pd.DatetimeIndex([pd.Timestamp(last)]))
    vals = pd.DataFrame(1.0, index=range(len(days)), columns=_NYSE)
    df = pd.concat([pd.DataFrame({"DATE": days}), vals], axis=1)
    mask = pd.DataFrame(True, index=df.index, columns=_NYSE)
    mask.iloc[-1] = [i < printed_last for i in range(len(_NYSE))]
    df.attrs = {"printed": pack_mask(mask), "source": "live"}
    return df


def test_the_source_gap_is_not_settled_and_a_full_session_is():
    assert len(_NYSE) == 40
    day = pd.Timestamp("2026-12-18")
    assert closing.session_coverage(_session_panel(day, 10), day) == (10, 40, False)
    assert closing.session_coverage(_session_panel(day, 38), day) == (38, 40, True)


def test_a_market_holiday_is_settled_without_waiting():
    day = pd.Timestamp("2025-12-25")                                 # NYSE shut
    printed, n_open, settled = closing.session_coverage(_session_panel(day, 0), day)
    assert (printed, n_open, settled) == (0, 0, True)


def test_a_session_missing_from_the_frame_is_not_settled():
    df = _session_panel(pd.Timestamp("2026-12-17"), 40)
    assert closing.session_coverage(df, pd.Timestamp("2026-12-18"))[2] is False


def test_the_run_pulls_again_until_the_final_bars_are_posted():
    day = pd.Timestamp("2026-12-18")
    pulls = iter([(None, "timeout"), (_session_panel(day, 12), None), (_session_panel(day, 39), None)])
    slept = []
    df, settled = closing.wait_for_source(_session_panel(day, 10), day, fetch=lambda: next(pulls),
                                          sleep=slept.append)
    assert settled and closing.session_coverage(df, day)[0] == 39
    assert slept == [900.0, 900.0, 900.0]


def test_the_run_stops_waiting_when_its_time_is_spent():
    day = pd.Timestamp("2026-12-18")
    slept = []
    df, settled = closing.wait_for_source(_session_panel(day, 10), day,
                                          fetch=lambda: (_session_panel(day, 11), None), sleep=slept.append)
    assert not settled and closing.session_coverage(df, day)[0] == 11
    assert len(slept) == int(closing.SOURCE_WAIT_FOR / closing.SOURCE_WAIT) == 12


def test_a_settled_session_does_not_wait():
    day = pd.Timestamp("2026-12-18")
    df, settled = closing.wait_for_source(_session_panel(day, 40), day,
                                          fetch=lambda: pytest.fail("pulled"), sleep=lambda s: pytest.fail("slept"))
    assert settled


# ── closes rebuilt from hourly bars ──────────────────────────────────────────
def test_the_missing_closes_are_asked_for_and_kept_as_one_row():
    day = pd.Timestamp("2026-12-18")
    df = _session_panel(day, 10)
    asked = {}

    def closes(want, d):
        asked.update(want)
        return {n: 1.5 for n in want}

    rebuilt = closing.rebuild_closes(df, day, closes=closes)
    assert sorted(asked) == sorted(_NYSE[10:])
    assert list(rebuilt.index) == [day] and rebuilt.shape == (1, 30)
    from data.fetcher import with_fills
    assert closing.session_coverage(with_fills(df, rebuilt), day) == (40, 40, True)


def test_a_failed_hourly_read_rebuilds_nothing():
    day = pd.Timestamp("2026-12-18")

    def closes(want, d):
        raise ValueError("rate limited")

    assert closing.rebuild_closes(_session_panel(day, 10), day, closes=closes) is None


def test_a_backup_run_does_not_wait_for_closes_already_rebuilt():
    day = pd.Timestamp("2026-12-18")
    fills = pd.DataFrame([{n: 1.5 for n in _NYSE[10:]}], index=pd.DatetimeIndex([day], name="DATE"))
    df, settled = closing.wait_for_source(_session_panel(day, 10), day, fills=fills,
                                          fetch=lambda: pytest.fail("pulled"), sleep=lambda s: pytest.fail("slept"))
    assert settled


def test_the_read_says_how_many_inputs_were_rebuilt():
    df = _session_panel(pd.Timestamp("2026-12-18"), 40)
    df.attrs["hourly"] = {"A": ["2026-12-18"], "B": ["2026-12-18", "2026-12-17"], "C": ["2026-12-17"]}
    assert closing.read_note(df, "SPY", pd.Timestamp("2026-12-18")) == \
        "2 inputs' closes rebuilt from hourly bars (no daily bar posted)"
    assert closing.read_note(df, "BTC-USD", pd.Timestamp("2026-12-16")) == closing.CRYPTO_NOTE
    # The scheduled 22:31 UTC run reads a crypto bar 22.5 hours old; a late run, a complete one.
    assert closing.read_note(df, "BTC-USD", pd.Timestamp("2026-12-16"), pd.Timestamp("2026-12-16T22:31Z")) \
        == "24x7: read 22.5 hours into the UTC day's bar"
    assert closing.read_note(df, "BTC-USD", pd.Timestamp("2026-12-16"), pd.Timestamp("2026-12-17T02:50Z")) \
        == closing.CRYPTO_NOTE


def test_the_wait_ends_before_the_closed_session_moves_on():
    day = pd.Timestamp("2026-12-22")
    # a scheduled run, just after the cut: the full three hours
    assert closing.wait_budget(day, pd.Timestamp("2026-12-23 01:30", tz="UTC")) == pd.Timedelta(hours=3)
    # a run by hand at 20:03 UTC: the session moves on at 22:30, so the wait stops at 22:15
    assert closing.wait_budget(day, pd.Timestamp("2026-12-23 20:03", tz="UTC")) == pd.Timedelta(minutes=132)
    assert closing.wait_budget(day, pd.Timestamp("2026-12-23 22:20", tz="UTC")) == pd.Timedelta(0)
    assert closing.closed_through(pd.Timestamp("2026-12-23 22:14", tz="UTC")) == day


def test_the_growth_line_warns_past_its_marks(monkeypatch, capsys):
    from data import store
    monkeypatch.setattr(store, "growth", lambda: {"files": 3, "created": 50 * 1024, "rewritten": 25 * 1024,
                                                  "repo_mb": 12.0, "day": "2026-12-24"})
    closing.report_growth()
    out = capsys.readouterr().out
    assert "store wrote 3 files, 75 KB (25 KB rewriting kept months); repository 12.0 MB" in out
    assert "::warning::" not in out
    monkeypatch.setattr(store, "growth", lambda: {"files": 200, "created": 0, "rewritten": 5 * 2**20,
                                                  "repo_mb": 900.0, "day": "2026-12-24"})
    closing.report_growth()
    out = capsys.readouterr().out
    assert out.count("::warning::") == 2


def test_the_wait_polls_keep_nothing(monkeypatch):
    import inspect
    assert "keep=False" in inspect.getsource(closing.main)

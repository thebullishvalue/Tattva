"""The data's home (data/store.py), the archive merge (data.fetcher) and the
ledger (pipeline.ledger), against a fake GitHub that keeps the contents API's
rules: a file is replaced only by naming the sha it holds."""
import base64
import json

import numpy as np
import pandas as pd
import pytest

from data import fetcher, store
from pipeline import ledger


class _Resp:
    def __init__(self, code, content=b""):
        self.status_code, self.content = code, content

    def json(self):
        return json.loads(self.content)


class FakeGitHub:
    """Files by path, with GitHub's sha check on every write."""

    def __init__(self):
        self.files: dict[str, bytes] = {}
        self.puts = 0
        self.down = False

    @staticmethod
    def _path(url):
        return url.split("/contents/", 1)[1]

    def get(self, url, headers=None, params=None, timeout=None):
        if self.down:
            raise store.requests.ConnectionError("down")
        p = self._path(url)
        if headers["Accept"].endswith("raw"):
            return _Resp(200, self.files[p]) if p in self.files else _Resp(404)
        kids = [{"name": k[len(p) + 1:], "type": "file", "sha": store.blob_sha(v)}
                for k, v in self.files.items() if k.startswith(p + "/") and "/" not in k[len(p) + 1:]]
        return _Resp(200, json.dumps(kids).encode()) if kids else _Resp(404)

    def put(self, url, headers=None, json=None, timeout=None):
        p = self._path(url)
        have = self.files.get(p)
        if have is not None and json.get("sha") != store.blob_sha(have):
            return _Resp(409 if json.get("sha") else 422)
        if have is None and json.get("sha"):
            return _Resp(409)
        data = base64.b64decode(json["content"])
        self.files[p] = data
        self.puts += 1
        return _Resp(201, (b'{"content": {"sha": "%s"}}' % store.blob_sha(data).encode()))


@pytest.fixture
def gh(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "MIRROR_DIR", tmp_path / "mirror")
    fake = FakeGitHub()
    store.configure(repo="o/tattva-data", token="t", http=fake)
    yield fake
    store.wait()
    store.configure(repo=None, token=None)
    store._state.clear()


def _restart(fake):
    """A fresh server process: nothing in memory, the same repository."""
    store.wait()
    store._state.clear()
    store.configure(repo="o/tattva-data", token="t", http=fake)


def _panel(days=45, seed=1, cols=("Gold", "Copper", "VIX")):
    rng = np.random.default_rng(seed)
    ix = pd.bdate_range("2026-10-01", periods=days, name="DATE")
    return pd.DataFrame(rng.normal(100, 1, (days, len(cols))), index=ix, columns=list(cols))


def test_a_restart_restores_exactly_what_was_saved(gh):
    p = _panel()
    months = store.save("panel", p, background=False)
    assert months == ["2026-10", "2026-11", "2026-12"]
    _restart(gh)
    back = store.archived("panel")
    pd.testing.assert_frame_equal(back, store._tidy_panel(p), check_freq=False)


def test_only_the_months_that_changed_are_uploaded(gh):
    p = _panel()
    store.save("panel", p.iloc[:-1], background=False)
    n = gh.puts
    assert store.save("panel", p.iloc[:-1], background=False) == []        # nothing new
    assert store.save("panel", p, background=False) == ["2026-12"]        # one new session
    assert gh.puts == n + 1


def test_a_revised_print_is_kept_beside_the_first(gh):
    p = _panel()
    t0, t1 = pd.Timestamp("2026-12-01 10:00", tz="UTC"), pd.Timestamp("2026-12-02 10:00", tz="UTC")
    store.save("panel", p, background=False, seen=t0)
    revised = p.copy()
    revised.loc[revised.index[3], "Gold"] += 5.0                     # the source now reads a past print differently
    assert store.save("panel", revised, background=False, seen=t1) == ["2026-10"]
    _restart(gh)
    assert store.archived("panel")["Gold"].iloc[3] == revised["Gold"].iloc[3]          # the newest is used
    assert store.archived("panel", asof=t0)["Gold"].iloc[3] == p["Gold"].iloc[3]       # what a run at t0 read
    assert store.archived("panel", asof=t0 - pd.Timedelta(hours=1)).empty              # nothing seen yet
    v = store.versions("panel")
    assert len(v[(v["DATE"] == p.index[3]) & (v["series"] == "Gold")]) == 2
    assert len(v) == p.notna().sum().sum() + 1


def test_the_same_values_again_write_nothing_and_a_revert_is_a_version(gh):
    p = _panel()
    t0 = pd.Timestamp("2026-12-01", tz="UTC")
    store.save("panel", p, background=False, seen=t0)
    assert store.save("panel", p, background=False) == []
    rev = p.copy()
    rev.loc[rev.index[3], "Gold"] += 5.0
    store.save("panel", rev, background=False, seen=t0 + pd.Timedelta(days=1))
    assert store.save("panel", p, background=False, seen=t0 + pd.Timedelta(days=2)) == ["2026-10"]
    assert store.archived("panel")["Gold"].iloc[3] == p["Gold"].iloc[3]
    assert store.archived("panel", asof=t0 + pd.Timedelta(days=1))["Gold"].iloc[3] == rev["Gold"].iloc[3]


def test_a_month_from_before_versions_reads_as_known_from_the_start(gh):
    p = _panel()
    legacy = (p.rename_axis(index="DATE", columns="series").stack().rename("value").reset_index())
    import io
    for m in ("2026-10", "2026-11", "2026-12"):
        part = legacy[legacy["DATE"].dt.strftime("%Y-%m") == m]
        b = io.BytesIO()
        part.to_parquet(b, index=False)
        gh.files[f"archive/panel/{m}.parquet"] = b.getvalue()
    _restart(gh)
    pd.testing.assert_frame_equal(store.archived("panel", asof="2000-01-01"), store._tidy_panel(p),
                                  check_freq=False)
    rev = p.copy()
    rev.loc[rev.index[-1], "Gold"] += 1.0
    assert store.save("panel", rev, background=False) == ["2026-12"]   # the one change, as a version
    _restart(gh)
    assert store.archived("panel")["Gold"].iloc[-1] == rev["Gold"].iloc[-1]
    assert store.archived("panel", asof="2000-01-01")["Gold"].iloc[-1] == p["Gold"].iloc[-1]


def test_a_print_fills_a_cell_the_store_had_none_for(gh):
    p = _panel()
    gap = p.copy()
    gap.loc[gap.index[5], "Copper"] = np.nan                       # a series that had not posted yet
    store.save("panel", gap, background=False)
    assert store.save("panel", p, background=False) == ["2026-10"]
    _restart(gh)
    assert store.archived("panel")["Copper"].iloc[5] == p["Copper"].iloc[5]


def test_two_servers_saving_the_same_month_keep_both(gh):
    p = _panel(cols=("Gold", "Copper"))
    store.save("panel", p.iloc[:30], background=False)
    a_state = dict(store._state)                              # server A, as it stood
    _restart(gh)
    store.archived("panel")
    store.save("panel", p.iloc[:35], background=False)       # server B adds five sessions
    store._state.clear()
    store._state.update(a_state)                              # server A, still on the old sha
    p2 = p.iloc[:30].copy()
    p2["Silver"] = 1.0                                        # A has a column B lacks
    store.save("panel", p2, background=False)
    assert store._state["panel"].error is None
    _restart(gh)
    back = store.archived("panel")
    assert len(back) == 35 and "Silver" in back.columns


def test_an_unreachable_repository_saves_nothing_blind(gh):
    gh.down = True
    assert store.archived("panel") is None
    assert store.save("panel", _panel(), background=False) == []
    assert gh.puts == 0
    assert store.status()["error"]


def test_no_settings_means_no_store():
    store.configure(repo=None, token=None)
    assert store.store() is None
    assert store.archived("panel") is None
    assert store.status() == {"kept": False}


# ── The archive merge ───────────────────────────────────────────────────────

def _live(prints: pd.DataFrame, source="live") -> pd.DataFrame:
    """A model matrix as _assemble_dataset returns it: filled values, the print mask in attrs."""
    vals = prints.ffill()
    out = vals.copy()
    out.insert(0, "DATE", out.index)
    out = out.reset_index(drop=True)
    out.attrs = {"source": source, "stale_backfills": {},
                 "printed": fetcher.pack_mask(prints.notna())}
    return out


@pytest.fixture
def order(monkeypatch):
    monkeypatch.setattr(fetcher, "_canonical_order", lambda: ["Gold", "Copper", "VIX", "Zinc"])
    monkeypatch.setattr(fetcher, "CATALOGUE_TARGETS", {"Gold": "GC=F", "Zinc": "ZNC=F"})


def test_the_merge_rebuilds_the_live_frame_from_an_older_archive(order):
    p = _panel(days=60)
    live = _live(p)
    got = fetcher._merge_archive(_live(p.iloc[-20:]), p.iloc[:-5], p.index[0])
    a, b = live.drop(columns="DATE").to_numpy(), got.drop(columns="DATE").to_numpy()
    assert np.array_equal(a, b) and list(got.columns) == list(live.columns)
    assert got.attrs["archive"]["revisions"] == {}


def test_the_newest_print_is_used_and_an_old_revision_is_counted(order):
    p = _panel(days=60)
    rev = p.copy()
    rev.iloc[-3, 0] += 1.0                                   # two sessions back: still settling
    rev.iloc[-10, 0] += 1.0                                  # nine back: unusual
    got = fetcher._merge_archive(_live(rev.iloc[-20:]), p.iloc[:-1], p.index[0])
    assert got["Gold"].iloc[-3] == rev["Gold"].iloc[-3]
    assert got["Gold"].iloc[-10] == rev["Gold"].iloc[-10]
    assert got.attrs["archive"]["revisions"] == {"Gold": 1}


def test_a_session_the_pull_lacks_keeps_the_stored_print(order):
    p = _panel(days=60)
    rev = p.copy()
    rev.iloc[-2, 1] = np.nan                                 # the pull has no Copper print that session
    got = fetcher._merge_archive(_live(rev.iloc[-20:]), p.iloc[:-1], p.index[0])
    assert got["Copper"].iloc[-2] == p["Copper"].iloc[-2]


def test_a_column_the_pull_missed_is_carried_and_named(order):
    p = _panel(days=60)
    live = _live(p.iloc[-20:].drop(columns=["Copper"]))
    got = fetcher._merge_archive(live, p.iloc[:-5], p.index[0])
    assert "Copper" in got.columns
    assert got.attrs["archive"]["carried"] == {"Copper": str(p.index[-6].date())}
    assert got.attrs["stale_backfills"] == {}                # not a rebuilt series: the same prints


def test_a_column_quiet_since_before_the_pull_is_kept_unflagged(order):
    p = _panel(days=60, cols=("Gold", "Copper", "Zinc"))
    p.loc[p.index[30]:, "Zinc"] = np.nan                   # the series stopped
    got = fetcher._merge_archive(_live(p.iloc[-20:].drop(columns=["Zinc"])), p.iloc[:-5], p.index[0])
    assert "Zinc" in got.columns and got.attrs["archive"]["carried"] == {}


def test_the_archive_alone_is_served_when_the_pull_fails(order):
    p = _panel(days=60)
    got = fetcher._merge_archive(None, p.iloc[:-5], p.index[0])
    assert got.attrs["source"] == "archive" and len(got) == 55


def test_a_weekend_print_carried_into_monday_is_kept():
    ix = pd.DatetimeIndex(["2019-10-25", "2019-10-28", "2019-10-29"], name="DATE")
    vals = pd.DataFrame({"G-Sec": [20.0, 20.1, 20.2]}, index=ix)     # 20.1 came from Sunday's session
    printed = pd.DataFrame({"G-Sec": [True, False, True]}, index=ix)
    df = vals.copy()
    df.insert(0, "DATE", ix)
    df = df.reset_index(drop=True)
    df.attrs = {"printed": fetcher.pack_mask(printed)}
    assert fetcher._prints(df)["G-Sec"].tolist() == [20.0, 20.1, 20.2]


# ── The ledger ──────────────────────────────────────────────────────────────

def _row(date="2026-12-14", signal="HOLD", price=100.0, issued="2026-12-14T10:00:00Z", target="Gold"):
    return ledger.read_row(
        verdict={"signal": signal, "direction": "neutral", "licensed": False, "horizon_days": 10,
                 "valuation": {"fvo": 0.2, "pct": 1.5, "state": "FAIR"}, "action": {"label": "Hold"}},
        target=target, ticker="GC=F", asof=pd.Timestamp(date), price=price, panel="abc",
        issued_at=pd.Timestamp(issued))


def test_a_read_is_kept_once_and_a_later_read_of_the_session_replaces_it(gh, monkeypatch):
    monkeypatch.setattr(ledger, "_seen", {})
    assert ledger.record(_row(), "live")
    store.wait()
    assert not ledger.record(_row(issued="2026-12-14T11:00:00Z"), "live")   # the same Read
    assert ledger.record(_row(price=101.0, issued="2026-12-14T12:00:00Z"), "cache")
    store.wait()
    _restart(gh)
    kept = ledger.history("Gold")
    assert len(kept) == 1 and kept["price"].iloc[0] == 101.0


def test_a_read_is_not_kept_from_a_stale_pull_or_for_an_older_session(gh, monkeypatch):
    monkeypatch.setattr(ledger, "_seen", {})
    assert not ledger.record(_row(), "stale-snapshot")
    assert not ledger.record(_row(), "archive")
    assert not ledger.record(_row(target="AAPL"), "live")                 # not a catalogue target
    assert ledger.record(_row(date="2026-12-15", issued="2026-12-15T10:00:00Z"), "live")
    store.wait()
    assert not ledger.record(_row(date="2026-12-14", issued="2026-12-15T11:00:00Z"), "live")


def test_the_data_home_note_says_where_and_what():
    from ui.tabs.tab_diagnostics import data_home_note
    assert "Nothing is kept" in data_home_note({"kept": False})
    note = data_home_note({"kept": True, "repo": "o/tattva-data", "path": "archive", "error": None,
                           "saved_at": pd.Timestamp("2026-12-15 08:00", tz="UTC"),
                           "kinds": {"panel": {"months": 144, "first": "2015-01", "last": "2026-12"},
                                     "reads": {"rows": 1}}})
    assert "144 months" in note and "1 Read in" in note and "13:30 IST" in note
    assert "failed" in data_home_note({"kept": True, "repo": "o/r", "path": "a", "error": "GitHub answered 403"})


def test_the_archive_writes_its_months_days_and_counts_in_words():
    from core.config import ALL_TARGETS
    from pipeline.freshness import freshness
    from pipeline.prep import DATE_COL
    from ui.tabs.tab_diagnostics import data_home_note
    kept = {"kept": True, "repo": "o/tattva-data", "path": "archive", "error": None,
            "kinds": {"panel": {"months": 144, "first": "2015-01", "last": "2026-12"}, "reads": {"rows": 2}}}
    note = data_home_note(kept)
    assert "Jan 2015 to Dec 2026" in note and "2015-01" not in note
    one = data_home_note({**kept, "kinds": {"panel": {"months": 1, "first": "2026-12", "last": "2026-12"},
                                            "reads": {"rows": 1}}})
    assert "1 month of the panel, Dec 2026," in one
    target = next(iter(ALL_TARGETS))
    days = pd.bdate_range(end="2026-12-14", periods=10)
    df = pd.DataFrame({DATE_COL: days.strftime("%d-%m-%Y"), target: range(100, 110)})
    df.attrs = {"source": "archive", "archive": {"through": "2026-12-12", "carried": {"US10Y": "2026-12-11"},
                                                 "revisions": {"BRENT": 3, "DXY": 1}}}
    _, notes = freshness(df, target, today=pd.Timestamp("2026-12-15").date())
    body = " ".join(n["body"] for n in notes)
    assert "through 12 Dec 2026" in body and "(last print 11 Dec 2026)" in body and "2026-12-1" not in body
    assert "1 predictor was missing" in body and "Its history" in body and "returns it fills" in body
    assert "4 settled prints now read differently" in body and "(s)" not in body


# ── The closing run's Reads ─────────────────────────────────────────────────

def test_a_closing_read_outranks_the_apps_read_of_the_session(gh, monkeypatch):
    monkeypatch.setattr(ledger, "_seen", {})
    assert ledger.record(_row(issued="2026-12-15T13:00:00Z"), "live")
    store.wait()
    close = _row(price=99.0, issued="2026-12-15T22:31:00Z")
    close["issued_by"] = "close"
    assert ledger.record_closing([close], "live") == ["2026-12"]
    # A later app Read of the same session does not replace the closing one.
    assert not ledger.record(_row(price=98.0, issued="2026-12-15T23:00:00Z"), "live")
    later_app = store.KINDS["reads"].combine(store.archived("reads"),
                                            pd.DataFrame([_row(price=98.0, issued="2026-12-15T23:00:00Z")]))
    assert later_app["price"].iloc[0] == 99.0 and later_app["issued_by"].iloc[0] == "close"
    _restart(gh)
    kept = ledger.history("Gold")
    assert len(kept) == 1 and kept["issued_by"].iloc[0] == "close" and kept["price"].iloc[0] == 99.0


def test_a_rerun_of_the_same_night_writes_nothing(gh):
    close = _row(issued="2026-12-15T22:31:00Z")
    close["issued_by"] = "close"
    assert ledger.record_closing([close], "live") == ["2026-12"]
    again = dict(close, issued_at=pd.Timestamp("2026-12-15T23:40:00Z"))
    assert ledger.record_closing([again], "live") == []
    assert ledger.record_closing([close], "stale-snapshot") == []


def test_the_first_closing_read_of_a_session_stands(gh):
    close = _row(issued="2026-12-16T02:50:00Z")
    close["issued_by"] = "close"
    assert ledger.record_closing([close], "live") == ["2026-12"]
    # The backup run, hours later, reads revised prints and comes to a different Read.
    later = dict(close, price=97.0, issued_at=pd.Timestamp("2026-12-16T12:42:00Z"))
    other = dict(_row(issued="2026-12-16T12:42:00Z"), target="Silver", issued_by="close")
    assert ledger.record_closing([later, other], "live") == ["2026-12"]
    _restart(gh)
    kept = ledger.history("Gold")
    assert len(kept) == 1 and kept["price"].iloc[0] == close["price"]
    assert kept["issued_at"].iloc[0] == pd.Timestamp("2026-12-16T02:50:00Z")
    assert len(ledger.history("Silver")) == 1      # a target no run had written is filled


def test_merging_two_overlapping_runs_keeps_the_first_closing_read():
    # Neither run saw the other's Reads, so the merge itself must keep the first.
    first = dict(_row(price=99.0, issued="2026-12-16T02:50:00Z"), issued_by="close")
    second = dict(_row(price=97.0, issued="2026-12-16T12:42:00Z"), issued_by="close")
    app = _row(price=98.0, issued="2026-12-16T13:00:00Z")
    for a, b in ((first, second), (second, first)):
        out = store.KINDS["reads"].combine(pd.DataFrame([a, app]), pd.DataFrame([b]))
        assert len(out) == 1 and out["price"].iloc[0] == 99.0


def test_a_row_from_before_the_closing_run_counts_as_the_apps():
    old = _row()
    del old["issued_by"], old["note"]
    tidy = store.KINDS["reads"].tidy(pd.DataFrame([old]))
    assert tidy["issued_by"].iloc[0] == "app"


# ── Is the closing run still running? ──────────────────────────────────────

def _held(dates_by):
    rows = []
    for d, by in dates_by:
        r = _row(date=d, issued=f"{d}T22:31:00Z")
        r["issued_by"] = by
        rows.append(r)
    return store.KINDS["reads"].tidy(pd.DataFrame(rows))


def test_no_warning_before_the_first_closing_read_or_while_it_runs():
    assert ledger.closing_lag(_held([("2026-12-15", "app")]), today="2026-12-30") is None
    lag = ledger.closing_lag(_held([("2026-12-15", "close")]), today="2026-12-17")   # one missed night
    assert lag["behind"] == 2 and ledger.closing_notice(lag) is None


def test_a_stopped_closing_run_is_said_on_every_page():
    held = _held([("2026-12-11", "close"), ("2026-12-16", "app")])     # app Reads do not count
    lag = ledger.closing_lag(held, today="2026-12-16")
    assert lag["last"] == pd.Timestamp("2026-12-11") and lag["behind"] == 3
    note = ledger.closing_notice(lag)
    assert note["kind"] == "warning" and "11 Dec 2026" in note["body"] and "TATTVA_STORE_TOKEN" in note["body"]


# ── Versions across servers and through the fetch ──────────────────────────

def test_two_servers_revising_the_same_month_keep_every_version(gh):
    p = _panel(cols=("Gold", "Copper"))
    t0 = pd.Timestamp("2026-12-01", tz="UTC")
    store.save("panel", p, background=False, seen=t0)
    a_state = dict(store._state)                              # server A, as it stood
    _restart(gh)
    store.archived("panel")
    b = p.copy()
    b.loc[b.index[-2], "Gold"] += 1.0
    store.save("panel", b, background=False, seen=t0 + pd.Timedelta(hours=1))   # B revises
    store._state.clear()
    store._state.update(a_state)                              # A, on the old sha, revises again later
    a = p.copy()
    a.loc[a.index[-2], "Gold"] += 2.0
    store.save("panel", a, background=False, seen=t0 + pd.Timedelta(hours=2))
    assert store._state["panel"].error is None
    _restart(gh)
    assert store.archived("panel")["Gold"].iloc[-2] == a["Gold"].iloc[-2]
    assert store.archived("panel", asof=t0 + pd.Timedelta(hours=1))["Gold"].iloc[-2] == b["Gold"].iloc[-2]
    v = store.versions("panel")
    assert len(v[(v["DATE"] == p.index[-2]) & (v["series"] == "Gold")]) == 3


def test_the_dataset_uses_and_keeps_the_newest_print(gh, order, monkeypatch):
    p = _panel(days=60)
    t0 = pd.Timestamp("2026-12-01", tz="UTC")
    store.save("panel", p.iloc[:-1], background=False, seen=t0)
    _restart(gh)
    rev = p.copy()
    rev.iloc[-3, 0] += 1.0
    monkeypatch.setattr(fetcher, "_assemble_dataset", lambda *a, **k: (_live(rev.iloc[-20:]), None))
    df, err = fetcher.fetch_commodity_dataset(p.index[0], p.index[-1])
    store.wait()
    assert err is None and df["Gold"].iloc[-3] == rev["Gold"].iloc[-3]
    _restart(gh)
    assert store.archived("panel").loc[p.index[-3], "Gold"] == rev["Gold"].iloc[-3]
    assert store.archived("panel", asof=t0).loc[p.index[-3], "Gold"] == p["Gold"].iloc[-3]


def test_a_read_is_graded_on_final_values():
    ix = pd.bdate_range("2026-12-01", periods=15, name="DATE")
    prints = pd.DataFrame({"Gold": np.arange(100.0, 115.0)}, index=ix)
    kept = pd.DataFrame({"target": ["Gold", "Gold", "Gold"], "date": [ix[0], ix[2], ix[10]],
                         "price": [99.0, 102.0, 110.0], "horizon": [10.0, 10.0, 10.0],
                         "direction": ["bullish", "bearish", "bullish"]})
    g = ledger.graded(kept, prints)
    assert g["final"].tolist() == [100.0, 102.0, 110.0]        # the final print, not the draft the Read saw
    assert g["after_pct"].iloc[0] == pytest.approx(10.0)       # 100 -> 110 over ten sessions
    assert g["hit"].iloc[0] is True and g["hit"].iloc[1] is False
    assert np.isnan(g["after_pct"].iloc[2]) and g["hit"].iloc[2] is None   # still pending


# ── A series the source rescaled (a split) ────────────────────────────────

def test_a_rescaled_series_is_found_and_a_revision_is_not(order):
    p = _panel(days=60)
    live = p.iloc[-20:].copy()
    live["Gold"] = live["Gold"] / 2.0                        # a 2-for-1 split, applied to all history
    live.iloc[-3:, 1] += 0.5                                 # Copper: a revision of the last sessions
    assert fetcher._rescaled(_live(live), p.iloc[:-1]) == {"Gold": 0.5}


def test_a_rescaled_series_is_read_over_the_whole_window(gh, order, monkeypatch):
    p = _panel(days=60)
    store.save("panel", p.iloc[:-1], background=False, seen=pd.Timestamp("2026-12-01", tz="UTC"))
    _restart(gh)
    split = p.copy()
    split["Gold"] = split["Gold"] / 2.0
    calls = []

    def pull(start, end, force=False):
        calls.append(pd.Timestamp(start))
        return _live(split[split.index >= pd.Timestamp(start)]), None
    monkeypatch.setattr(fetcher, "_assemble_dataset", pull)
    monkeypatch.setattr(fetcher, "ARCHIVE_OVERLAP_DAYS", 30)
    df, err = fetcher.fetch_commodity_dataset(p.index[0], p.index[-1])
    store.wait()
    assert len(calls) == 2 and calls[1] == p.index[0]          # the short pull, then the whole window
    assert np.allclose(df["Gold"].to_numpy(), split["Gold"].to_numpy())   # one scale, no jump
    assert df.attrs["archive"]["rescaled"] == {"Gold": 0.5}
    _restart(gh)
    assert np.allclose(store.archived("panel")["Gold"].to_numpy(), split["Gold"].iloc[:-1].to_numpy())


def test_a_rescaled_series_is_carried_on_its_old_scale_when_the_whole_window_fails(gh, order, monkeypatch):
    p = _panel(days=60)
    store.save("panel", p.iloc[:-1], background=False, seen=pd.Timestamp("2026-12-01", tz="UTC"))
    _restart(gh)
    split = p.copy()
    split["Gold"] = split["Gold"] / 2.0
    short = pd.Timestamp(p.index[-1]) - pd.Timedelta(days=40)

    def pull(start, end, force=False):
        return (_live(split[split.index >= pd.Timestamp(start)]), None) if pd.Timestamp(start) > short else (None, "429")
    monkeypatch.setattr(fetcher, "_assemble_dataset", pull)
    monkeypatch.setattr(fetcher, "ARCHIVE_OVERLAP_DAYS", 30)
    df, err = fetcher.fetch_commodity_dataset(p.index[0], p.index[-1])
    store.wait()
    gold = df["Gold"].to_numpy()
    assert np.allclose(gold[:-1], p["Gold"].iloc[:-1].to_numpy())   # the stored scale throughout
    assert "Gold" in df.attrs["archive"]["carried"]


def test_a_poll_that_must_not_save_does_not_save_after_a_failed_rescale_pull(gh, order, monkeypatch):
    # The closing run polls with keep=False. A local named ``keep`` used to
    # overwrite that on this path, so the poll was written to the record.
    p = _panel(days=60)
    store.save("panel", p.iloc[:-1], background=False, seen=pd.Timestamp("2026-12-01", tz="UTC"))
    _restart(gh)
    split = p.copy()
    split["Gold"] = split["Gold"] / 2.0
    short = pd.Timestamp(p.index[-1]) - pd.Timedelta(days=40)

    def pull(start, end, force=False):
        return (_live(split[split.index >= pd.Timestamp(start)]), None) if pd.Timestamp(start) > short else (None, "429")
    monkeypatch.setattr(fetcher, "_assemble_dataset", pull)
    monkeypatch.setattr(fetcher, "ARCHIVE_OVERLAP_DAYS", 30)
    saved = []
    monkeypatch.setattr(store, "save", lambda *a, **k: saved.append(a))
    df, _ = fetcher._fetch_panel(p.index[0], p.index[-1], keep=False)
    assert df is not None and not saved


# ── Source errors: a print that jumps and snaps straight back ─────────────

def _walk(days=300, cols=("A", "B", "C", "D", "E"), seed=7):
    rng = np.random.default_rng(seed)
    ix = pd.bdate_range("2025-01-01", periods=days, name="DATE")
    return pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, 0.005, (days, len(cols))), axis=0)),
                        index=ix, columns=list(cols))


def test_a_print_that_snaps_back_is_set_aside():
    p = _walk()
    bad = p.copy()
    bad.iloc[200, 0] *= 0.82                                 # -18% for one session, as USD/ZAR on 15 Nov 2024
    df = _live(bad)
    out = fetcher.screen_glitches(df)
    assert out.attrs["glitches"]["set_aside"] == [("A", str(p.index[200].date()))]
    assert out["A"].iloc[200] == bad["A"].iloc[199]          # the previous print carried
    assert out["A"].iloc[201] == bad["A"].iloc[201]
    assert not fetcher.unpack_mask(out.attrs["printed"], out.index)["A"].iloc[200]
    assert df["A"].iloc[200] == bad["A"].iloc[200]           # the input is untouched


def test_a_move_that_stays_or_a_market_that_moves_together_is_kept():
    p = _walk()
    moved = p.copy()
    moved.iloc[200:, 1] *= 0.82                              # a real fall: it does not come back
    moved.iloc[150, :4] *= 0.85                              # four series lurch and recover together
    out = fetcher.screen_glitches(_live(moved))
    assert "glitches" not in out.attrs
    assert out["B"].iloc[200] == moved["B"].iloc[200]


def test_a_real_move_on_a_market_wide_session_is_kept():
    # 16 Mar 2020: US utilities fell 11% and recovered it the next day, on a
    # session when over half the panel moved beyond five times its usual day.
    names = tuple(f"S{i}" for i in range(20))
    p = _walk(cols=names)
    p.iloc[200:, 1:13] *= 0.9                               # twelve of twenty fall and stay down
    p.iloc[200, 0] *= 0.89                                  # one falls and comes straight back
    out = fetcher.screen_glitches(_live(p))
    assert "glitches" not in out.attrs and out["S0"].iloc[200] == p["S0"].iloc[200]
    q = _walk(cols=names)
    q.iloc[200, 0] *= 0.89                                  # the same print on an ordinary day
    assert fetcher.screen_glitches(_live(q)).attrs["glitches"]["set_aside"] == [("S0", str(q.index[200].date()))]


def test_the_newest_print_is_only_named():
    p = _walk()
    p.iloc[-1, 2] *= 0.7
    out = fetcher.screen_glitches(_live(p))
    assert out.attrs["glitches"] == {"set_aside": [], "unconfirmed": [("C", str(p.index[-1].date()))]}
    assert out["C"].iloc[-1] == p["C"].iloc[-1]


def test_the_screen_and_the_rescale_are_said_in_words():
    from core.config import ALL_TARGETS
    from pipeline.freshness import freshness
    from pipeline.prep import DATE_COL
    target = next(iter(ALL_TARGETS))
    days = pd.bdate_range(end="2026-12-14", periods=10)
    df = pd.DataFrame({DATE_COL: days.strftime("%d-%m-%Y"), target: range(100, 110)})
    df.attrs = {"source": "live", "archive": {"rescaled": {"UUP": 0.5}},
                "glitches": {"set_aside": [("USD/ZAR", "2026-12-08"), ("USD/VND", "2019-03-04")],
                             "unconfirmed": [("Copper", "2026-12-14")]}}
    _, notes = freshness(df, target, today=pd.Timestamp("2026-12-15").date())
    titles = {n["title"] for n in notes}
    body = " ".join(n["body"] for n in notes)
    assert {"Source errors set aside", "A newest print looks out of line", "The source rescaled a series"} <= titles
    assert "USD/ZAR (08 Dec 2026)" in body and "USD/VND" not in body          # only the recent stretch
    assert "UUP (x0.5)" in body and "Copper (14 Dec 2026)" in body and "1 print jumped" in body


# ── 3.9.3: growth guard ─────────────────────────────────────────────────────

def test_a_write_that_would_lose_a_stored_version_is_refused(gh, monkeypatch):
    store.save("panel", _panel(), background=False, seen=pd.Timestamp("2026-12-01", tz="UTC"))
    puts = gh.puts
    real = store.KINDS["panel"]
    lossy = store.Kind("panel", real.tidy, lambda held, ours: real.tidy(ours), real.dates, real.describe,
                       versioned=True)       # a combine that forgets what was stored
    monkeypatch.setitem(store.KINDS, "panel", lossy)
    p = _panel(); p.iloc[-1] += 1
    assert store.save("panel", p, background=False) == []
    assert gh.puts == puts
    assert "stored versions would be dropped" in store.status()["error"]


def test_a_kept_read_is_never_dropped():
    kind = store.KINDS["reads"]
    held = kind.tidy(pd.DataFrame([{"date": "2026-12-22", "target": "Gold", "issued_by": "close",
                                    "issued_at": "2026-12-23"}]))
    assert store._keeps(kind, held, held.iloc[0:0]) == "1 kept Reads would be dropped"
    assert store._keeps(kind, held, held) is None


def test_rewrites_past_the_daily_budget_are_refused_and_named(gh, monkeypatch):
    monkeypatch.setattr(store, "_written", store._Written())
    store.save("panel", _panel(), background=False)                 # creates: not counted
    assert store.written()["rewritten"] == 0 and store.written()["created"] > 0
    monkeypatch.setattr(store, "REWRITE_BUDGET", 1)                  # any rewrite is over it
    p = _panel(); p.iloc[-1] += 1
    puts = gh.puts
    store.save("panel", p, background=False)
    assert gh.puts == puts and "refused to keep the history small" in store.status()["error"]


def test_growth_reports_the_repository_size(gh, monkeypatch):
    gh.size_kb = 2048
    monkeypatch.setattr(store.GitHubStore, "size_kb", lambda self: gh.size_kb)
    g = store.growth()
    assert g["repo_mb"] == 2.0 and set(g) >= {"files", "created", "rewritten"}


def test_the_fetch_keeps_nothing_when_told_not_to(gh, monkeypatch):
    store.save("panel", _panel(days=30), background=False)
    full = _panel(days=45)
    live = full.reset_index()
    live.attrs = {"source": "live"}
    monkeypatch.setattr(fetcher, "_assemble_dataset", lambda *a, **k: (live.copy(), None))
    puts = gh.puts
    df, _ = fetcher._fetch_panel(full.index[0], full.index[-1], keep=False)
    store.wait()
    assert df is not None and gh.puts == puts
    fetcher._fetch_panel(full.index[0], full.index[-1])
    store.wait()
    assert gh.puts > puts

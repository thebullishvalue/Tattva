"""What a person meets: the desk board, addresses, shared runs, and a target with no new price."""

import numpy as np
import pandas as pd
import pytest

from core.config import VALUATION_SINCE, VERSION
from data import store
from data.fetcher import pack_mask
from pipeline import address, desk, ledger, results
from pipeline.prep import FEED_STOPPED_AFTER, FeedStopped, prepare


# ── A target with no print of its own ──────────────────────────────────────

def _frame(missing: int, n=1700, target="Bitcoin"):
    rng = np.random.default_rng(3)
    dates = pd.bdate_range(end="2026-12-24", periods=n)
    names = [target, "SPY", "TLT", "GLD", "EEM"]
    df = pd.DataFrame({c: 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n))) for c in names})
    mask = pd.DataFrame(True, index=df.index, columns=names)
    if missing:
        df.loc[n - missing:, target] = df[target].iloc[n - missing - 1]
        mask.loc[n - missing:, target] = False
    df.insert(0, "DATE", dates)
    df.attrs = {"printed": pack_mask(mask), "panel_fingerprint": "f"}
    return df


def test_the_calendar_ends_at_the_targets_own_last_print():
    full, short = prepare(_frame(0), "Bitcoin"), prepare(_frame(1), "Bitcoin")
    assert full.calendar[-1] == pd.Timestamp("2026-12-24") and full.report["carried_tail"] == 0
    assert short.calendar[-1] == pd.Timestamp("2026-12-23") and short.report["carried_tail"] == 1


def test_a_feed_that_stopped_is_not_valued():
    prepare(_frame(FEED_STOPPED_AFTER), "Bitcoin")
    with pytest.raises(FeedStopped, match="no print since"):
        prepare(_frame(FEED_STOPPED_AFTER + 1), "Bitcoin")
    kept = prepare(_frame(FEED_STOPPED_AFTER + 1), "Bitcoin", stopped_ok=True)      # the study grades its past
    assert len(kept.calendar) == 1700 - FEED_STOPPED_AFTER - 1


def test_freshness_counts_from_the_targets_own_print():
    from pipeline.freshness import freshness
    status, _ = freshness(_frame(1), "Bitcoin", today=pd.Timestamp("2026-12-24").date())
    assert status["as_of"] == pd.Timestamp("2026-12-23") and status["label"] == "1D BEHIND"


def test_a_late_target_is_rebuilt_even_when_the_session_is_settled():
    from pipeline.closing import rebuild_closes
    df, asked = _frame(1), {}

    def closes(want, day):
        asked.update(want)
        return dict.fromkeys(want, 1.0)

    out = rebuild_closes(df, pd.Timestamp("2026-12-24"), closes=closes, only=["Bitcoin"])
    assert list(asked) == ["Bitcoin"] and list(out.columns) == ["Bitcoin"]


# ── Reads made on the session before's price ───────────────────────────────

def _read(target, date, price, fvo=-1.0, state="CHEAP", version=VERSION, **kw):
    return {"target": target, "date": pd.Timestamp(date), "price": price, "fvo": fvo, "pct": 1.0,
            "state": state, "licensed": False, "signal": "HOLD", "version": version,
            "issued_by": "close", "direction": 1, **kw}


def test_a_read_on_a_carried_price_is_told_from_one_whose_price_did_not_move():
    days = pd.to_datetime(["2026-12-22", "2026-12-23", "2026-12-24"])
    prints = pd.DataFrame({"Bitcoin": [90.0, 100.0, 110.0], "Cotton": [50.0, 50.0, 51.0]}, index=days)
    kept = pd.DataFrame([_read("Bitcoin", days[2], 100.0), _read("Bitcoin", days[1], 100.0),
                         _read("Cotton", days[1], 50.0)])
    assert ledger.on_carried_price(kept, prints).tolist() == [True, False, False]


# ── The board ──────────────────────────────────────────────────────────────

def test_a_change_is_only_shown_between_versions_that_value_alike():
    kept = pd.DataFrame([
        _read("Gold", "2026-12-23", 10.0, 0.0, "FAIR"), _read("Gold", "2026-12-24", 11.0),
        _read("Silver", "2026-12-23", 10.0, 0.0, "FAIR", version="3.8.1"), _read("Silver", "2026-12-24", 11.0),
        _read("Bitcoin", "2026-12-23", 10.0, 0.0, "FAIR"), _read("Bitcoin", "2026-12-24", 10.0)])
    b = desk.board(kept).set_index("target")
    assert b.loc["Gold", "changed"] and b.loc["Gold", "price_chg"] == pytest.approx(10.0)
    assert not b.loc["Silver", "changed"] and np.isnan(b.loc["Silver", "d_fvo"])
    assert b.loc["Bitcoin", "no_price"] and not b.loc["Bitcoin", "changed"]
    s = desk.summary(b.reset_index())
    assert (s["n"], s["priced"], s["cheap"], s["changed"]) == (3, 2, 2, 1)


def test_versions_compare_from_the_last_change_of_valuation():
    assert desk.comparable("3.8.1", "3.8.1") and not desk.comparable("3.8.1", VERSION)
    assert desk.comparable(VALUATION_SINCE, VERSION) and not desk.comparable(None, None)


def test_the_board_links_every_target_and_escapes_it():
    from ui.desk import board_html, target_link
    out = board_html(desk.board(pd.DataFrame([_read("S&P 500", "2026-12-24", 1.0)])))
    assert 'href="./?target=S%26P%20500"' in out and "S&amp;P 500</a>" in out and "first Read" in out
    assert target_link("Gold", "Paper").endswith("&theme=paper") and "theme" not in target_link("Gold", "Slate")


def test_an_empty_ledger_has_no_board():
    assert desk.board(None).empty and desk.summary(desk.board(None)) == {}


# ── Addresses ──────────────────────────────────────────────────────────────

@pytest.mark.parametrize("text, expected", [
    ("gold", ("catalogue", "Gold")), ("S&P 500", ("catalogue", "S&P 500")),
    ("reliance.ns", ("india", "RELIANCE.NS")), ("US:aapl", ("us", "AAPL")),
    ("AAPL", None), ("", None), (None, None), ("<script>.NS", None), ("US:", None), ("US:A/../B", None)])
def test_an_address_is_one_of_three_forms_or_refused(text, expected):
    assert address.parse(text) == expected


def test_addresses_round_trip():
    assert address.parse(address.of("Gold")) == ("catalogue", "Gold")
    assert address.parse(address.of("Reliance", "RELIANCE.NS", "india")) == ("india", "RELIANCE.NS")
    assert address.parse(address.of("Apple", "AAPL", "us")) == ("us", "AAPL")


# ── Shared runs ────────────────────────────────────────────────────────────

def test_a_run_is_shared_only_on_the_same_inputs():
    df = _frame(0)
    base = results.key("k", df, None, today="2026-12-24")
    assert results.key("k", df.copy(), None, today="2026-12-24") == base
    ticked = df.copy()
    ticked.iloc[-1, 1] += 0.01
    bars = pd.DataFrame({"Close": [1.0]})
    others = [results.key("k", ticked, None, today="2026-12-24"), results.key("k", df, bars, today="2026-12-24"),
              results.key("k", df, None, today="2026-12-25"), results.key("j", df, None, today="2026-12-24")]
    assert base not in others and len(set(others)) == 4


def test_the_oldest_run_is_let_go(monkeypatch):
    monkeypatch.setattr(results, "_held", type(results._held)())
    for i in range(results.MAX_RESULTS + 1):
        results.put(str(i), {"i": i})
    assert results.get("0") is None and results.get("1") == {"i": 1}


def test_a_small_figure_is_made_once():
    made = []
    for _ in range(2):
        assert results.memo("test-memo", lambda: made.append(1) or 7) == 7
    assert len(made) == 1


# ── What was made faster says the same ─────────────────────────────────────

def test_analogs_are_picked_as_the_plain_loop_picks_them():
    from analytics.analogs import select_analogs_theiler
    rng = np.random.default_rng(0)
    for _ in range(300):
        n = int(rng.integers(1, 120))
        scores, gap, top = rng.random(n), int(rng.integers(0, 12)), int(rng.integers(1, 15))
        at = np.sort(rng.choice(300, n, replace=False))
        plain = []
        for i in np.argsort(scores)[::-1]:
            if len(plain) < top and all(abs(at[i] - at[j]) >= gap for j in plain):
                plain.append(int(i))
        assert select_analogs_theiler(scores, top, gap, at).tolist() == plain


def test_months_are_split_as_their_text_splits_them():
    days = pd.bdate_range("2025-11-20", "2026-02-10")
    kind = store.KINDS["panel"]
    tidy = kind.tidy(pd.DataFrame({"DATE": days, "series": "Gold", "value": np.arange(len(days), dtype=float),
                                   "seen": pd.Timestamp("2026-12-24", tz="UTC")}))
    got = store._by_month(kind, tidy)
    text = kind.dates(tidy).strftime("%Y-%m")
    assert list(got) == ["2025-11", "2025-12", "2026-01", "2026-02"]
    for m, part in got.items():
        pd.testing.assert_frame_equal(part, kind.tidy(tidy[text == m]))


def test_the_tape_reads_prints_not_carried_rows(monkeypatch):
    from ui import components
    df = pd.DataFrame({"DATE": pd.bdate_range("2026-12-22", periods=4), "SPY": [100.0, 102.0, 102.0, 102.0]})
    mask = pd.DataFrame({"SPY": [True, True, False, False]})
    df.attrs = {"printed": pack_mask(mask)}
    drawn = []
    monkeypatch.setattr(components.st, "markdown", lambda text, **kw: drawn.append(text))
    monkeypatch.setattr(components.st, "html", lambda text, **kw: drawn.append(text), raising=False)
    components.render_ticker(df, ("SPY",))
    assert "2.00%" in "".join(drawn) and "0.00%" not in "".join(drawn).replace("2.00%", "")


# ── Universe ───────────────────────────────────────────────────────────────

def test_universe_stands_under_overview():
    import ast
    import os
    with open(os.path.join(os.path.dirname(os.path.dirname(__file__)), "app.py"), encoding="utf-8") as f:
        tree = ast.parse(f.read())
    pages = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                 and getattr(n.targets[0], "id", "") == "PAGES")
    assert [(group, title) for group, title, *_ in pages[:2]] == [("", "Overview"), ("", "Universe")]


@pytest.mark.parametrize("connected, error, says", [
    (False, None, "none connected"), (True, "HTTP 500", "could not be read"), (True, None, "not kept a Read yet")])
def test_a_missing_board_says_why(monkeypatch, connected, error, says):
    from ui.tabs import tab_universe
    monkeypatch.setattr(tab_universe, "render_desk", lambda **kw: False)
    monkeypatch.setattr(tab_universe.data_store, "store", lambda: object() if connected else None)
    monkeypatch.setattr(tab_universe.data_store, "status", lambda: {"error": error})
    drawn = []
    monkeypatch.setattr(tab_universe, "render_empty_state", lambda title, body, **kw: drawn.append(body))
    tab_universe.render_universe_tab()
    assert len(drawn) == 1 and says in drawn[0]


# ── What was removed stays removed ─────────────────────────────────────────

def test_no_target_is_read_from_a_sheet():
    import os
    import subprocess
    from core.config import CATALOGUE_TARGETS
    assert all(CATALOGUE_TARGETS.values()) and len(CATALOGUE_TARGETS) == 26
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    found = subprocess.run(["git", "grep", "-lE", r"docs\.google\.com/spreadsheets/d/[A-Za-z0-9_-]{20}"],
                           cwd=root, capture_output=True, text=True).stdout
    assert found == ""


def test_a_retired_series_does_not_return_from_the_archive():
    from data import fetcher
    days = pd.DatetimeIndex(pd.bdate_range("2026-10-01", periods=40), name="DATE")
    arch = pd.DataFrame({"Gold": np.linspace(1, 2, 40), "Jeera": np.linspace(5, 6, 40)}, index=days)
    got = fetcher._merge_archive(None, arch, days[0])
    assert "Gold" in got.columns and "Jeera" not in got.columns

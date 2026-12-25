"""
Tattva — the closing run: every catalogue target's Read, after every market has closed.
तत्त्व (Tattva) — "Principle / Essence"

The ledger (``pipeline/ledger.py``) kept only the Reads someone happened to
open in the app, at whatever moment they opened them: a record whose rows were
chosen by attention and timed by chance cannot be graded. This run writes the
record proper: once a session, after the US futures settle and before Asia
opens (04:01 IST, 22:31 UTC, weekdays), it builds the panel, runs every
catalogue target through the same engines and the same verdict the Overview
uses (``pipeline.verdict.compute_verdict``), and keeps each Read as the
session's closing Read (``issued_by = "close"``), in one commit. The panel's
settled sessions are saved by the same fetch.

Crypto never closes: its Read is taken about 22.5 hours into the UTC day's bar,
and the row says so (``note``).

A Read is kept only for a session every market has closed: the newest UTC day
at least 22.5 hours old (``closed_through``). On schedule that is the day just
ending; started by hand at any other hour it is the last day already closed
everywhere, never the session Asia, or US futures after their evening reopen,
is still trading (a run at 09:45 IST dated every Read to the new day, with US
targets carrying the previous settle into it).

    python -m pipeline.closing            # needs TATTVA_STORE_REPO and TATTVA_STORE_TOKEN

Exit status: 0 when every target's Read was kept (or was already kept) and the
nightly replay matched, 1 when the panel or any target failed or a save did not
land, 2 when no data repository is configured or it cannot be read, 3 when a
kept Read did not come back identical from its stored inputs (``pipeline.replay``).

Every Read is computed from the store, not from the live frames: the run keeps
the panel's prints and each target's bars, then reads them back as they stood
at that moment (``record_panel``), so any kept Read can be rebuilt exactly. ``.github/workflows/closing.yml``
runs it on schedule.
"""

from __future__ import annotations

import os
import sys
import time

os.environ.setdefault("NUMBA_CACHE_DIR", os.path.join(os.path.expanduser("~"), ".cache", "tattva", "numba"))

import pandas as pd

from core.config import (ALL_TARGETS, CATALOGUE_TARGETS, EPOCH, GLOBAL_MACRO_MAP, INDEX_TARGETS_MAP,
                         MACRO_SYMBOLS_YF, VERSION)
from core.logger_config import console
from data import store
from data.calendars import panel_session_matrix, resolve_exchange
from data.fetcher import (
    _merge_archive,
    _panel_fingerprint,
    _fetch_panel,
    _prints,
    fetch_ohlcv,
    is_yfinance_ticker,
    pack_mask,
    screen_glitches,
    unpack_mask,
    with_fills,
)
from pipeline import ledger
from pipeline.prep import FeedStopped, config_for, fetch_window, prepare
from pipeline.run import run_prepared
from pipeline.verdict import breadth_at, compute_verdict, mula_asof
from engines.mula.valuation import (MIN_PRINTS, PANEL_MIN_COVERAGE, PANEL_MIN_PRINTS,
                                    SESSION_SPARSE_FRACTION)

CRYPTO_NOTE = "24x7: the UTC day's bar, complete when read"


def crypto_note(asof, issued_at=None) -> str:
    """When a crypto Read was taken in its UTC day's bar: hours in, or complete."""
    if issued_at is None:
        return CRYPTO_NOTE
    when = pd.Timestamp(issued_at)
    when = when.tz_localize("UTC") if when.tzinfo is None else when.tz_convert("UTC")
    hours = (when - pd.Timestamp(asof).normalize().tz_localize("UTC")) / pd.Timedelta(hours=1)
    return CRYPTO_NOTE if hours >= 24 else f"24x7: read {hours:.1f} hours into the UTC day's bar"

#: How long after a UTC day begins every market has closed it: US futures
#: settle by 22:00 UTC (21:00 in US summer time), Asia and India hours earlier,
#: and a crypto bar is 22.5 hours old at the scheduled run.
CLOSE_AFTER = pd.Timedelta(hours=22, minutes=30)


def closed_through(now: pd.Timestamp | None = None) -> pd.Timestamp:
    """The newest session every market has closed, as a naive date."""
    now = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    now = now.tz_localize("UTC") if now.tzinfo is None else now.tz_convert("UTC")
    return (now - CLOSE_AFTER).tz_localize(None).normalize()


def settled_panel(df: pd.DataFrame, through: pd.Timestamp) -> pd.DataFrame:
    """``df`` without the sessions after ``through``, its print mask cut to match."""
    keep = (pd.to_datetime(df["DATE"]).dt.normalize() <= through).to_numpy()
    if keep.all():
        return df
    out = df.loc[keep].copy()
    mask = unpack_mask((df.attrs or {}).get("printed"), df.index)
    if mask is not None:
        out.attrs["printed"] = pack_mask(mask.loc[keep])
    out.attrs["closed_through"] = str(through.date())
    return out


# ── Waiting for the source ──────────────────────────────────────────────────
# Yahoo takes a finished session's daily bar away for some hours and then posts
# the final one. Measured on 21-22 Dec 2026: 196 of 201 inputs carried Monday's
# bar mid-session, 185 at 21:45 UTC, 178 at 23:45, 51 at 01:45 (every ETF,
# crypto coin and non-US index gone; futures, currencies and US indices kept),
# and 188 again by 04:15. GitHub starts the scheduled run one to five hours late,
# straight into that gap: the runs of 18 and 19 Dec saw 53 of 210, Mūla
# withheld the session as an incomplete fetch, and every Read was dated one
# session early. So the run measures the closed session the way Mūla's gate
# does (printed among the instruments whose venue was open) and, while it falls
# short, waits and pulls again. When the wait is spent it keeps the prints but
# no Read, rather than re-issue the session before; the backup run follows.

#: Pause between pulls while the closed session is incomplete at the source.
SOURCE_WAIT = pd.Timedelta(minutes=15)

#: How long the run waits for the source in all before keeping what it has.
#: The gap measured closed by about 03:30 UTC; the workflow allows for this.
SOURCE_WAIT_FOR = pd.Timedelta(hours=3)

#: The wait ends at least this long before the closed session would move on.
#: A Read's session is ``closed_through(issued_at)`` when it is replayed, so a
#: Read issued after the cut moved could never come back identical.
CUT_MARGIN = pd.Timedelta(minutes=15)


def wait_budget(through: pd.Timestamp, now: pd.Timestamp, wait_for=SOURCE_WAIT_FOR) -> pd.Timedelta:
    """``wait_for``, cut so the wait ends ``CUT_MARGIN`` before ``closed_through`` passes ``through``."""
    moves = pd.Timestamp(through).tz_localize("UTC") + pd.Timedelta(days=1) + CLOSE_AFTER
    now = now.tz_localize("UTC") if now.tzinfo is None else now.tz_convert("UTC")
    return max(pd.Timedelta(0), min(wait_for, moves - CUT_MARGIN - now))


def _session_state(df: pd.DataFrame, through: pd.Timestamp):
    """(names, admitted, venue open, printed) on ``through``; None if the session is absent."""
    dates = pd.to_datetime(df["DATE"]).dt.normalize()
    mask = unpack_mask((df.attrs or {}).get("printed"), df.index)
    if mask is None or not (dates == through).any():
        return None
    names = [c for c in mask.columns if c != "DATE"]
    upto = mask.loc[(dates <= through).to_numpy(), names]
    row = mask.loc[(dates == through).to_numpy(), names].iloc[-1].to_numpy(dtype=bool)
    admitted = (upto.sum(axis=0) >= MIN_PRINTS).to_numpy()
    venue = panel_session_matrix(names, [through])[0]
    return names, admitted, venue, row


def session_coverage(df: pd.DataFrame, through: pd.Timestamp) -> tuple[int, int, bool]:
    """(printed, open, settled) for the session ``through`` in ``df``.

    The rules are Mūla's on that one row. Of the admitted instruments
    (``MIN_PRINTS`` prints so far) whose venue was in session, the session is
    complete when at least ``PANEL_MIN_COVERAGE`` printed and at least
    ``PANEL_MIN_PRINTS`` in number, and a market holiday when fewer than
    ``SESSION_SPARSE_FRACTION`` of the admitted had a venue open (Christmas Day:
    36 of 210). Either is settled: there is nothing more to wait for. Only a
    short session with its venues open, the source's overnight gap, is not.
    A session absent from ``df`` counts as nothing printed.
    """
    state = _session_state(df, through)
    if state is None:
        return 0, 0, False
    _, admitted, venue, row = state
    n_open = int((admitted & venue).sum())
    n_printed = int((admitted & venue & row).sum())
    complete = n_printed >= PANEL_MIN_COVERAGE * n_open and n_printed >= PANEL_MIN_PRINTS
    holiday = n_open < SESSION_SPARSE_FRACTION * int(admitted.sum())
    return n_printed, n_open, bool(complete or holiday)


def unprinted(df: pd.DataFrame, through: pd.Timestamp) -> list[str]:
    """The series whose venue was open on ``through`` and that have no print on it."""
    state = _session_state(df, through)
    if state is None:
        return []
    names, _, venue, row = state
    return [n for n, v, p in zip(names, venue, row) if v and not p]


#: Panel series name -> yfinance ticker, as the panel is built.
SERIES_TICKERS = {**GLOBAL_MACRO_MAP, **MACRO_SYMBOLS_YF, **INDEX_TARGETS_MAP, **ALL_TARGETS}


def rebuild_closes(df: pd.DataFrame, through: pd.Timestamp, closes=None, only=None) -> pd.DataFrame | None:
    """The missing closes of ``through`` from the source's hourly bars, as a one-row wide frame.

    ``closes`` is ``data.hourly.session_closes`` (a test passes its own);
    ``only`` limits the work to those series. None
    when nothing could be rebuilt.
    """
    if closes is None:
        from data.hourly import session_closes as closes
    want = {n: SERIES_TICKERS[n] for n in unprinted(df, through)
            if n in SERIES_TICKERS and (only is None or n in only)}
    if not want:
        return None
    try:
        got = closes(want, through)
    except Exception as e:  # noqa: BLE001 - no rebuilt close is no Read, as before
        print(f"closing: hourly bars could not be read ({type(e).__name__}: {e})", file=sys.stderr)
        return None
    if not got:
        return None
    return pd.DataFrame([got], index=pd.DatetimeIndex([through], name="DATE"))


def wait_for_source(df, through, *, fetch, fills=None, sleep=None, wait=SOURCE_WAIT, wait_for=SOURCE_WAIT_FOR):
    """Pull again every ``wait`` until ``through`` is settled or ``wait_for`` is spent.

    ``fetch()`` returns ``(df, err)`` like ``_fetch_panel``; a failed pull keeps
    the last good frame. ``fills`` are the closes already rebuilt from hourly
    bars (by an earlier run of the night): the session is measured with them,
    so a backup run does not wait again for bars the source never posted.
    Returns the newest frame (without the fills) and whether it is settled.
    """
    sleep = sleep or time.sleep
    printed, n_open, complete = session_coverage(with_fills(df, fills), through)
    waited = pd.Timedelta(0)
    while not complete and waited + wait <= wait_for:
        print(f"closing: {through:%Y-%m-%d} has {printed} of {n_open} open instruments printed at the "
              f"source; waiting {int(wait.total_seconds() // 60)} min for its final bars "
              f"({int(waited.total_seconds() // 60)} of {int(wait_for.total_seconds() // 60)} min spent)")
        sleep(wait.total_seconds())
        waited += wait
        got, err = fetch()
        if got is not None and str((got.attrs or {}).get("source")) in ("live", "cache"):
            df = got
        else:
            print(f"closing: pull failed while waiting ({err}); keeping the last one", file=sys.stderr)
        printed, n_open, complete = session_coverage(with_fills(df, fills), through)
    if complete:
        print(f"closing: {through:%Y-%m-%d} settled at the source, {printed} of {n_open} open instruments printed")
    else:
        print(f"closing: {through:%Y-%m-%d} still incomplete after {int(waited.total_seconds() // 60)} min "
              f"({printed} of {n_open})", file=sys.stderr)
    return df, complete


# ── The record: what the closing run reads is what it keeps ────────────────
# The closing run stores the panel's prints and each target's bars, then
# computes every Read from the store's view as of that moment, never from the
# live frames directly. A Read's inputs are therefore exactly the stored
# values seen by its ``issued_at``, and ``pipeline.replay`` rebuilds them at
# any later time, whatever the source has revised since.

OHLCV_FIELDS = ("Open", "High", "Low", "Close", "Adj Close", "Volume", "Dividends", "Stock Splits")


def ohlcv_wide(bars: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Targets' bars as one wide frame, a column per ``"<ticker>|<field>"``."""
    parts = []
    for ticker, b in bars.items():
        if b is None or b.empty:
            continue
        ix = pd.DatetimeIndex(b.index)
        f = b.copy()
        f.index = (ix.tz_localize(None) if ix.tz is not None else ix).normalize()
        f = f[[c for c in OHLCV_FIELDS if c in f.columns]].apply(pd.to_numeric, errors="coerce")
        f.columns = [f"{ticker}|{c}" for c in f.columns]
        parts.append(f[~f.index.duplicated(keep="last")])
    return pd.concat(parts, axis=1) if parts else pd.DataFrame()


def ohlcv_of(wide: pd.DataFrame | None, ticker: str | None) -> pd.DataFrame | None:
    """One target's bars from the wide frame, as ``fetch_ohlcv`` shapes them; None without any."""
    if wide is None or wide.empty or not ticker:
        return None
    cols = [c for c in wide.columns if c.split("|", 1)[0] == ticker]
    if not cols:
        return None
    f = wide[cols].dropna(how="all")
    f.columns = [c.split("|", 1)[1] for c in cols]
    f = f[[c for c in OHLCV_FIELDS if c in f.columns]]
    f.index = pd.DatetimeIndex(f.index, name="Date")
    return f if not f.empty else None


def record_panel(asof, through: pd.Timestamp) -> pd.DataFrame | None:
    """The model matrix built from the stored prints seen by ``asof``, through ``through``,
    with the closes rebuilt from hourly bars seen by then where no print exists."""
    prints = store.archived("panel", asof=asof)
    if prints is None or prints.empty:
        return None
    df = _merge_archive(None, prints, pd.Timestamp(EPOCH))
    if df is None or df.empty:
        return None
    df = with_fills(df, store.archived("hourly", asof=asof))
    df = screen_glitches(settled_panel(df, through))
    df.attrs["source"] = "record"
    df.attrs["panel_fingerprint"] = _panel_fingerprint(df.set_index("DATE"))
    return df


def record_bars(asof, through: pd.Timestamp) -> pd.DataFrame | None:
    """Every target's stored bars seen by ``asof``, through ``through``, wide."""
    wide = store.archived("ohlcv", asof=asof)
    return None if wide is None else wide[wide.index <= through]


def _upto(ohlcv: pd.DataFrame | None, through: pd.Timestamp) -> pd.DataFrame | None:
    if ohlcv is None or ohlcv.empty:
        return ohlcv
    ix = pd.DatetimeIndex(ohlcv.index)
    ix = ix.tz_localize(None) if ix.tz is not None else ix
    return ohlcv[(ix.normalize() <= through)]


_FETCH = object()


def closing_row(df: pd.DataFrame, target: str, *, issued_at: pd.Timestamp | None = None,
                through: pd.Timestamp | None = None, ohlcv=_FETCH) -> dict:
    """The closing Read of ``target`` on the panel ``df``: the app's run and verdict, as a ledger row.

    ``ohlcv`` is the target's own bars (None: it has none); left out, they are
    fetched live, bounded by ``through`` the way ``settled_panel`` bounds the panel.
    """
    prep = prepare(df, target)
    ticker = CATALOGUE_TARGETS.get(target)
    if ohlcv is _FETCH:
        ohlcv = None
        if is_yfinance_ticker(ticker):
            ohlcv = fetch_ohlcv([ticker], *fetch_window()).get(ticker)
            if through is not None:
                ohlcv = _upto(ohlcv, through)
    res = run_prepared(prep, df, ohlcv=ohlcv)
    horizon = config_for(target).forecast_horizon
    verdict = compute_verdict(signal=res.signal, target=target, horizon=horizon, prep=prep,
                              swayam_daily=res.swayam_daily, swayam_native_last=res.swayam_native_last,
                              edges=res.edges,
                              precedent_summary=res.precedent_summary,
                              precedent_skill=res.precedent_skill)
    asof = mula_asof(res.signal, prep)
    if asof is None:
        raise RuntimeError(f"{target}: Mūla published no valuation row")
    return ledger.read_row(
        verdict=verdict, target=target, ticker=prep.report.get("ticker") or ticker, asof=asof,
        price=(res.signal or {}).get("actual"), panel=(df.attrs or {}).get("panel_fingerprint"),
        swayam_breadth=breadth_at(res.swayam_daily, asof), precedent=res.precedent_summary,
        issued_at=issued_at, issued_by="close", note=read_note(df, ticker, asof, issued_at))


def read_note(df: pd.DataFrame, ticker: str | None, asof, issued_at=None) -> str | None:
    """The row's ``note``: crypto's read time, and how many inputs of the session were
    rebuilt from hourly bars (``data.hourly``) because the source posted no daily bar."""
    parts = [crypto_note(asof, issued_at)] if resolve_exchange(ticker) == "CRYPTO" else []
    day = f"{pd.Timestamp(asof):%Y-%m-%d}"
    n = sum(day in days for days in ((df.attrs or {}).get("hourly") or {}).values())
    if n:
        parts.append(f"{n} inputs' closes rebuilt from hourly bars (no daily bar posted)")
    return "; ".join(parts) or None


GROWTH_WARN_MB = 2.0      # a night writes ~0.1 MB; more than this is worth a look


def report_growth() -> None:
    """One line on what this run added to the data repository's history, and its size; a
    GitHub warning annotation when either is past its mark (the run still succeeds)."""
    try:
        g = store.growth()
    except Exception as e:  # noqa: BLE001 - a report must not fail the run
        print(f"closing: store growth not measured ({type(e).__name__})", file=sys.stderr)
        return
    wrote = (g["created"] + g["rewritten"]) / 2**20
    size = "size unknown" if g["repo_mb"] is None else f"repository {g['repo_mb']:.1f} MB"
    print(f"closing: store wrote {g['files']} files, {wrote * 1024:.0f} KB "
          f"({g['rewritten'] / 1024:.0f} KB rewriting kept months); {size}")
    if wrote > GROWTH_WARN_MB:
        print(f"::warning::The closing run added {wrote:.1f} MB to the data repository's history "
              f"(a night is ~0.1 MB). Look for a write that repeats.")
    if g["repo_mb"] is not None and g["repo_mb"] > store.REPO_WARN_MB:
        print(f"::warning::The data repository is {g['repo_mb']:.0f} MB "
              f"(GitHub recommends under 1 GB).")


def main(targets=None) -> int:
    console.enabled = True
    store.configure()
    if store.store() is None:
        print("closing: no data repository (set TATTVA_STORE_REPO and TATTVA_STORE_TOKEN)", file=sys.stderr)
        return 2
    if store.archived("panel") is None or store.archived("reads") is None:
        print(f"closing: the data repository cannot be read ({store.status().get('error')})", file=sys.stderr)
        return 2

    t0 = time.monotonic()
    df, err = _fetch_panel(*fetch_window())      # the source's prints, unscreened: what the store keeps
    source = str((df.attrs or {}).get("source")) if df is not None else None
    if df is None or source not in ("live", "cache"):
        print(f"closing: no live panel ({err or source}); no Read is kept from a stale panel", file=sys.stderr)
        store.wait()
        return 1
    store.wait()                                   # the fetch's own save of settled sessions
    through = closed_through(pd.Timestamp.now(tz="UTC"))
    fills = store.archived("hourly")
    df, settled = wait_for_source(df, through, fills=fills,
                                  wait_for=wait_budget(through, pd.Timestamp.now(tz="UTC")),
                                  fetch=lambda: _fetch_panel(*fetch_window(), force=True, keep=False))
    store.wait()
    targets = list(targets or CATALOGUE_TARGETS)
    # A settled session can still lack a TARGET's bar: nine in ten instruments
    # settle it, and on 24 Dec 2026 the missing tenth held every crypto coin.
    late = [t for t in unprinted(with_fills(df, fills), through) if t in targets]
    if not settled or late:
        rebuilt = rebuild_closes(with_fills(df, fills), through, only=None if not settled else late)
        if rebuilt is not None:
            store.save("hourly", rebuilt, background=False)
            fills = store.archived("hourly")
            printed, n_open, settled = session_coverage(with_fills(df, fills), through)
            print(f"closing: {rebuilt.shape[1]} closes of {through:%Y-%m-%d} rebuilt from hourly bars; "
                  f"{printed} of {n_open} open instruments now printed"
                  + ("" if settled else ", still short"))
    newest = pd.to_datetime(df["DATE"]).max()
    cut = settled_panel(df, through)
    print(f"closing: live panel {cut.shape[0]} sessions x {cut.shape[1] - 1} series, "
          f"{time.monotonic() - t0:.0f}s; closed through {through:%Y-%m-%d}"
          + (f" (left out the open session {newest:%Y-%m-%d})" if newest > through else ""))

    # Keep what this run reads, then read only what was kept.
    bars = {}
    for target in targets:
        ticker = CATALOGUE_TARGETS.get(target)
        if is_yfinance_ticker(ticker) and ticker not in bars:
            got = _upto(fetch_ohlcv([ticker], *fetch_window()).get(ticker), through)
            if got is not None and not got.empty:
                bars[ticker] = got
    kept_panel = store.save("panel", _prints(cut), background=False)
    kept_bars = store.save("ohlcv", ohlcv_wide(bars), background=False) if bars else []
    if store.status().get("error"):
        print(f"closing: the record did not land ({store.status()['error']}); no Read is kept",
              file=sys.stderr)
        return 1
    print(f"closing: kept panel months {kept_panel or 'none new'}, bars months "
          f"{(kept_bars[:3] + ['...'] if len(kept_bars) > 3 else kept_bars) or 'none new'}")

    if not settled:
        # Every Read would fall back to the session before, already kept by the
        # night before: re-issuing it adds nothing and replaces a Read made in
        # time. The prints are kept; the 05:31 UTC run tries again.
        print(f"closing: no Read kept; {through:%Y-%m-%d} is left to the next run")
        report_growth()
        return 0

    issued_at = pd.Timestamp.now(tz="UTC")
    if closed_through(issued_at) != through:
        print(f"closing: the closed session moved past {through:%Y-%m-%d} during the run; no Read kept "
              f"(a Read issued now would replay as of {closed_through(issued_at):%Y-%m-%d})", file=sys.stderr)
        report_growth()
        return 0
    rec = record_panel(issued_at, through)
    wide = record_bars(issued_at, through)
    if rec is None:
        print("closing: the stored record is empty; no Read is kept", file=sys.stderr)
        return 1
    print(f"closing: record {rec.shape[0]} sessions x {rec.shape[1] - 1} series, "
          f"fingerprint {rec.attrs.get('panel_fingerprint')}")
    rows, failed = [], []
    for target in targets:
        t = time.monotonic()
        try:
            row = closing_row(rec, target, issued_at=issued_at, through=through,
                              ohlcv=ohlcv_of(wide, CATALOGUE_TARGETS.get(target)))
            rows.append(row)
            print(f"closing: {target:<24} {row['date']:%Y-%m-%d}  {row['signal']!s:<14} "
                  f"osc {row['fvo']:+.2f}  {time.monotonic() - t:.0f}s")
        except FeedStopped as e:      # nothing to value, and nothing to retry: not a failed night
            print(f"closing: {target:<24} not valued: {e}")
        except Exception as e:  # noqa: BLE001 - one target must not cost the others their Read
            failed.append(target)
            print(f"closing: {target:<24} FAILED {type(e).__name__}: {e}", file=sys.stderr)

    months = ledger.record_closing(rows, source)
    store.wait()
    status = store.status()
    print(f"closing: {len(rows)} Reads, {len(failed)} failed, saved months {months or 'none (already kept)'}, "
          f"version {VERSION}, {time.monotonic() - t0:.0f}s")
    if status.get("error"):
        print(f"closing: the save did not land ({status['error']})", file=sys.stderr)
        return 1
    if failed:
        return 1

    # Prove it: replay one kept Read on the stored values it read.
    from pipeline import replay
    check = replay.nightly_check(issued_at)
    print(f"closing: replay {check['message']}")

    # How the kept Reads have done against the backtest's record (pipeline/livecheck.py).
    from pipeline import livecheck
    try:
        print(f"closing: live vs backtest: {livecheck.summary(livecheck.live_vs_backtest(store.archived('reads'), store.archived('panel')))}")
    except Exception as e:  # noqa: BLE001 - a report, never a reason to fail the night
        print(f"closing: live vs backtest not measured ({type(e).__name__}: {e})", file=sys.stderr)
    report_growth()
    return REPLAY_MISMATCH if check["mismatch"] else 0


#: Exit status when a kept Read did not come back identical from its stored
#: inputs: the Reads are kept, but the workflow fails so the owner is told.
REPLAY_MISMATCH = 3


if __name__ == "__main__":
    sys.exit(main())

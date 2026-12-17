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

from core.config import CATALOGUE_TARGETS, EPOCH, VERSION
from core.logger_config import console
from data import store
from data.calendars import resolve_exchange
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
)
from pipeline import ledger
from pipeline.prep import config_for, fetch_window, prepare
from pipeline.run import run_prepared
from pipeline.verdict import breadth_at, compute_verdict, mula_asof

CRYPTO_NOTE = "24x7: read about 22.5 hours into the UTC day's bar"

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
    """The model matrix built from the stored prints seen by ``asof``, through ``through``."""
    prints = store.archived("panel", asof=asof)
    if prints is None or prints.empty:
        return None
    df = _merge_archive(None, prints, pd.Timestamp(EPOCH))
    if df is None or df.empty:
        return None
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
                              swayam_daily=res.swayam_daily, edges=res.edges,
                              precedent_summary=res.precedent_summary,
                              precedent_skill=res.precedent_skill)
    asof = mula_asof(res.signal, prep)
    if asof is None:
        raise RuntimeError(f"{target}: Mūla published no valuation row")
    return ledger.read_row(
        verdict=verdict, target=target, ticker=prep.report.get("ticker") or ticker, asof=asof,
        price=(res.signal or {}).get("actual"), panel=(df.attrs or {}).get("panel_fingerprint"),
        swayam_breadth=breadth_at(res.swayam_daily, asof), precedent=res.precedent_summary,
        issued_at=issued_at, issued_by="close",
        note=CRYPTO_NOTE if resolve_exchange(ticker) == "CRYPTO" else None)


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
    newest = pd.to_datetime(df["DATE"]).max()
    cut = settled_panel(df, through)
    print(f"closing: live panel {cut.shape[0]} sessions x {cut.shape[1] - 1} series, "
          f"{time.monotonic() - t0:.0f}s; closed through {through:%Y-%m-%d}"
          + (f" (left out the open session {newest:%Y-%m-%d})" if newest > through else ""))

    # Keep what this run reads, then read only what was kept.
    targets = list(targets or CATALOGUE_TARGETS)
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

    issued_at = pd.Timestamp.now(tz="UTC")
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
    return REPLAY_MISMATCH if check["mismatch"] else 0


#: Exit status when a kept Read did not come back identical from its stored
#: inputs: the Reads are kept, but the workflow fails so the owner is told.
REPLAY_MISMATCH = 3


if __name__ == "__main__":
    sys.exit(main())

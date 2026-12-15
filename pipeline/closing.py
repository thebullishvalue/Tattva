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

    python -m pipeline.closing            # needs TATTVA_STORE_REPO and TATTVA_STORE_TOKEN

Exit status: 0 when every target's Read was kept (or was already kept), 1 when
the panel or any target failed or the save did not land, 2 when no data
repository is configured or it cannot be read. ``.github/workflows/closing.yml``
runs it on schedule.
"""

from __future__ import annotations

import os
import sys
import time

os.environ.setdefault("NUMBA_CACHE_DIR", os.path.join(os.path.expanduser("~"), ".cache", "tattva", "numba"))

import pandas as pd

from core.config import CATALOGUE_TARGETS, VERSION
from core.logger_config import console
from data import store
from data.calendars import resolve_exchange
from data.fetcher import (
    fetch_commodity_dataset,
    fetch_ohlcv,
    is_yfinance_ticker,
)
from pipeline import ledger
from pipeline.prep import config_for, fetch_window, prepare
from pipeline.run import run_prepared
from pipeline.verdict import breadth_at, compute_verdict, mula_asof

CRYPTO_NOTE = "24x7: read about 22.5 hours into the UTC day's bar"


def closing_row(df: pd.DataFrame, target: str, *, issued_at: pd.Timestamp | None = None) -> dict:
    """The closing Read of ``target`` on the panel ``df``: the app's run and verdict, as a ledger row."""
    prep = prepare(df, target)
    ticker = CATALOGUE_TARGETS.get(target)
    ohlcv = None
    if is_yfinance_ticker(ticker):
        ohlcv = fetch_ohlcv([ticker], *fetch_window()).get(ticker)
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
    df, err = fetch_commodity_dataset(*fetch_window())
    source = str((df.attrs or {}).get("source")) if df is not None else None
    if df is None or source not in ("live", "cache"):
        print(f"closing: no live panel ({err or source}); no Read is kept from a stale panel", file=sys.stderr)
        store.wait()
        return 1
    print(f"closing: panel {df.shape[0]} sessions x {df.shape[1] - 1} series, "
          f"fingerprint {df.attrs.get('panel_fingerprint')}, {time.monotonic() - t0:.0f}s")

    issued_at = pd.Timestamp.now(tz="UTC")
    rows, failed = [], []
    for target in (targets or list(CATALOGUE_TARGETS)):
        t = time.monotonic()
        try:
            row = closing_row(df, target, issued_at=issued_at)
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
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

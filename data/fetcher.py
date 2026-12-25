"""
Tattva — Unified data fetcher: yfinance macro / commodity / OHLCV universe.
तत्त्व (Tattva) — "Principle / Essence"

Each external call is wrapped with:
  1. **Two-tier cache** (memory + disk, TTL + versioned keys) — `data/cache.py`
  2. **Circuit breaker** (CLOSED → OPEN → HALF_OPEN per service) — `data/circuit_breaker.py`
  3. **Retry-with-backoff** (1s → 2s → 4s) for transient (whole-batch) failures.
     An answer of "no data for that symbol" is a :class:`NoDataError` — not
     retried, not counted against the service (see ``data/circuit_breaker.py``).
  4. **Partial-success completion** — a batch is ONE yfinance call, but yfinance
     rate-limits a few tickers per batch, so it can come back incomplete. Rather
     than caching the incomplete result: OHLCV does one targeted LIVE re-fetch
     of just the missing symbols; the macro universe backfills the missing
     columns from the last-good snapshot (_backfill_missing_columns), and says
     which on the frame itself (``attrs["stale_backfills"]``).
  5. **Stale-fallback** — if a fetch fails AND the circuit is open, the last-good
     snapshot is returned so the UI keeps working through API outages, and the
     frame says so (``attrs["source"] == "stale-snapshot"``).
  6. **The archive** — with a data repository configured (``data/store.py``),
     the panel's settled prints are restored from it, the live pull covers only
     the recent stretch, the source's newest print is used, and every earlier
     value stays in the archive beside it (:func:`fetch_commodity_dataset`,
     :func:`_merge_archive`).

What the shared model matrix CONTAINS is decided by configuration, never by a
session: it is the macro universe plus ``core.config.CATALOGUE_TARGETS``, the
catalogue frozen at import. Free-form stock symbols a user types are fetched one
at a time (``fetch_stock_target_series``) and never enter this frame.

Macro data is sourced from Sanket's Global Macro bond-ETF universe via yfinance
(replaces the broken Stooq direct-yield endpoints, which started returning HTML
error pages instead of CSV in late 2025).
"""

from __future__ import annotations

import hashlib
import logging
import pickle
import threading

import numpy as np
import pandas as pd
import yfinance as yf

from core.config import (
    GLOBAL_MACRO_MAP,
    MACRO_SYMBOLS_YF,
    INDEX_TARGETS_MAP,
    CATALOGUE_TARGETS,
)
from data.cache import ohlcv_cache, macro_cache
from data.circuit_breaker import (
    yfinance_circuit,
    CircuitBreakerError,
    NoDataError,
    RetryWithBackoff,
)

log = logging.getLogger(__name__)


#: Tickers naming a SOURCE rather than a yfinance symbol (Jeera's NCDEX sheet,
#: the Nifty PE sheet); each has its own fetch path, and sending one to
#: yf.download is a guaranteed 404 that used to count against the yfinance
#: circuit on every run of those targets.
_NON_YF_TICKER_SUFFIXES = (".NCDEX", ".SHEET")


def is_yfinance_ticker(ticker: str | None) -> bool:
    """Can this ticker be sent to yfinance at all? False for source sentinels."""
    return bool(ticker) and not str(ticker).upper().endswith(_NON_YF_TICKER_SUFFIXES)


# ─── Telling "no such symbol" from "service down" ────────────────────────────
# yf.download never raises for a bad ticker. It swallows the per-symbol error,
# logs it on the "yfinance" logger, and returns an empty frame — and it does
# exactly the same for a rate limit. The only place the difference survives is
# the log line, so the call is made with a capturing handler attached and an
# empty answer is classified by what yfinance said about it. Unexplained
# emptiness is treated as a service failure, which is the conservative reading:
# it was the only reading before this existed.

_NO_DATA_MARKERS = ("possibly delisted", "no price data found", "quote not found",
                    "no timezone found", "no data found", "http error 404")
_SERVICE_MARKERS = ("too many requests", "rate limit", "http error 429",
                    "timed out", "timeout", "connection", "ssl", "curl:",
                    "http error 5")


class _YFLogCapture(logging.Handler):
    """Collect yfinance's ERROR records raised by THIS thread's call.

    Records from other threads are kept too — yf.download with threads=True
    logs its summary from the calling thread but per-ticker errors from its
    pool — so a concurrent session's rate limit can leak into this capture.
    That errs toward "service failure", the same direction as the default.
    """

    def __init__(self) -> None:
        super().__init__(logging.ERROR)
        self.messages: list[str] = []
        self._lock_ = threading.Lock()

    def emit(self, record: logging.LogRecord) -> None:  # noqa: D401
        try:
            msg = record.getMessage().lower()
        except Exception:  # noqa: BLE001
            return
        with self._lock_:
            self.messages.append(msg)


def _download_classified(**kwargs) -> pd.DataFrame:
    """``yf.download(**kwargs)``; an empty result raises NoDataError or ValueError."""
    cap = _YFLogCapture()
    yf_log = logging.getLogger("yfinance")
    yf_log.addHandler(cap)
    try:
        raw = yf.download(**kwargs)
    finally:
        yf_log.removeHandler(cap)
    if raw is not None and not (hasattr(raw, "empty") and raw.empty):
        return raw
    said = " | ".join(cap.messages)
    if any(m in said for m in _SERVICE_MARKERS):
        raise ValueError(f"yfinance service failure: {said[:200]}")
    if any(m in said for m in _NO_DATA_MARKERS):
        raise NoDataError(f"no data: {said[:200]}")
    raise ValueError("Empty yfinance response")


# ─── The print mask ─────────────────────────────────────────────────────────
# Which cells are genuine prints, as opposed to values carried forward. The
# vendor's own NaN pattern is the exact answer, and it is gone once a frame is
# forward-filled, so it is captured before that and travels in ``attrs`` —
# packed to bytes, because pandas deep-copies ``attrs`` on most operations and
# a bytes object costs nothing to copy.

def pack_mask(mask: pd.DataFrame) -> dict:
    v = mask.to_numpy(dtype=bool)
    return {"columns": tuple(str(c) for c in mask.columns), "shape": v.shape,
            "bits": np.packbits(v, axis=None).tobytes()}


def unpack_mask(packed: dict | None, index) -> pd.DataFrame | None:
    """The mask as a bool frame on ``index``; None if absent or misaligned."""
    if not packed:
        return None
    try:
        rows, cols = packed["shape"]
        if rows != len(index):
            return None
        bits = np.unpackbits(np.frombuffer(packed["bits"], dtype=np.uint8))[: rows * cols]
        return pd.DataFrame(bits.reshape(rows, cols).astype(bool), index=index,
                            columns=list(packed["columns"]))
    except Exception:  # noqa: BLE001 - a malformed mask means "infer instead"
        return None


def infer_prints(values: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
    """Prints inferred from where a forward-filled series changes value.

    The fallback for data that arrived already filled (a snapshot-rebuilt
    column). A carried quote is bit-identical to the one before it, so a change
    is a print, and so is the first finite value.
    """
    finite = values.notna()
    changed = finite & (values != values.shift(1))
    return changed


# ─── OHLCV (yfinance) ────────────────────────────────────────────────────────

@RetryWithBackoff(max_retries=2, initial_delay=1.5, backoff_factor=2.0)
def _yfinance_batch_download(
    symbols_tuple: tuple[str, ...],
    start_yf: str,
    end_yf: str,
) -> pd.DataFrame:
    """Single raw yfinance batch call — wrapped with retry.

    ``auto_adjust=False`` — not dividend-adjusted, deliberately. See the note
    on the macro batch below: dividend-adjusted history is rewritten backwards
    on every distribution, which is incompatible with this system's
    non-repainting guarantee.
    """
    return _download_classified(
        tickers=list(symbols_tuple),
        start=start_yf,
        end=end_yf,
        progress=False,
        auto_adjust=False,
        actions=True,           # Dividends / Stock Splits columns, for total_return_index
        group_by="ticker",
    )


def _ohlcv_key(symbols, start_date, end_date) -> tuple[tuple[str, ...], str, str]:
    """(sorted symbols, start, end+1d) — one key convention for every OHLCV read."""
    start_yf = str(pd.Timestamp(start_date).date())
    end_yf = str(pd.Timestamp(end_date).date() + pd.Timedelta(days=1))
    return tuple(sorted(symbols)), start_yf, end_yf


def fetch_ohlcv(
    symbols: list[str],
    start_date: pd.Timestamp | str,
    end_date: pd.Timestamp | str,
    force: bool = False,
) -> dict[str, pd.DataFrame]:
    """Batch-download OHLCV for a set of yfinance symbols → ``{symbol: frame}``.

    Used for a target's own OHLCV (Swayam's input), the catalogue targets the
    macro batch does not carry, and single free-form stock prices. ``force``
    skips the fresh-cache read for this call only (a user Refresh); the result
    is still cached, and a failed live pull still falls back to the last-good
    snapshot. Source sentinels (sheet / NCDEX tickers) are dropped before any
    network call — they have no OHLCV on yfinance.
    """
    symbols = [s for s in symbols if is_yfinance_ticker(s)]
    if not symbols:
        return {}
    sym_key, start_yf, end_yf = _ohlcv_key(symbols, start_date, end_date)

    if not force:
        cached = ohlcv_cache.get(sym_key, start_yf, end_yf)
        if cached is not None:
            return cached

    try:
        raw = yfinance_circuit.call(
            _yfinance_batch_download, sym_key, start_yf, end_yf
        )
    except NoDataError as e:
        # An answer, not an outage: yfinance has nothing for these symbols.
        log.info("yfinance has no data for %s: %s", list(sym_key)[:5], e)
        stale = ohlcv_cache.get_stale(sym_key, start_yf, end_yf)
        return stale if stale is not None else {}
    except CircuitBreakerError as e:
        stale = ohlcv_cache.get_stale(sym_key, start_yf, end_yf)
        if stale is not None:
            log.warning("yfinance circuit open, serving stale OHLCV")
            return stale
        log.error("yfinance unavailable, no stale snapshot: %s", e)
        return {}
    except Exception as e:
        log.error("yfinance batch download failed: %s", e)
        stale = ohlcv_cache.get_stale(sym_key, start_yf, end_yf)
        return stale if stale is not None else {}

    result = _parse_ohlcv_batch(raw, symbols)

    # Partial success: yfinance rate-limits a handful of tickers per batch, so a
    # multi-symbol batch can come back short. Do ONE targeted re-fetch of JUST the
    # missing symbols (goes through the same circuit + backoff) to complete the set,
    # rather than caching an incomplete result that would be reused as-is. Only when
    # SOME tickers succeeded (a total-empty batch is an outage, not per-ticker limits
    # — the circuit/stale path handles that).
    missing = [s for s in symbols if s not in result]
    if result and missing:
        try:
            raw2 = yfinance_circuit.call(
                _yfinance_batch_download, tuple(sorted(missing)), start_yf, end_yf
            )
            recovered = _parse_ohlcv_batch(raw2, missing)
            if recovered:
                log.info("re-fetch recovered %d/%d rate-limited tickers",
                         len(recovered), len(missing))
                result.update(recovered)
        except Exception as e:   # circuit open / still limited — keep what we have
            log.warning("targeted re-fetch of %d missing tickers failed: %s",
                        len(missing), e)

    if result:
        ohlcv_cache.put(sym_key, start_yf, end_yf, value=result)
    return result


def probe_symbol(
    ticker: str,
    start_date: pd.Timestamp | str,
    end_date: pd.Timestamp | str,
) -> tuple[pd.Series | None, str]:
    """Does ``ticker`` exist on yfinance? → ``(close_series | None, outcome)``.

    ``outcome`` is ``"ok"`` (usable series, cached under the same key
    :func:`fetch_ohlcv` reads, so the analysis that follows is a cache hit),
    ``"not_found"`` (yfinance answered and has nothing usable), or
    ``"unavailable"`` (rate limit, timeout, circuit open — the question was
    never answered). Symbol resolution needs that third outcome: a symbol that
    could not be checked must not be reported, or remembered, as invalid.
    """
    if not is_yfinance_ticker(ticker):
        return None, "not_found"
    sym_key, start_yf, end_yf = _ohlcv_key([ticker], start_date, end_date)
    result = ohlcv_cache.get(sym_key, start_yf, end_yf)
    if result is None:
        try:
            raw = yfinance_circuit.call(
                _yfinance_batch_download, sym_key, start_yf, end_yf
            )
        except NoDataError:
            return None, "not_found"
        except Exception as e:  # noqa: BLE001 - circuit open / service failure
            log.warning("Symbol probe %s could not reach yfinance: %s", ticker, e)
            return None, "unavailable"
        result = _parse_ohlcv_batch(raw, [ticker])
        if result:
            ohlcv_cache.put(sym_key, start_yf, end_yf, value=result)
    s = _close_series(result.get(ticker))
    return (s, "ok") if s is not None else (None, "not_found")


def total_return_index(ohlcv: pd.DataFrame | None) -> pd.Series | None:
    """A total-return level built FORWARD from the traded close and cash dividends.

    ``TR_t = TR_{t-1} × (Close_t + Dividend_t) / Close_{t-1}``, anchored at the
    first close. It is for grading a target's forward returns: on the traded
    close an ex-dividend day is scored as a loss the holder did not take.

    Forward, not back-adjusted. The vendor's adjusted close rescales the whole
    past on every distribution, which would rewrite published history; here a
    new dividend changes the index from its own date onward and nothing before
    it. Returns ``None`` when the frame carries no dividend (an index, a
    future, FX, crypto) — the traded close is then the total return.
    """
    if ohlcv is None or getattr(ohlcv, "empty", True) or "Close" not in ohlcv.columns:
        return None
    if "Dividends" not in ohlcv.columns:
        return None
    close = pd.to_numeric(ohlcv["Close"], errors="coerce")
    div = pd.to_numeric(ohlcv["Dividends"], errors="coerce").fillna(0.0)
    ok = close.notna() & (close > 0)
    close, div = close[ok], div[ok]
    if len(close) < 2 or not (div > 0).any():
        return None
    growth = ((close + div) / close.shift(1)).fillna(1.0)
    tr = float(close.iloc[0]) * growth.cumprod()
    if getattr(tr.index, "tz", None) is not None:
        tr.index = tr.index.tz_localize(None)
    tr.index = pd.DatetimeIndex(tr.index).normalize()
    return tr[~tr.index.duplicated(keep="last")].sort_index().rename("TotalReturn")


def _close_series(odf: pd.DataFrame | None) -> pd.Series | None:
    """A usable Close series from one symbol's OHLCV frame, or None (<20 rows)."""
    if odf is None or odf.empty or "Close" not in odf.columns:
        return None
    s = pd.to_numeric(odf["Close"], errors="coerce").dropna()
    if len(s) < 20:
        return None
    if getattr(s.index, "tz", None) is not None:
        s.index = s.index.tz_localize(None)
    return s.sort_index()


def _parse_ohlcv_batch(raw, symbols: list[str]) -> dict[str, pd.DataFrame]:
    """Extract a {symbol: OHLCV frame} dict from a group_by='ticker' yfinance batch.
    Symbols yfinance dropped (rate-limited/delisted) simply don't appear."""
    out: dict[str, pd.DataFrame] = {}
    if isinstance(raw, pd.DataFrame) and isinstance(raw.columns, pd.MultiIndex):
        for sym in symbols:
            try:
                sub = raw.xs(sym, level=0, axis=1)
                close_col = sub.get(
                    "Close", sub.iloc[:, 0] if len(sub.columns) else pd.Series()
                )
                if not sub.empty and not close_col.isnull().all():
                    if isinstance(sub.columns, pd.MultiIndex):
                        sub.columns = [c[0] for c in sub.columns]
                    out[sym] = sub
            except KeyError:
                pass
    return out


# ─── Macro data (yfinance Global Macro universe + commodities/FX) ───────────


def _load_macro_snapshots_newest_first() -> list[pd.DataFrame]:
    """Prior cached macro frames (ticker-columned), newest first, for column backfill."""
    snaps: list[pd.DataFrame] = []
    try:
        paths = sorted(
            macro_cache._disk_dir.glob("*.pkl"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
    except Exception:  # noqa: BLE001
        return snaps
    for p in paths:
        try:
            with open(p, "rb") as f:
                val, _ = pickle.load(f)
            if isinstance(val, pd.DataFrame) and not val.empty:
                snaps.append(val)
        except Exception:  # noqa: BLE001
            continue
    return snaps


# How many trading days a backfilled column's true last-native observation is
# allowed to lag the frame's end before it's dropped instead of filled. A
# stale snapshot ffilled across N weeks of rows would flatten that
# predictor's momentum/PCA loading for the whole window — worse than not
# having the column at all past this point.
STALE_BACKFILL_DAYS = 10


def _backfill_missing_columns(combined: pd.DataFrame, tickers: tuple[str, ...]) -> pd.DataFrame:
    """Refill columns yfinance dropped/rate-limited (absent or all-NaN) from the most
    recent prior snapshot that has them.

    yfinance routinely rate-limits a handful of tickers per batch (e.g. GC=F)
    while the rest succeed. The partial frame is non-empty, so it bypasses the
    all-or-nothing stale fallback and gets cached — silently dropping a TARGET column
    (Gold = GC=F) and failing the walk-forward with "Need 1500+ data points". Backfilling
    the missing columns keeps the frame complete and re-heals the cache. Scans
    newest→oldest so it recovers even a previously-poisoned snapshot.

    A backfilled column's tail is usually only ~1 day stale (the snapshot
    that just missed this ticker), but "newest snapshot" can itself be old
    (e.g. after a multi-day gap in usage) — nothing previously enforced the
    "~1 day" claim. A column whose TRUE last-native observation (before the
    snapshot's own carry-forward) is more than STALE_BACKFILL_DAYS trading
    days behind the frame's end is dropped rather than filled — flat
    momentum ffilled across weeks would distort that predictor's PCA loading
    silently. Columns backfilled from a snapshot within the threshold are
    recorded ON THE FRAME — ``combined.attrs["stale_backfills"] = {ticker:
    last_native_date}`` — so the UI can say which predictors were carried from
    a snapshot at all.

    On the frame, not in a registry beside it. The registry this replaced was
    keyed by Streamlit session and filled only on a LIVE fetch, while the frame
    itself is cached process-wide: a second session served the same rebuilt
    frame from cache got no warning, and a later live fetch overwrote the
    notice with a different pull than the one the engines had used. Metadata
    that travels with the data cannot describe the wrong data. (pandas keeps
    ``attrs`` through pickling, so the disk cache preserves it too.)
    """
    if combined.empty:
        return combined
    registry: dict[str, str] = {}
    combined.attrs["stale_backfills"] = registry
    missing = [t for t in tickers if t not in combined.columns or combined[t].isna().all()]
    if not missing:
        return combined

    frame_end = combined.index.max()
    filled: list[str] = []
    dropped: list[str] = []
    # SELECT BY COVERAGE, NOT BY RECENCY.
    #
    # This loop used to take the newest snapshot that merely CONTAINED the
    # ticker. The snapshot pool is not homogeneous — observed spans on one
    # machine were 2610, 2089, 783 and 2351 rows — so "newest" can be a frame
    # covering seven fewer years. Reindexed onto the current calendar the
    # missing head becomes NaN, ffill cannot fill backwards, and the rebuilt
    # column silently loses ~1800 rows of history. That instrument's admission
    # and print counts change, the factor basis changes with them, and every
    # published date moves.
    #
    # Measured 2026-08-17: two fetches minutes apart rebuilt different tickers
    # (transient timeouts differ run to run) and 1563 settled input cells
    # differed, moving 5743 published output cells from the first post-burn-in
    # row onward — on 1 of 4 fetch pairs. The snapshots themselves are NOT the
    # problem: on shared dates they match a live pull to ~1e-4, with zero dates
    # invented by ffill. The defect was choosing among them by mtime.
    #
    # So rank candidates per ticker by how much of the REQUIRED index each one
    # actually covers, and use recency only to break ties.
    _snapshots = _load_macro_snapshots_newest_first()

    def _ranked_snapshots(ticker):
        # Snapshots carrying `ticker`, best coverage of combined.index first.
        scored = []
        for order, snap in enumerate(_snapshots):
            if ticker not in snap.columns:
                continue
            col = snap[ticker]
            if col.dropna().empty:
                continue
            covered = int(col.reindex(combined.index).notna().sum())
            scored.append((-covered, order, snap))     # order = recency tiebreak
        scored.sort(key=lambda z: (z[0], z[1]))
        return [z[2] for z in scored]

    for t in list(missing):
        for snap in _ranked_snapshots(t):
            # True last-native date for this ticker WITHIN the snapshot,
            # before our own ffill/reindex — i.e. how old the underlying
            # observation actually is, not how far we carried it forward.
            native = snap[t].dropna()
            last_native = native.index.max() if len(native) else None
            if last_native is not None:
                days_behind = int(np.busday_count(
                    pd.Timestamp(last_native).date(), pd.Timestamp(frame_end).date()
                ))
                if days_behind > STALE_BACKFILL_DAYS:
                    # Too stale to carry — but try the remaining candidates
                    # before giving up. Previously the first stale hit dropped
                    # the ticker outright, discarding a usable older snapshot.
                    continue
                registry[t] = str(pd.Timestamp(last_native).date())
            combined[t] = snap.reindex(combined.index).ffill()[t]
            filled.append(t)
            missing.remove(t)
            break
        else:
            # No candidate was both present and fresh enough.
            registry.pop(t, None)
            dropped.append(t)
            if t in missing:
                missing.remove(t)

    if filled:
        log.warning("Macro backfill from snapshot for rate-limited/missing tickers: %s", filled)
    if dropped:
        log.warning(
            "Macro tickers dropped (snapshot backfill was > %d trading days stale): %s",
            STALE_BACKFILL_DAYS, dropped,
        )
        combined = combined.drop(columns=dropped, errors="ignore")
    if missing:
        log.warning("Macro tickers still unavailable after backfill (no prior snapshot): %s", missing)
    return combined


def _macro_tickers() -> tuple[str, ...]:
    """The macro batch's ticker set: predictors + index price levels."""
    return tuple(sorted(
        set(GLOBAL_MACRO_MAP.values())
        | set(MACRO_SYMBOLS_YF.values())
        | set(INDEX_TARGETS_MAP.values())  # index price levels (Mūla targets)
    ))


def _universe_tag(tickers: tuple[str, ...]) -> str:
    """Short digest of the ticker set, baked into the macro cache key.

    The key used to be ``(start, end)`` alone, so a deploy that added an
    instrument to the universe kept serving that day's cached frames — which
    silently lacked the new column — until the TTL ran out.
    """
    return hashlib.sha1("|".join(tickers).encode("utf-8")).hexdigest()[:8]


def _fetch_macro_live_uncached(start_str: str, end_str: str) -> pd.DataFrame:
    """Single yfinance batch for the full macro universe (Sanket-style).

    Combines Sanket's Global Macro bond ETFs (proxy for global yield dynamics)
    with the existing commodity + FX symbols. One batch call, one circuit hit.
    """
    tickers = _macro_tickers()
    if not tickers:
        return pd.DataFrame()

    try:
        yf_raw = yfinance_circuit.call(
            _yfinance_batch_download_macro, tickers, start_str, end_str
        )
    except CircuitBreakerError as e:
        log.warning("yfinance macro fetch blocked by circuit: %s", e)
        return pd.DataFrame()
    except Exception as e:
        log.warning("Yahoo Finance macro fetch failed: %s", e)
        return pd.DataFrame()

    if yf_raw is None or yf_raw.empty:
        return pd.DataFrame()

    if isinstance(yf_raw.columns, pd.MultiIndex):
        if "Close" in yf_raw.columns.get_level_values(0):
            combined = yf_raw["Close"]
        elif "Adj Close" in yf_raw.columns.get_level_values(0):
            combined = yf_raw["Adj Close"]
        else:
            combined = yf_raw
    else:
        combined = yf_raw

    if combined.index.tz is not None:
        combined.index = combined.index.tz_localize(None)
    combined = combined.sort_index()

    if not combined.empty:
        printed = combined.notna()
        combined = combined.ffill()
        # yfinance rate-limits a few tickers per batch; refill those columns from the
        # last good snapshot so a partial response never drops a target (e.g. Gold=GC=F).
        combined = _backfill_missing_columns(combined, tickers)
        # A column rebuilt from a snapshot arrived already filled: infer its prints.
        printed = printed.reindex(columns=combined.columns, fill_value=False)
        rebuilt = [c for c in combined.columns if not printed[c].any()]
        if rebuilt:
            printed[rebuilt] = infer_prints(combined[rebuilt])
        combined.attrs["printed"] = pack_mask(printed)
    return combined


@RetryWithBackoff(max_retries=2, initial_delay=1.5, backoff_factor=2.0)
def _yfinance_batch_download_macro(
    tickers_tuple: tuple[str, ...], start: str, end: str
) -> pd.DataFrame:
    """Macro yfinance batch fetch — separated to allow distinct retry budget.

    Uses ``auto_adjust=False`` (no dividend rewriting — see below) and
    ``threads=True`` (matching Sanket's
    ``fetch_batch_data``) so the macro universe is pulled in parallel by
    yfinance's internal pool.
    """
    # ── auto_adjust=False — the non-repainting guarantee lives here ──────
    # Adjusted prices are not a fixed history. yfinance applies each dividend
    # and split BACKWARDS across the whole series, so a past close is rewritten
    # every time an instrument distributes. Measured on current panel members:
    # a close one year back had already been rescaled by 5.67% (HYG), 4.42%
    # (LQD), 4.38% (TLT), 3.73% (VNQ) — and 13 ex-dividend events landed across
    # just eight names in 90 days. The panel carries ~209 instruments, mostly
    # distributing ETFs, so on a typical day several have their history moved.
    #
    # A deterministic engine fed a rewritten history publishes different values
    # for dates it had already published. That is exactly the repaint two runs
    # 20 minutes apart showed: identical row counts and date range, fair value
    # 23,449 -> 23,832 (45x the spot move), instruments admitted 61 -> 62, two
    # walk-forward windows flipping sign. The engine was never at fault — the
    # reproducibility harness holds one dataset fixed and truncates it, which
    # proves the engine does not look ahead but cannot see the INPUT change
    # underneath it.
    #
    # With auto_adjust=False a printed close is not rewritten by distributions.
    # It is not quite immutable: Yahoo's `Close` is still SPLIT-adjusted, so a
    # split rescales an instrument's past — rare, and the right behaviour (a
    # split is not a price move). The cost is that a dividend shows as a real
    # price drop in the ETF predictors; for a valuation on the LEVEL of log
    # price that is defensible (the traded level is what it is), and the
    # index / futures / FX targets carry no adjustment at all.
    raw = _download_classified(
        tickers=list(tickers_tuple),
        start=start,
        end=end,
        progress=False,
        auto_adjust=False,
        threads=True,
    )
    return raw


def _with_source(frame: pd.DataFrame, source: str) -> pd.DataFrame:
    """A shallow copy of ``frame`` whose ``attrs["source"]`` says where it came
    from — without writing that into the cached object every caller shares."""
    out = frame.copy(deep=False)
    out.attrs = {**frame.attrs, "source": source}
    return out


def fetch_macro_live(
    start_date: pd.Timestamp | str,
    end_date: pd.Timestamp | str,
    force: bool = False,
) -> pd.DataFrame:
    """Fetch macro indicators with cache + rate-limit + circuit + stale fallback.

    ``force`` skips the fresh-cache read for this call only (a user Refresh).
    The returned frame's ``attrs["source"]`` is ``"live"``, ``"cache"`` or
    ``"stale-snapshot"`` — the last meaning a live pull was wanted and failed,
    which a forced refresh must be able to say rather than quietly hand back
    yesterday's data.
    """
    start_str = str(pd.Timestamp(start_date).date())
    end_str = str(pd.Timestamp(end_date).date() + pd.Timedelta(days=1))
    tag = _universe_tag(_macro_tickers())

    if not force:
        cached = macro_cache.get(start_str, end_str, tag)
        if cached is not None:
            return _with_source(cached, "cache")

    try:
        combined = _fetch_macro_live_uncached(start_str, end_str)
    except Exception as e:
        log.error("Macro fetch raised unexpectedly: %s", e)
        combined = pd.DataFrame()

    if not combined.empty:
        macro_cache.put(start_str, end_str, tag, value=combined)
        return _with_source(combined, "live")

    # Nothing came back this run — try a stale snapshot before returning empty.
    stale = macro_cache.get_stale(start_str, end_str, tag)
    if stale is not None:
        log.warning("Macro fetch empty; serving last-good snapshot")
        return _with_source(stale, "stale-snapshot")
    return combined


# ─── Commodity model dataset (FVO matrix from yfinance) ──────────────────


def _assemble_dataset(
    start_date: pd.Timestamp | str,
    end_date: pd.Timestamp | str,
    force: bool = False,
) -> tuple[pd.DataFrame | None, str | None]:
    """Build the shared model matrix from the full yfinance macro universe.

    Wraps :func:`fetch_macro_live`, restricts the Close frame to the combined
    ``GLOBAL_MACRO_MAP`` (bond/rates/equity/risk/real-asset ETFs) +
    ``MACRO_SYMBOLS_YF`` (commodities + FX) universe, renames yfinance tickers
    to friendly names (Gold / Silver / Copper / US 10-Year Yield / VIX / …),
    adds the catalogue targets the batch does not carry, and exposes the
    DatetimeIndex as a ``DATE`` column. Both engines read this one frame.

    ``force=True`` re-pulls live for this call (a user Refresh): the macro
    batch, the catalogue-target OHLCV and the sheet series each skip their
    fresh-cache read once. Nothing else is affected — the next ordinary call is
    a cache hit on what this one fetched.

    ``df.attrs`` carries what the frame cannot show in its cells:
      * ``source``           — "live" / "cache" / "stale-snapshot" (the macro batch)
      * ``stale_backfills``  — {friendly name: "YYYY-MM-DD"} predictors rebuilt
                               from a prior snapshot this fetch (a rebuilt column
                               is a DIFFERENT series, not just a staler one)
      * ``panel_columns`` / ``panel_fingerprint`` — the composition digest
      * ``printed``          — the packed print mask (``unpack_mask``), row-aligned

    Returns ``(df, None)`` on success or ``(None, error_message)`` on failure.
    """
    macro_df = fetch_macro_live(start_date, end_date, force=force)
    if macro_df is None or macro_df.empty:
        return None, "No macro/commodity data returned from yfinance."
    _source = str(macro_df.attrs.get("source", "live"))
    _backfilled = dict(macro_df.attrs.get("stale_backfills") or {})

    # ticker → friendly name (inverse of the combined friendly → ticker maps).
    name_to_ticker = {**GLOBAL_MACRO_MAP, **MACRO_SYMBOLS_YF, **INDEX_TARGETS_MAP}
    ticker_to_name = {ticker: name for name, ticker in name_to_ticker.items()}
    present = [t for t in ticker_to_name if t in macro_df.columns]
    if not present:
        return None, "Macro/commodity symbols missing from yfinance response."

    renamed = macro_df[present].rename(columns=ticker_to_name)
    _mask = unpack_mask(macro_df.attrs.get("printed"), macro_df.index)
    if _mask is not None:
        _mask = _mask.reindex(columns=present, fill_value=False).rename(columns=ticker_to_name)
    else:
        _mask = infer_prints(renamed)
    _backfilled = {ticker_to_name.get(t, t): d for t, d in _backfilled.items()}

    # Drop columns yfinance returned empty / near-empty: failed or delisted
    # tickers (e.g. a renamed ETF) come back as all-NaN. Such a column survives the
    # app's causal ffill() still all-NaN and would wipe every row at the subsequent
    # dropna() step. Require ≥20% real coverage; always retain the target columns
    # regardless (so they stay selectable). NOTE: a retained-but-sparse TARGET
    # still reaches the predictor set when it is not the active target — the app's
    # per-feature history guard drops it there.
    coverage = renamed.notna().mean()
    keep = [c for c in renamed.columns if coverage[c] >= 0.20]
    for tgt in CATALOGUE_TARGETS:  # always retain every catalogue target column
        if tgt in renamed.columns and tgt not in keep:
            keep.append(tgt)
    if not keep:
        return None, "All macro/commodity columns were empty."

    df = renamed[keep].copy()

    # Drop weekend rows. A few weekend-trading tickers (FX crosses) create Sat/Sun
    # index dates; the upstream ffill then back-fills the other ~180 columns, yielding
    # a fully ff-filled, entirely-stale weekend row that *looks* complete (100%
    # coverage) but carries Friday's values. That bogus latest row produced illogical
    # signals and a card-vs-plot mismatch (the card read it; Swayam-aligned plots
    # dropped it). Equities/commodities don't trade weekends, so these rows are pure
    # artifacts — remove them so the latest row is always a real trading day.
    df = df[df.index.dayofweek < 5]
    _mask = _mask.reindex(index=df.index, columns=df.columns, fill_value=False)

    # Inject exogenous (non-yfinance) target columns — e.g. Jeera (NCDEX cumin)
    # from a published Google Sheet. Each is reindexed onto the macro (US-
    # calendar) index and forward-filled so the NCDEX series aligns to the model
    # matrix; leading dates with no prior price stay NaN and are dropped by the
    # app's per-target dropna. A fetch failure simply omits the column (the
    # target then can't be selected) rather than breaking the whole dataset.
    #
    # DELIBERATE: the macro index is the calendar SPINE. A sheet date the macro
    # lacks (an NSE-trading day that's a US holiday) is dropped by the reindex —
    # measured at ~4 days / 6y for the Nifty PE sheet (negligible). The alternative
    # (union the sheet's dates in) would re-create partial rows — India fresh, US
    # ff-filled — i.e. the very thing the partial-session gate flags. So the spine
    # stays; true per-market alignment would need exchange calendars (future work).
    for _name, _series in _fetch_exogenous_targets(df.index, force=force).items():
        df[_name] = _series.ffill()
        _mask[_name] = _series.notna()

    # Catalogue targets that are yfinance symbols but NOT members of the macro
    # universe. A target arrives above only if it is also a PREDICTOR — true of
    # the commodities and FX that predate crypto and the base metals, false of
    # those. Injected here, once, because this frame is the shared model matrix:
    # the app reads it, the research preflight reads it, and each tuning study
    # loads it independently. Patching any one consumer leaves the others with a
    # different universe — which is how the suite reported "36/45 targets" and
    # the Swayam study died on `KeyError: ['Aluminium']` while the app itself
    # ran that target perfectly well through its own per-target injection.
    for _name, _series in _fetch_catalogue_targets(
            df.index, df.columns, start_date, end_date, force=force).items():
        df[_name] = _series.ffill()
        _mask[_name] = _series.notna()

    # ── Panel fingerprint ────────────────────────────────────────────────
    # The published history is a function of the panel's COMPOSITION, not just
    # its values: the factor basis is derived from whoever is in the
    # cross-section, so losing an instrument to a rate limit rewrites every
    # date. Measured on a 24-name panel, dropping one predictor moved past
    # fair values by a median 0.31% and up to 8%; dropping three, up to 24%.
    #
    # With the archive (data/store.py) the settled panel is kept and a missed
    # instrument is carried from it; without one, the next best thing is to
    # make a change VISIBLE. Two runs reporting
    # the same fingerprint provably used the same cross-section; a changed
    # fingerprint says the difference came from the data, not the code, before
    # anyone spends an afternoon on the engine.
    df = df[[c for c in _canonical_order() if c in df.columns]
            + [c for c in df.columns if c not in set(_canonical_order())]]
    _mask = _mask[list(df.columns)]
    _columns = sorted(df.columns)
    _fingerprint = _panel_fingerprint(df)

    df.insert(0, "DATE", pd.to_datetime(df.index))
    df = df.reset_index(drop=True)
    # Set last, explicitly, rather than trusting pandas to carry attrs through
    # the renames, joins and resets above.
    df.attrs = {
        "source": _source,
        "stale_backfills": {k: v for k, v in _backfilled.items() if k in df.columns},
        "panel_columns": _columns,
        "panel_fingerprint": _fingerprint,
        # Row-aligned with this frame (same order, DATE column excluded).
        "printed": pack_mask(_mask.reindex(columns=[c for c in df.columns if c != "DATE"],
                                           fill_value=False)),
    }
    return df, None


def _canonical_order() -> list[str]:
    """Every column the model matrix can hold, in the order ``_assemble_dataset`` builds it.

    The macro universe in ticker-map order, then the sheet series, then the
    catalogue targets the batch does not carry. A column restored from the
    archive takes the place a live pull would have given it, so a frame's
    column order never depends on which instruments the last batch returned.
    """
    from data.sheets import SHEET_SOURCES
    name_to_ticker = {**GLOBAL_MACRO_MAP, **MACRO_SYMBOLS_YF, **INDEX_TARGETS_MAP}
    ticker_to_name = {ticker: name for name, ticker in name_to_ticker.items()}
    out = list(dict.fromkeys([*ticker_to_name.values(), *SHEET_SOURCES, *CATALOGUE_TARGETS]))
    return out


# ─── The archive (data/store.py): settled prints kept in a private repository ──

#: Calendar days of the archive that a run re-reads live. Long enough that a
#: series printing monthly still prints inside it, so the live pull's own
#: coverage check sees it alive; the overlap is also where a revision of a
#: stored print would show.
ARCHIVE_OVERLAP_DAYS = 120

#: The archive is used for a short live pull only when it reaches within this
#: many calendar days of today; older, the whole window is fetched live and
#: the archive fills only what that pull lacks.
ARCHIVE_FRESH_DAYS = 45

#: Settled sessions the source is still expected to revise. Yahoo keeps
#: rewriting a futures session's bar for a day or more after the close (Gold's
#: 16 Dec 2026 print was 3700.3 at 08:10 IST the next day and 3638.8 later).
#: The newest value is always used and every earlier one is kept (data/store.py
#: versions each print); a revision older than this many sessions is unusual,
#: and is counted in a notice.
REVISION_SESSIONS = 5


def _revising_from(lp: pd.DataFrame) -> pd.Timestamp | None:
    """The oldest session the source is still expected to revise, or None without a pull."""
    sessions = lp.index[lp.notna().any(axis=1)] if len(lp) else lp.index
    if not len(sessions):
        return None
    return pd.Timestamp(sessions[-(REVISION_SESSIONS + 1)] if len(sessions) > REVISION_SESSIONS
                        else sessions[0])


#: A source rescales a series' whole history at times (an ETF's split, a unit
#: change). The short live pull then arrives on the new scale while the stored
#: history before it is on the old one: a false jump where they meet, in every
#: output that reads the series. It shows as the oldest prints of the overlap
#: all differing from the stored ones by one common factor; a revision of a
#: few sessions does not. Such a series is re-read over the whole window once.
RESCALE_CHECK_PRINTS = 10       # the oldest overlap prints compared
RESCALE_AGREEMENT = 1e-3        # each within this of the common factor
RESCALE_MIN_CHANGE = 1e-3       # and the factor at least this far from 1


def _rescaled(live: pd.DataFrame, arch: pd.DataFrame) -> dict[str, float]:
    """``{series: factor}`` for each series the source has rescaled since the archive kept it."""
    lp = _prints(live)
    settled = lp.index[:-1].intersection(arch.index)
    out: dict[str, float] = {}
    for c in [c for c in lp.columns if c in arch.columns]:
        a, b = arch.loc[settled, c], lp.loc[settled, c]
        ok = a.notna() & b.notna() & (a != 0)
        if int(ok.sum()) < RESCALE_CHECK_PRINTS:
            continue
        r = (b[ok] / a[ok]).to_numpy(dtype="float64")[:RESCALE_CHECK_PRINTS]
        f = float(np.median(r))
        if not np.isfinite(f) or f == 0 or abs(f - 1.0) < RESCALE_MIN_CHANGE:
            continue
        if np.all(np.abs(r / f - 1.0) <= RESCALE_AGREEMENT):
            out[str(c)] = f
    return out


def _prints(df: pd.DataFrame) -> pd.DataFrame:
    """The model matrix's PRINTS: date-indexed, NaN wherever the source printed nothing."""
    vals = df.set_index(pd.DatetimeIndex(pd.to_datetime(df["DATE"])).rename("DATE")).drop(columns=["DATE"])
    mask = unpack_mask((df.attrs or {}).get("printed"), vals.index)
    if mask is None:
        mask = infer_prints(vals)
    mask = mask.reindex(index=vals.index, columns=vals.columns, fill_value=False)
    # A value that arrives on a session without a print came from a row the
    # build dropped: a weekend session (India's Diwali trading on 27 Oct 2019
    # and 14 Nov 2020) carried into Monday. It is kept, or the archive would
    # rebuild Monday from Friday.
    prev = vals.shift()
    carried = vals.notna() & (prev.isna() | vals.ne(prev)) & ~mask
    return vals.where((mask | carried).to_numpy())


def _merge_archive(live: pd.DataFrame | None, arch: pd.DataFrame,
                   start: pd.Timestamp) -> pd.DataFrame | None:
    """The model matrix from the archive's prints and a live pull's.

    The live print wins wherever it has one: the source's newest value is
    used, and the archive keeps every earlier value beside it (each stamped
    with when it was seen), so a past run's inputs can still be rebuilt. A
    stored print fills every cell the live pull has none for, which includes
    every session before the pull's window. A column the live pull lacked entirely
    (rate-limited) is carried from the archive while its last print is within
    ``STALE_BACKFILL_DAYS`` trading days of the frame's end and named in
    ``attrs["archive"]["carried"]``; older, it is left out. Unlike a snapshot
    backfill it is the same series: the stored prints, carried forward only
    over the sessions the pull missed. Prints are then carried forward and screened for coverage as the
    live build does, over the whole span.
    """
    order = _canonical_order()
    allowed = set(order)
    arch = arch[(arch.index >= start)]
    arch = arch[[c for c in arch.columns if c in allowed]]
    attrs = dict(live.attrs) if live is not None else {"source": "archive", "stale_backfills": {}}
    lp = _prints(live) if live is not None else pd.DataFrame(index=pd.DatetimeIndex([], name="DATE"))
    lp = lp[[c for c in lp.columns if c in allowed or c not in arch.columns]]

    # Where both hold a print for a session older than the sessions the source
    # is still settling, and they differ: an unusual revision, counted on the
    # frame (the newest value is used either way).
    revise_from = _revising_from(lp)
    revisions: dict[str, int] = {}
    if len(lp) > 1 and not arch.empty:
        settled = lp.index[:-1].intersection(arch.index)
        if revise_from is not None:
            settled = settled[settled < revise_from]
        both = [c for c in lp.columns if c in arch.columns]
        if len(settled) and both:
            a = arch.loc[settled, both].to_numpy(dtype="float64")
            b = lp.loc[settled, both].to_numpy(dtype="float64")
            with np.errstate(invalid="ignore", divide="ignore"):
                diff = np.isfinite(a) & np.isfinite(b) & (np.abs(a - b) > 1e-9 * np.maximum(np.abs(b), 1e-12))
            per = diff.sum(axis=0)
            revisions = {c: int(n) for c, n in zip(both, per) if n}

    prints = lp.combine_first(arch) if len(lp) else arch.copy()
    end = prints.index.max()
    stale = dict(attrs.get("stale_backfills") or {})
    carried: dict[str, str] = {}
    # A column the live build delivered is the live build's, printed in the
    # overlap or not (a sheet that stopped updating is still that sheet).
    live_has = set(live.columns) if live is not None else set()
    drop = []
    for c in prints.columns:
        if c in live_has or live is None:
            continue
        last = prints[c].last_valid_index()
        if last is None:
            drop.append(c)
            continue
        if len(lp) and last < lp.index.min():
            # Quiet since before the live window opened (a sheet that stopped
            # updating): the live build simply had nothing of it to show. It is
            # what a whole-window pull would hold, so it is kept, unflagged.
            continue
        behind = int(np.busday_count(pd.Timestamp(last).date(), pd.Timestamp(end).date()))
        if behind > STALE_BACKFILL_DAYS and c not in CATALOGUE_TARGETS:
            drop.append(c)
        else:
            carried[c] = str(pd.Timestamp(last).date())
    prints = prints.drop(columns=drop)
    vals = prints.ffill()
    # The live build screens only the macro batch's columns for coverage (the
    # sheet series and the catalogue targets are added after the screen).
    macro_names = set(order[:len(set(GLOBAL_MACRO_MAP.values()) | set(MACRO_SYMBOLS_YF.values())
                                 | set(INDEX_TARGETS_MAP.values()))])
    coverage = vals.notna().mean()
    keep = [c for c in vals.columns
            if coverage[c] >= 0.20 or c in CATALOGUE_TARGETS or c not in macro_names]
    cols = [c for c in order if c in keep] + [c for c in keep if c not in allowed]
    vals, prints = vals[cols], prints[cols]
    vals = vals[vals.index.dayofweek < 5]
    prints = prints.loc[vals.index]

    out = vals.copy()
    fingerprint = _panel_fingerprint(out)
    out.insert(0, "DATE", pd.to_datetime(out.index))
    out = out.reset_index(drop=True)
    out.attrs = {
        "source": attrs.get("source", "live"),
        "stale_backfills": {k: v for k, v in stale.items() if k in cols},
        "panel_columns": sorted(cols),
        "panel_fingerprint": fingerprint,
        "printed": pack_mask(prints.notna()),
        "archive": {"through": str(arch.index.max().date()) if not arch.empty else None,
                    "live_from": str(lp.index.min().date()) if len(lp) else None,
                    "carried": {k: v for k, v in carried.items() if k in cols},
                    "revisions": revisions,
                    "revising_from": str(revise_from.date()) if revise_from is not None else None},
    }
    return out


# ─── Source errors: a print that jumps and snaps straight back ─────────────
# Yahoo serves occasional bad prints: USD/ZAR at -18% on 15 Nov 2024, back the
# next session; USD/VND dipping 1-2% on a run of Mondays in 2021. A real move
# does not undo itself to the tick a session later, and when markets do lurch
# and recover (March 2020, crude below zero) they do it together. So a print is
# set aside as a source error when it moves more than GLITCH_SIGMAS of the
# series' usual daily move (and at least 1% for a price), the next print
# reverses at least nine tenths of it, fewer than GLITCH_CROWD series do
# the same that session, and the session is not market-wide: fewer than
# GLITCH_MARKET_SHARE of the panel's series moved beyond GLITCH_MARKET_SIGMAS.
# In March 2020 a few real prints reversed almost exactly the next day (US
# utilities -11% on the 16th, the 30-year yield's record low on the 9th) and
# were set aside until 3.12.0. The share is 35-62% on those sessions and at
# most 9% on every session with a source error, so 20% separates them. Measured over the archive from 2015: about seven a
# year, nearly all thin currency pairs. A set-aside print is treated as no
# print (the previous one is carried); the store keeps the source's value, and
# the screen is applied to every panel built from it, so a replay sees the
# same panel. The newest print cannot be confirmed yet: a move of twice the
# threshold there is only named, never changed.
GLITCH_SIGMAS = 10.0
GLITCH_RETURN = 0.1
GLITCH_MIN_MOVE = 0.01
GLITCH_CROWD = 4
GLITCH_MARKET_SIGMAS = 5.0
GLITCH_MARKET_SHARE = 0.20
GLITCH_MARKET_MIN = 10           # series, so a small panel cannot call itself a market
GLITCH_SCALE_WINDOW = 250
GLITCH_RECENT = 20               # sessions a notice looks back over


def _spikes(prints: pd.DataFrame) -> tuple[list[tuple[str, pd.Timestamp]], list[tuple[str, pd.Timestamp]]]:
    """``(confirmed, unconfirmed)``: source errors to set aside, and newest prints to name."""
    found, newest = [], []
    judged = pd.Series(0, index=prints.index)      # series with a usual move, per session
    moved = judged.copy()                          # of those, how many moved far beyond it
    for c in prints.columns:
        s = prints[c].dropna()
        if len(s) < 62:
            continue
        v = s.to_numpy(dtype="float64")
        pos = bool((v > 0).all())
        x = np.log(v) if pos else v
        d = np.diff(x)
        scale = (pd.Series(np.abs(d)).rolling(GLITCH_SCALE_WINDOW, min_periods=60).median()
                 .shift(1).to_numpy() * 1.4826)
        ok = np.isfinite(scale) & (scale > 0)
        judged.loc[s.index[1:][ok]] += 1
        moved.loc[s.index[1:][ok & (np.abs(d) > GLITCH_MARKET_SIGMAS * scale)]] += 1
        a, b, sc = d[:-1], d[1:], scale[:-1]
        with np.errstate(invalid="ignore", divide="ignore"):
            big = np.isfinite(sc) & (sc > 0) & (np.abs(a) > GLITCH_SIGMAS * sc)
            if pos:
                big &= np.abs(a) >= GLITCH_MIN_MOVE
            back = (np.sign(a) != np.sign(b)) & (np.abs(a + b) <= GLITCH_RETURN * np.abs(a))
        for i in np.flatnonzero(big & back):
            found.append((str(c), pd.Timestamp(s.index[i + 1])))
        sl = scale[-1]
        if np.isfinite(sl) and sl > 0 and abs(d[-1]) > 2 * GLITCH_SIGMAS * sl \
                and (not pos or abs(d[-1]) >= GLITCH_MIN_MOVE):
            newest.append((str(c), pd.Timestamp(s.index[-1])))
    if found:
        per_day = pd.Series([t for _, t in found]).value_counts()
        lurch = (moved >= GLITCH_MARKET_MIN) & (moved >= GLITCH_MARKET_SHARE * judged)
        found = [(c, t) for c, t in found if per_day[t] < GLITCH_CROWD and not lurch[t]]
    if newest and len(newest) >= GLITCH_CROWD:
        newest = []                  # the whole market moved
    return found, newest


def screen_glitches(df: pd.DataFrame | None) -> pd.DataFrame | None:
    """The panel with confirmed source errors set aside (see GLITCH_SIGMAS)."""
    if df is None or df.empty or "DATE" not in df.columns:
        return df
    prints = _prints(df)
    found, newest = _spikes(prints)
    if not found and not newest:
        return df
    out = df.copy()
    out.attrs = dict(df.attrs)
    if found:
        ix = pd.DatetimeIndex(prints.index)
        mask = unpack_mask(df.attrs.get("printed"), df.index)
        for c, t in found:
            col = prints[c]
            pos = int(ix.get_loc(t))
            prev = col.iloc[:pos].last_valid_index()
            nxt = col.iloc[pos + 1:].first_valid_index()
            stop = int(ix.get_loc(nxt)) if nxt is not None else len(ix)
            fill = col.loc[prev] if prev is not None else np.nan
            out.iloc[pos:stop, out.columns.get_loc(c)] = fill
            if mask is not None and c in mask.columns:
                mask.iloc[pos, mask.columns.get_loc(c)] = False
        if mask is not None:
            out.attrs["printed"] = pack_mask(mask)
        out.attrs["panel_fingerprint"] = _panel_fingerprint(out.set_index("DATE"))
    out.attrs["glitches"] = {"set_aside": [(c, str(t.date())) for c, t in found],
                             "unconfirmed": [(c, str(t.date())) for c, t in newest]}
    return out


def with_fills(df: pd.DataFrame | None, fills: pd.DataFrame | None) -> pd.DataFrame | None:
    """``df`` with the closes rebuilt from hourly bars (``data.hourly``) where it has no print.

    A print of the source's, posted before or after, always wins. Only the cells
    the fills change differ, and what follows them carries the filled value
    forward until the next print. ``attrs["hourly"]`` names each filled cell,
    {series: [YYYY-MM-DD, ...]}; the fingerprint follows the content.
    """
    if df is None or df.empty or fills is None or fills.empty:
        return df
    prints = _prints(df)
    f = fills.reindex(columns=[c for c in fills.columns if c in prints.columns])
    f = f[f.index.isin(prints.index)]
    gaps = f.notna() & prints.reindex(index=f.index, columns=f.columns).isna()
    if not gaps.to_numpy().any():
        return df
    merged = _merge_archive(None, prints.combine_first(f.where(gaps)), pd.Timestamp(prints.index.min()))
    keep = pd.to_datetime(merged["DATE"]).isin(pd.to_datetime(df["DATE"])).to_numpy()
    mask = unpack_mask(merged.attrs.get("printed"), merged.index)
    merged = merged.loc[keep].reset_index(drop=True)
    attrs = dict(df.attrs or {})
    attrs["printed"] = pack_mask(mask.loc[keep].reset_index(drop=True)) if mask is not None else None
    attrs["hourly"] = {c: [f"{d:%Y-%m-%d}" for d in gaps.index[gaps[c]]] for c in gaps.columns if gaps[c].any()}
    merged.attrs = attrs
    merged.attrs["panel_fingerprint"] = _panel_fingerprint(merged.set_index("DATE"))
    return merged


def _stored_fills() -> pd.DataFrame | None:
    """The store's rebuilt closes, or None without a store."""
    try:
        from data import store
        return store.archived("hourly") if store.store() is not None else None
    except Exception:  # noqa: BLE001 - a fill is an addition, never a reason to fail the panel
        return None


def fetch_commodity_dataset(
    start_date: pd.Timestamp | str,
    end_date: pd.Timestamp | str,
    force: bool = False,
) -> tuple[pd.DataFrame | None, str | None]:
    """The shared model matrix (:func:`_fetch_panel`), with the closing run's rebuilt closes
    where the source posted no daily bar (:func:`with_fills`) and source errors set aside
    (:func:`screen_glitches`)."""
    df, err = _fetch_panel(start_date, end_date, force=force)
    return screen_glitches(with_fills(df, _stored_fills())), err


#: The panel last handed to the store by this process (:func:`_fetch_panel`).
_kept_panel: tuple | None = None


def _fetch_panel(
    start_date: pd.Timestamp | str,
    end_date: pd.Timestamp | str,
    force: bool = False,
    keep: bool = True,
) -> tuple[pd.DataFrame | None, str | None]:
    """The shared model matrix: the archive's settled prints, and a live pull for the rest.

    Without an archive (``data.store`` not configured, or unreachable) this is
    exactly the live build, :func:`_assemble_dataset`. With one, the live pull
    starts ``ARCHIVE_OVERLAP_DAYS`` before the archive's last session (the
    whole window when the archive is empty, stale, or lacks a column the
    universe now holds), the two are merged by :func:`_merge_archive`, and the
    settled sessions (all but the newest) are saved back in the background
    (not with ``keep=False``: the closing run's polls while it waits, whose
    record is saved once, just before its Reads).
    When the live pull fails outright, the archive alone is served, with
    ``attrs["source"] == "archive"``.
    """
    from data import store
    arch = store.archived("panel")
    if arch is None:
        return _assemble_dataset(start_date, end_date, force=force)
    start, end = pd.Timestamp(start_date).normalize(), pd.Timestamp(end_date).normalize()
    arch = arch[(arch.index >= start) & (arch.index <= end)]
    short = (not arch.empty
             and arch.index.min() <= start + pd.Timedelta(days=10)
             and arch.index.max() >= end - pd.Timedelta(days=ARCHIVE_FRESH_DAYS))
    live_from = arch.index.max() - pd.Timedelta(days=ARCHIVE_OVERLAP_DAYS) if short else start
    live, err = _assemble_dataset(live_from, end_date, force=force)
    rescaled: dict[str, float] = {}
    if short and live is not None:
        grown = [c for c in live.columns if c != "DATE" and c not in arch.columns]
        rescaled = _rescaled(live, arch)
        if grown or rescaled:
            log.info("Archive lacks %s, source rescaled %s: fetching the whole window live once.",
                     grown, rescaled)
            full, full_err = _assemble_dataset(start, end_date, force=force)
            if full is not None:
                live, err = full, full_err
            elif rescaled:
                # The short pull stands, without the rescaled series: they are
                # carried from the archive, one scale throughout, and named; the
                # next run tries the whole window again.
                keep = live.attrs
                live = live.drop(columns=[c for c in rescaled if c in live.columns])
                live.attrs = keep
                rescaled = {}
    if live is None and arch.empty:
        return None, err
    if live is not None and str(live.attrs.get("source")) == "stale-snapshot" and not arch.empty:
        live = None                     # the archive is the better last-good copy
    df = _merge_archive(live, arch, start)
    if df is not None and rescaled:
        df.attrs.setdefault("archive", {})["rescaled"] = {k: v for k, v in rescaled.items() if k in df.columns}
    if df is None or df.empty:
        return None, err or "The archive and the live pull were both empty."
    if keep and live is not None and len(df) > 1:
        settled = _prints(df).iloc[:-1]
        # A cached pull this process has already handed to the store holds nothing
        # new; comparing it again cost every reload two seconds.
        global _kept_panel
        mark = (store.store(), _panel_fingerprint(df), str(df.index.max()))
        if (str(live.attrs.get("source")) != "cache" or mark != _kept_panel
                or store.status().get("error")):
            store.save("panel", settled)
            _kept_panel = mark
    return df, None


def _panel_fingerprint(df: "pd.DataFrame", *, content: bool = True) -> str:
    """A short digest of the panel — membership, span, and SETTLED CONTENT.

    The original version hashed shape and membership only, on the reasoning that
    prices legitimately move on the newest bar so a content digest would change
    every run and say nothing. That reasoning was half right and the omission was
    material: two fetches minutes apart produced IDENTICAL fingerprints while the
    engine's settled `ConvictionRaw` differed by 50% on a past date. The digest
    reported "nothing changed" during an actual repaint, which is the one job it
    had.

    The fix is to hash content while EXCLUDING the newest row. Intraday ticking
    lives entirely in that last bar, so dropping it keeps the digest stable
    through a session — but any change to a settled value, from a vendor
    revision, a snapshot/live mismatch, or a differing fill, moves it
    immediately. A digest that is stable when it should be and moves when
    history moves is the one worth printing to the console.

    `content=False` recovers the old membership-only behaviour, for callers that
    genuinely want to ask "is this the same cross-section" independently of the
    values in it.
    """
    import hashlib
    h = hashlib.sha256()
    cols = sorted(str(c) for c in df.columns)
    h.update(("\n".join(cols)).encode("utf-8"))
    try:
        h.update(f"||{df.index.min()}|{df.index.max()}|{len(df)}".encode("utf-8"))
    except Exception:            # noqa: BLE001 - a digest must never break a run
        h.update(b"||?")
    if content:
        try:
            settled = df.iloc[:-1] if len(df) > 1 else df.iloc[:0]
            # float64 bytes in a fixed column order: exact, and independent of
            # however pandas chooses to lay the frame out internally.
            for c in cols:
                if c in settled.columns:
                    v = pd.to_numeric(settled[c], errors="coerce").to_numpy(dtype="float64")
                    h.update(np.ascontiguousarray(v).tobytes())
        except Exception:        # noqa: BLE001 - never break a run over a digest
            h.update(b"||content-unavailable")
    return h.hexdigest()[:12]


def _fetch_catalogue_targets(
    index: pd.Index,
    have: pd.Index,
    start_date: pd.Timestamp | str,
    end_date: pd.Timestamp | str,
    force: bool = False,
) -> dict[str, pd.Series]:
    """Price columns for catalogue targets the macro universe does not carry.

    Aligned to the macro index and forward-filled, exactly as the exogenous
    (sheet) targets are — same spine, same treatment, so a target's column
    means the same thing regardless of which map it came from. A ticker that
    fails to fetch is simply omitted, leaving the existing "target column
    missing" guard to report it, rather than breaking the whole dataset.

    Iterates ``CATALOGUE_TARGETS`` — the catalogue frozen at import — never
    ``ALL_TARGETS``, which grows with every free-form symbol any session types.
    Iterating the live dict pulled one user's stock into every later user's
    panel, where it became a predictor of Gold and moved every published fair
    value (the panel fingerprint changed with it).

    Fetched over the caller's ``(start_date, end_date)`` rather than the
    frame's first and last row, so the key matches the app's own OHLCV fetch
    for the same target over the same window: one download, not two.
    """
    missing = [(n, t) for n, t in CATALOGUE_TARGETS.items()
               if n not in have and is_yfinance_ticker(t)]
    if not missing:
        return {}
    out: dict[str, pd.Series] = {}
    try:
        got = fetch_ohlcv([t for _, t in missing], start_date, end_date,
                          force=force) or {}
    except Exception as e:  # noqa: BLE001
        log.warning("Catalogue target fetch skipped: %s", e)
        return {}
    for _name, _tkr in missing:
        o = got.get(_tkr)
        if o is None or getattr(o, "empty", True) or "Close" not in o.columns:
            continue
        ser = o["Close"]
        ser.index = pd.DatetimeIndex(ser.index).normalize()
        ser = ser[~ser.index.duplicated(keep="last")]
        out[_name] = ser.reindex(index)     # unfilled: the caller reads the print mask off it
    return out


def _fetch_exogenous_targets(index: pd.Index, force: bool = False) -> dict[str, pd.Series]:
    """Fetch non-yfinance target series and align them to the macro ``index``.

    Returns a ``{column_name: aligned_series}`` map. Resilient: any source that
    fails (live and cache both unavailable) is skipped.
    """
    out: dict[str, pd.Series] = {}
    from data.sheets import SHEET_SOURCES, fetch_sheet_series
    for _name in SHEET_SOURCES:
        try:
            s = fetch_sheet_series(_name, index.min(), index.max(), force=force)
            if s is not None and not s.empty:
                out[_name] = s.reindex(index)   # unfilled, as above
        except Exception as e:  # noqa: BLE001
            log.warning("Exogenous %s fetch skipped: %s", _name, e)
    return out


def fetch_stock_target_series(
    ticker: str,
    start_date: pd.Timestamp | str,
    end_date: pd.Timestamp | str,
    force: bool = False,
) -> pd.Series | None:
    """Close series for a single free-form stock target.

    Individual-stock targets (config.is_stock_target) are deliberately
    NOT part of the shared model matrix: the matrix's composition is fixed by
    configuration (see the module docstring), and a stock column in it would be
    one more predictor for every other target. The caller joins this series to
    a private copy of the matrix for the run that needs it.

    Reuses fetch_ohlcv (two-tier cache + circuit breaker + stale fallback) — a
    later Swayam OHLCV fetch of the SAME ticker is then a cache hit, so this
    costs no extra network call overall.

    Returns ``None`` if nothing usable came back.
    """
    ohlcv_map = fetch_ohlcv([ticker], start_date, end_date, force=force) or {}
    return _close_series(ohlcv_map.get(ticker))

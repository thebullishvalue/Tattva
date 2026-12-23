"""A session's close rebuilt from the source's hourly bars, for a daily bar the source never posted.

Yahoo sometimes does not post a finished session's daily bar: on 22 Dec 2026
SPY's daily series went from 21 Dec to 23 Dec, and so did most ETFs and the
non-US indices, more than a day after the close, while its hourly series held
seven bars of SPY's 22 Dec session. The closing run waits for the daily bar
first (``pipeline.closing.wait_for_source``); only once that wait is spent does
it ask for the close here.

A close is taken only where the venue's calendar says the session ran and the
hourly bars reach its end: the last bar must start within ``END_SLACK`` of the
session's close, so a day whose afternoon is missing gives nothing rather than
a midday price. Crypto's session is the UTC day. Three kinds are never rebuilt
(``never_rebuilt``): currencies and the Treasury yields have no single session
end to check against, a future's daily close is the exchange's settlement, not
its last trade (rebuilt, natural gas was 12% off), and the volatility indices
are set after the last hourly bar (VIX 10% off once). Their daily bars are the
ones the source posts on time.

Measured against the source's own daily closes, every input, 20 Nov to 23 Dec
2026 (3,068 sessions): median gap 0.02%, 99th percentile 0.39%, largest 1.2%
(Nifty Midcap 50 on 30 Nov; NSE's close is a 30-minute average). By venue the
median is 0.00-0.10%. Korea's hourly bars stop short of the close, so KOSPI and
KOSDAQ are never rebuilt; the end check sees to that.

These closes are kept apart from the source's daily prints (the store's
``hourly`` kind) and used only where no daily print exists; a daily bar posted
later wins wherever it lands (``apply_fills``).
"""

from __future__ import annotations

import pandas as pd

from data.calendars import _CRYPTO, _get_calendar, resolve_exchange

#: The last hourly bar must start this close to the session's end.
END_SLACK = pd.Timedelta(minutes=75)

#: Indices whose official value is set after the last hourly bar, or that are not prices.
_NOT_REBUILT = {"^VIX", "^MOVE", "^TNX", "^TYX", "^FVX", "^IRX"}


def never_rebuilt(ticker: str) -> bool:
    """A currency, a future, a Treasury yield or a volatility index."""
    t = str(ticker)
    return t.endswith("=X") or t.endswith("=F") or t in _NOT_REBUILT


def session_window(ticker: str, day) -> tuple[pd.Timestamp, pd.Timestamp] | None:
    """(open, close) in UTC of ``ticker``'s session on ``day``; None when it cannot be checked."""
    day = pd.Timestamp(day).normalize()
    if never_rebuilt(ticker):
        return None
    mic = resolve_exchange(ticker)
    if mic == _CRYPTO:
        start = day.tz_localize("UTC")
        return start, start + pd.Timedelta(days=1)
    cal = _get_calendar(mic)
    if cal is None:
        return None
    try:
        if not cal.is_session(day):
            return None
        return (pd.Timestamp(cal.session_open(day)).tz_convert("UTC"),
                pd.Timestamp(cal.session_close(day)).tz_convert("UTC"))
    except Exception:  # noqa: BLE001 - a calendar outside its range: no check, no close
        return None


def close_from_bars(bars: pd.Series, window: tuple[pd.Timestamp, pd.Timestamp]) -> float | None:
    """The close of the session ``window`` from one ticker's hourly closes (UTC-aware index)."""
    s = bars.dropna()
    if s.empty:
        return None
    ix = pd.DatetimeIndex(s.index)
    ix = ix.tz_localize("UTC") if ix.tz is None else ix.tz_convert("UTC")
    s = pd.Series(s.to_numpy(), index=ix).sort_index()
    opened, closed = window
    inside = s[(s.index >= opened) & (s.index < closed)]
    if inside.empty or inside.index[-1] < closed - END_SLACK:
        return None
    return float(inside.iloc[-1])


def hourly_bars(tickers, day) -> pd.DataFrame:
    """Hourly closes of ``tickers`` around ``day``, one column a ticker, UTC index."""
    from data.fetcher import _download_classified, yfinance_circuit
    day = pd.Timestamp(day).normalize()
    raw = yfinance_circuit.call(
        _download_classified, tickers=list(tickers), start=str((day - pd.Timedelta(days=1)).date()),
        end=str((day + pd.Timedelta(days=2)).date()), interval="1h", prepost=False,
        auto_adjust=False, progress=False, threads=True)
    close = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]].set_axis(list(tickers), axis=1)
    if isinstance(close, pd.Series):
        close = close.to_frame(list(tickers)[0])
    return close


def session_closes(names_to_tickers: dict[str, str], day, bars: pd.DataFrame | None = None) -> dict[str, float]:
    """{name: close} for the named series whose session on ``day`` the hourly bars cover."""
    windows = {n: (t, session_window(t, day)) for n, t in names_to_tickers.items()}
    windows = {n: (t, w) for n, (t, w) in windows.items() if w is not None}
    if not windows:
        return {}
    if bars is None:
        bars = hourly_bars(sorted({t for t, _ in windows.values()}), day)
    out = {}
    for name, (ticker, window) in windows.items():
        if ticker in bars.columns:
            v = close_from_bars(bars[ticker], window)
            if v is not None:
                out[name] = v
    return out

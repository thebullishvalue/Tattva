"""
Tattva — data preparation: from the shared model matrix to one target's panel.

Pure pandas. ``prepare`` turns the fetched frame into what the engines read
(the target's price on its own session calendar and the explanatory panel
beside it) or raises :class:`PrepError` saying which stage failed.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from core.config import (_US_EQUITY_COMPLEX, ALL_TARGETS, EPOCH, INDEX_TARGETS, MIN_DATA_POINTS, fetch_window,
                         RAW_YIELD_PREDICTORS, STOCK_TARGET_MARKETS, InstrumentConfig, get_instrument_config)
from core.logger_config import console
from data.calendars import resolve_exchange, session_mask

__all__ = ["EPOCH", "fetch_window", "PrepError", "PreparedPanel", "prepare", "config_for", "log_report", "DATE_COL"]

DATE_COL = "DATE"

#: A target must have changed price on at least this share of its last
#: LIVENESS_WINDOW sessions to be valued.
LIVENESS_WINDOW = 252
LIVENESS_FLOOR = 0.50

#: Sessions a target may go without a print of its own before its feed counts
#: as stopped. Measured on the catalogue, Dec 2026: over the last 750 sessions
#: no live target missed more than 2 in a row, and one dead feed had missed 96.
FEED_STOPPED_AFTER = 10

#: A typed symbol whose five-session moves rank-correlate at least this much
#: with a panel series is that series in another wrapper (GLD and gold futures,
#: VOO and the S&P 500). Measured 28 Dec 2026 on some 40 symbols: such funds
#: read 0.95 and up, and no single stock passed 0.92 (Exxon and its sector).
COPY_CORR = 0.95
COPY_SPAN = 5
#: Rows each pair is judged on, its first ones, so that the answer does not
#: change as sessions are added; fewer than COPY_MIN_ROWS decide nothing.
COPY_ROWS = 504
COPY_MIN_ROWS = 126


class PrepError(Exception):
    """Data preparation could not produce a usable panel.

    ``user_message`` is what the page shows; ``report`` is the stage-by-stage
    row accounting gathered up to the failure.
    """

    def __init__(self, title: str, detail: str, user_message: str, report: dict | None = None):
        super().__init__(f"{title}: {detail}")
        self.title = title
        self.detail = detail
        self.user_message = user_message
        self.report = report or {}


@dataclass
class PreparedPanel:
    target: str
    calendar: pd.DatetimeIndex
    price: pd.Series                 # target price level, indexed by calendar
    panel: pd.DataFrame              # explanatory price levels, same index
    features: list[str]
    config: InstrumentConfig
    report: dict = field(default_factory=dict)
    printed: pd.DataFrame | None = None   # true print mask, when the fetch carried one

    @property
    def date_range(self) -> str:
        if len(self.calendar):
            return f"{self.calendar[0].date()}_{self.calendar[-1].date()}"
        return "n0"

    @property
    def cache_key(self) -> str:
        return (f"fvo{self.config.forecast_horizon}|{self.target}|"
                f"{'|'.join(sorted(self.features))}|{self.date_range}")


def config_for(target: str) -> InstrumentConfig:
    try:
        return get_instrument_config(target)
    except KeyError:
        return InstrumentConfig()


class FeedStopped(PrepError):
    """The target's source has posted nothing for more than ``FEED_STOPPED_AFTER`` sessions."""


def own_prints(df: pd.DataFrame, target: str) -> pd.Series | None:
    """Which rows of ``df`` hold the target's own print; None when the fetch did not record it."""
    from data.fetcher import unpack_mask
    mask = unpack_mask((df.attrs or {}).get("printed"), df.index)
    if mask is None or target not in mask.columns or not mask[target].any():
        return None
    return mask[target]


def find_copies(price: pd.Series, panel: pd.DataFrame) -> list[str]:
    """Columns of ``panel`` that are ``price`` under another name (``COPY_CORR``)."""
    s = np.log(price.where(price > 0)).diff(COPY_SPAN)
    out = []
    for c in panel.columns:
        v = pd.to_numeric(panel[c], errors="coerce")
        pair = pd.concat([s, np.log(v.where(v > 0)).diff(COPY_SPAN)], axis=1).dropna().head(COPY_ROWS)
        if len(pair) >= COPY_MIN_ROWS:
            r = pair.rank().corr().iloc[0, 1]
            if np.isfinite(r) and abs(r) >= COPY_CORR:
                out.append(c)
    return out


def prepare(df: pd.DataFrame, target: str, *, stopped_ok: bool = False) -> PreparedPanel:
    """Build ``target``'s panel from the shared model matrix ``df``.

    ``stopped_ok`` keeps a target whose feed has stopped, through its last print:
    for grading the past, where dropping it would leave only the survivors.
    """
    cfg = config_for(target)
    ticker = ALL_TARGETS.get(target)
    exch = resolve_exchange(ticker) or "weekday"
    report: dict = {"target": target, "ticker": ticker, "exchange": exch,
                    "min_required": MIN_DATA_POINTS, "fwd_h": cfg.forecast_horizon,
                    "burn_in": int(cfg.fvo_burn_in),
                    "fingerprint": (df.attrs or {}).get("panel_fingerprint")}

    if target not in df.columns:
        raise PrepError(
            f"{target} has no prices", f"'{target}' not in fetched dataset — its source fetch failed.",
            "Yahoo Finance returned none this time, so it was not analysed. Pick another target, or "
            "use Refresh data in the rail in a few minutes.", report)
    if DATE_COL not in df.columns:
        raise PrepError("The market data has no dates", "the dataset has no DATE column.",
                        "Nothing could be analysed. Use Refresh data in the rail to fetch it again.", report)

    numeric = df.select_dtypes(include=[np.number]).columns.tolist()
    excluded = {target, *cfg.excluded_predictors}
    features = [c for c in numeric if c not in excluded and c not in STOCK_TARGET_MARKETS]
    report["feats_requested"] = len(features)

    data = df[[target] + features + [DATE_COL]].copy()
    data["_row"] = df.index
    report["rows_initial"] = len(data)
    data[DATE_COL] = pd.to_datetime(data[DATE_COL], errors="coerce", dayfirst=True)
    data = data.dropna(subset=[DATE_COL]).sort_values(DATE_COL)
    for col in [target] + features:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    # The fetched matrix is a Mon–Fri spine; a row on the target's own market
    # holiday carries its last close forward. Keep the target's real sessions.
    rows_pre = len(data)
    if len(data):
        mask = session_mask(ticker, data[DATE_COL])
        if mask.any():
            data = data[mask]
    report["rows_session"] = len(data)
    # The calendar ends at the target's own last print. A session its source has
    # not posted yet is a carried price, and valuing it put yesterday's price
    # under today's date: every crypto Read of 24 Dec 2026 was made that way.
    own = own_prints(df, target)
    report["carried_tail"] = 0
    if own is not None and len(data):
        seen = np.flatnonzero(own.reindex(data.index).fillna(False).to_numpy(dtype=bool))
        if len(seen):
            report["carried_tail"] = len(data) - 1 - int(seen[-1])
            if report["carried_tail"] > FEED_STOPPED_AFTER and not stopped_ok:
                last = f"{pd.Timestamp(data[DATE_COL].iloc[int(seen[-1])]):%d %b %Y}"
                raise FeedStopped(
                    "Target feed stopped",
                    f"{target}: no print since {last}, {report['carried_tail']} sessions.",
                    f"{target}'s price source has posted nothing since {last} "
                    f"({report['carried_tail']} sessions). It cannot be valued until the source returns.",
                    report)
            data = data.iloc[:int(seen[-1]) + 1]
    data = data.reset_index(drop=True)
    report["sessions_dropped"] = max(0, rows_pre - report["rows_session"])

    data[[target] + features] = data[[target] + features].ffill()
    data = data.dropna(subset=[target]).reset_index(drop=True)
    # The panel is ragged on purpose. A predictor that lists later keeps its
    # leading NaNs and joins the cross-section when its own print count allows
    # (the engine admits per instrument), so no predictor's listing date can
    # shorten the target's history. Only one that could never be admitted is
    # dropped here.
    # A typed fund that tracks something in the panel must not be valued against
    # it. If what it tracks is US equity as a basket, the other pieces of that
    # basket rebuild it too, so it takes a US index's exclusions.
    report["copies"] = []
    if target in STOCK_TARGET_MARKETS:
        others = [c for c in numeric if c != target and c not in STOCK_TARGET_MARKETS]
        copies = find_copies(data[target], df.loc[data["_row"], others].ffill().reset_index(drop=True))
        if set(copies) & {*_US_EQUITY_COMPLEX, *(n for n, m in INDEX_TARGETS.items() if m["kind"] == "us")}:
            copies += [c for c in _US_EQUITY_COMPLEX if c not in copies]
        report["copies"] = copies
        features = [f for f in features if f not in copies]

    before = list(features)
    features = [f for f in features if int(data[f].notna().sum()) >= cfg.fvo_min_prints]
    report["feats_dropped"] = [f for f in before if f not in features]
    report["rows_final"] = len(data)
    report["feats_kept"] = len(features)

    # A target whose own price has stopped updating cannot be valued: every
    # row is a carried quote.
    tail = data[target].tail(LIVENESS_WINDOW)
    live = float((tail.diff().abs() > 0).mean()) if len(tail) > 1 else 0.0
    report["live_share"] = live
    if live < LIVENESS_FLOOR:
        raise PrepError(
            f"{target} has stopped updating",
            f"{target}: {tail.nunique()} distinct prices in the last {len(tail)} sessions "
            f"({live:.0%} of sessions changed).",
            f"Its price changed on only {live:.0%} of the last {len(tail)} sessions, so it cannot be valued. "
            f"Pick another target from the rail.", report)

    if len(data) < MIN_DATA_POINTS:
        raise PrepError(
            f"{target} has too little history",
            f"{target}: {len(data)} usable {exch} sessions after cleaning, need ≥{MIN_DATA_POINTS}. "
            f"Fetched {report['rows_initial']} rows → {report['rows_session']} after session spine → "
            f"{len(data)} with a target price.",
            f"It has prices for {len(data):,} sessions and the valuation needs {MIN_DATA_POINTS:,}. Pick a "
            f"target with more history.", report)
    if not features:
        raise PrepError(f"Nothing to value {target} against", f"{target}: every predictor was dropped for short history.",
                        "No other market has enough history beside it. Use Refresh data in the rail, or pick another "
                        "target.", report)
    if (data[target] <= 0).any():
        raise PrepError(
            f"{target} has prices at or below zero", f"{target}: contains values ≤ 0; the engine models log price.",
            "The valuation works on percentage moves and needs every price above zero, so it cannot "
            "be valued. Pick another target from the rail.", report)

    # Raw yield LEVELS are rate series, not prices: they print at or below zero
    # and are not instruments the target can be valued against. The Treasury
    # ETF complex already carries the curve.
    yields = [f for f in features if f in RAW_YIELD_PREDICTORS]
    if yields:
        features = [f for f in features if f not in RAW_YIELD_PREDICTORS]
        report["yield_cols_dropped"] = len(yields)
        report["feats_kept"] = len(features)
    if not features:
        raise PrepError(f"Nothing to value {target} against", f"{target}: no price-level predictors survived.",
                        "Only interest rates were left to compare it with, and the valuation needs prices. Use "
                        "Refresh data in the rail, or pick another target.", report)

    cal = pd.DatetimeIndex(pd.to_datetime(data[DATE_COL].values))
    price = pd.Series(data[target].to_numpy(dtype=np.float64), index=cal, name=target)
    panel = data[features].astype(float)
    panel.index = cal
    printed = _print_mask(df, cal, features)
    # Which quotes are fresh prints decides which instruments the engine may
    # admit. Without the vendor's record the engine infers it, and the
    # valuation can differ — so the run says which it used.
    report["print_mask"] = "vendor" if printed is not None else "inferred"
    return PreparedPanel(target=target, calendar=cal, price=price, panel=panel,
                         features=features, config=cfg, report=report, printed=printed)


def _print_mask(df: pd.DataFrame, cal: pd.DatetimeIndex, features: list[str]) -> pd.DataFrame | None:
    """The fetch's own print mask on this panel, or None to let the engine infer it."""
    from data.fetcher import unpack_mask
    dates = pd.DatetimeIndex(pd.to_datetime(df[DATE_COL], errors="coerce"))
    mask = unpack_mask((df.attrs or {}).get("printed"), dates)
    if mask is None or not set(features).issubset(mask.columns):
        return None
    mask = mask[~mask.index.isna()]
    mask = mask[~mask.index.duplicated(keep="last")]
    return mask.reindex(index=cal, columns=features, fill_value=False)


def log_report(report: dict, stage: str = "complete") -> None:
    """Print the data-preparation trace to the run console."""
    dropped = report.get("feats_dropped", [])
    console.section("Panel")
    console.item("Target", f"{report.get('target')} · {report.get('ticker') or 'n/a'} · {report.get('exchange')}")
    console.item("Scoring horizon", f"{report.get('fwd_h', '?')}d")
    console.item("Rows", f"{report.get('rows_initial', '?')} fetched · {report.get('rows_session', '?')} on the "
                         f"session spine ({report.get('sessions_dropped', '?')} non-session removed) · "
                         f"{report.get('rows_final', '?')} final")
    console.item("Instruments", f"{report.get('feats_requested', '?')} requested · "
                                f"{report.get('feats_kept', '?')} in the valuation panel")
    if report.get("carried_tail"):
        console.item("Left out · no print yet", f"{report['carried_tail']} newest session(s) the target's "
                                                "source has not posted")
    if dropped:
        console.item("Dropped · too few prints",
                     f"{len(dropped)} → {', '.join(dropped[:6])}{'…' if len(dropped) > 6 else ''}")
    if report.get("copies"):
        console.item("Left out · the target itself", f"{len(report['copies'])} series that track or rebuild it")
    if report.get("yield_cols_dropped"):
        console.item("Dropped · yields", f"{report['yield_cols_dropped']} raw yield levels")
    if report.get("print_mask"):
        console.item("Print record", "vendor" if report["print_mask"] == "vendor"
                     else "inferred — the data carried no vendor print mask")
    if report.get("fingerprint"):
        console.item("Panel fingerprint", report["fingerprint"])
    if stage == "complete":
        console.checkpoint(f"Data spine ≥ {report.get('min_required')}", "OK")

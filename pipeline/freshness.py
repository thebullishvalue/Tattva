"""
Tattva — data freshness: how current the target's last session is, and what to say about it.

Pure: reads the shared model matrix and returns the status chip and the queued
notices the page shell renders under the command bar.
"""

from __future__ import annotations

from datetime import date, datetime, timezone

import numpy as np
import pandas as pd

from pipeline.prep import own_prints
from core.config import (ALL_TARGETS, GLOBAL_MACRO_MAP, INDEX_TARGETS_MAP, MACRO_SYMBOLS_YF,
                         SESSION_FRESH_FLOOR, STALENESS_DAYS)
from core.logger_config import console
from data.calendars import is_session, session_mask, trading_days_behind
from data.fetcher import GLITCH_RECENT, GLITCH_SIGMAS, REVISION_SESSIONS

from .prep import DATE_COL

def _day(v) -> str:
    """A stored ISO date as the notices write a day ("10 Dec 2026"); anything else as it came."""
    try:
        return pd.Timestamp(v).strftime("%d %b %Y")
    except (TypeError, ValueError):
        return str(v)


def _n(count: int, one: str, many: str) -> str:
    """``count`` and the noun that agrees with it: "1 predictor", "2 predictors"."""
    return f"{count:,} {one if count == 1 else many}"


#: Friendly column name → ticker, for resolving each column to its exchange.
_COLUMN_TICKERS = {**GLOBAL_MACRO_MAP, **MACRO_SYMBOLS_YF, **INDEX_TARGETS_MAP}


def freshness(df: pd.DataFrame, target: str, today: date | None = None) -> tuple[dict, list[dict]]:
    """``(status, notices)`` for ``target`` on the fetched frame ``df``.

    ``status`` is ``{"as_of", "behind", "label", "tone"}``. Freshness is counted
    in trading days on the target's own exchange calendar; "today" is the
    earlier of UTC and machine-local so a time-zone skew never overstates it.
    """
    _notices: list[dict] = []

    def _notice(kind: str, title: str, body: str) -> None:
        _notices.append({"kind": kind, "title": title, "body": body})

    _COL = {**_COLUMN_TICKERS, **ALL_TARGETS}
    _tgt_ticker = ALL_TARGETS.get(target)
    if today is None:
        today = min(datetime.now(timezone.utc).date(), datetime.now().date())
    _fresh = {"as_of": None, "behind": None, "label": "", "tone": "neutral"}
    if DATE_COL in df.columns:
        try:
            _all_dates = pd.to_datetime(df[DATE_COL], errors="coerce", dayfirst=True)
            _mask = _all_dates.notna()
            own = None
            if target in df.columns:
                _mask &= pd.to_numeric(df[target], errors="coerce").notna()
                # The session the target last PRINTED, where the valuation ends
                # (pipeline.prep): a carried price is not a current one.
                own = own_prints(df, target)
                if own is not None:
                    _mask &= own
            _cand = _all_dates[_mask]
            _sm = session_mask(_tgt_ticker, _cand) if len(_cand) else np.zeros(0, dtype=bool)
            _dates = _cand[_sm] if _sm.any() else _cand
            if len(_dates):
                latest_date = _dates.max().to_pydatetime().replace(tzinfo=None)
                behind = trading_days_behind(_tgt_ticker, latest_date.date(), today)
                _fresh.update(as_of=latest_date, behind=behind)
                if behind >= STALENESS_DAYS:
                    _fresh.update(label="STALE", tone="danger")
                elif behind >= 1:
                    _fresh.update(label=f"{behind}D BEHIND", tone="warning")
                else:
                    # "Current", not "live": this is end-of-day data that can be
                    # hours old; it is the newest session the source has.
                    _fresh.update(label="CURRENT", tone="success")
                ds = latest_date.strftime("%d %b %Y")
                if behind >= STALENESS_DAYS:
                    _notice(
                        "warning", "Latest data unavailable",
                        (f"Newest data is {ds} — {behind} trading days behind. The price source "
                         f"(yfinance) hasn't published more recent data, so every signal below "
                         f"reflects {ds}, not today. Use Refresh data in the rail once the "
                         f"source updates."),
                    )
                elif behind >= 1:
                    _notice(
                        "info", "Data freshness",
                        f"Signals are as of {ds} ({behind} trading day"
                        f"{'s' if behind > 1 else ''} behind — today's bar may not be published yet).",
                    )

                # Predictors refilled from a cached snapshot (data.fetcher's
                # rate-limit recovery). Read off the frame itself, so a frame
                # served from cache carries its own warning — it used to live in
                # a per-session registry that a cached frame arrived without.
                _stale_backfills = (df.attrs or {}).get("stale_backfills") or {}
                if _stale_backfills:
                    _sb_items = sorted(_stale_backfills.items(), key=lambda kv: kv[1])
                    _sb_preview = ", ".join(f"{k} (as of {_day(v)})" for k, v in _sb_items[:5])
                    _sb_more = f" +{len(_sb_items) - 5} more" if len(_sb_items) > 5 else ""
                    _notice(
                        # WARNING, not info: a snapshot-reconstructed column is
                        # reindexed onto this run's calendar and ffilled, so it is
                        # a DIFFERENT SERIES from a live pull, not a staler one —
                        # and every published date can move with it.
                        "warning", "Predictors carried from snapshot — history differs",
                        f"{_n(len(_sb_items), 'predictor was', 'predictors were')} rate-limited this fetch and refilled "
                        f"from a prior cached snapshot: {_sb_preview}{_sb_more}. A rebuilt column "
                        f"is not merely staler than a live one — it is a different series, so "
                        f"this run's published history may differ from a run that fetched "
                        f"cleanly. Compare the panel fingerprint before treating past values as "
                        f"final; refresh once the source is healthy for an authoritative record.",
                    )

                # The archive (data/store.py): what it supplied this fetch.
                _arch = (df.attrs or {}).get("archive") or {}
                if (df.attrs or {}).get("source") == "archive":
                    _notice(
                        "warning", "Live pull failed — serving the archive",
                        f"The price source returned nothing this fetch, so the panel is the archive's "
                        f"settled sessions only, through {_day(_arch['through']) if _arch.get('through') else 'its last save'}. "
                        f"The newest session is missing until a live pull succeeds; use Refresh data "
                        f"in the rail once the source recovers.",
                    )
                _carried = _arch.get("carried") or {}
                if _carried:
                    _c_items = sorted(_carried.items(), key=lambda kv: kv[1])
                    _c_preview = ", ".join(f"{k} (last print {_day(v)})" for k, v in _c_items[:5])
                    _c_more = f" +{len(_c_items) - 5} more" if len(_c_items) > 5 else ""
                    _one = len(_c_items) == 1
                    _notice(
                        "info", "Predictors carried from the archive",
                        f"{_n(len(_c_items), 'predictor was', 'predictors were')} missing from this pull "
                        f"and {'is' if _one else 'are'} carried from the archive: {_c_preview}{_c_more}. "
                        f"{'Its' if _one else 'Their'} history is the stored prints, unchanged; only the "
                        f"sessions since the last print are carried forward, and the next pull that "
                        f"returns {'it' if _one else 'them'} fills those in.",
                    )
                _rev = _arch.get("revisions") or {}
                if _rev:
                    _r_items = sorted(_rev.items(), key=lambda kv: -kv[1])
                    _r_preview = ", ".join(f"{k} ({n:,})" for k, n in _r_items[:5])
                    _r_more = f" +{len(_r_items) - 5} more" if len(_r_items) > 5 else ""
                    _notice(
                        "info", "The source revised stored prints",
                        f"{_n(sum(_rev.values()), 'settled print now reads', 'settled prints now read')} "
                        f"differently at the source, more than {REVISION_SESSIONS} sessions after they settled: "
                        f"{_r_preview}{_r_more}. The newest values are used; the archive keeps the earlier "
                        f"ones beside them, so every kept Read can still be replayed on what it read.",
                    )
                _resc = _arch.get("rescaled") or {}
                if _resc:
                    _notice(
                        "info", "The source rescaled a series",
                        f"The source now prints {', '.join(f'{k} (x{v:.4g})' for k, v in sorted(_resc.items()))} "
                        f"on a new scale over its whole history (a split or a unit change). Its full history "
                        f"was read again, so the series runs on one scale with no false jump; the archive "
                        f"keeps the earlier values beside the new ones.",
                    )

                # Source errors (data.fetcher.screen_glitches): a print that
                # jumped and snapped straight back is set aside; a large move on
                # the newest print is named until the next session confirms it.
                _gl = (df.attrs or {}).get("glitches") or {}
                _recent = set(str(pd.Timestamp(d).date()) for d in _all_dates.sort_values()[-GLITCH_RECENT:])
                _set = [(c, d) for c, d in _gl.get("set_aside", []) if d in _recent]
                if _set:
                    _notice(
                        "info", "Source errors set aside",
                        f"{_n(len(_set), 'print', 'prints')} jumped and snapped straight back the next session, "
                        f"which a market does not do and a bad print does: "
                        f"{', '.join(f'{c} ({_day(d)})' for c, d in _set[:5])}"
                        f"{f' +{len(_set) - 5} more' if len(_set) > 5 else ''}. "
                        f"{'It is' if len(_set) == 1 else 'They are'} treated as no print (the previous one is "
                        f"carried); the source's value stays in the archive.",
                    )
                # Closes rebuilt from hourly bars (data.hourly) where the source
                # never posted the session's daily bar.
                _hr = {}
                for c, days in ((df.attrs or {}).get("hourly") or {}).items():
                    for d in days:
                        if d in _recent:
                            _hr[d] = _hr.get(d, 0) + 1
                if _hr:
                    _notice(
                        "info", "Closes rebuilt from hourly bars",
                        f"The source posted no daily bar for "
                        f"{', '.join(f'{n} inputs on {_day(d)}' for d, n in sorted(_hr.items()))}; their closes "
                        f"were taken from its hourly bars, which match its daily closes to a median 0.02% (at "
                        f"most about 1%). A daily bar posted later replaces them.",
                    )
                _unc = _gl.get("unconfirmed") or []
                if _unc:
                    _notice(
                        "warning", "A newest print looks out of line",
                        f"{', '.join(f'{c} ({_day(d)})' for c, d in _unc[:5])} moved more than "
                        f"{int(2 * GLITCH_SIGMAS)} times {'its' if len(_unc) == 1 else 'their'} usual daily move on "
                        f"the newest session, alone. It is used as printed; if the next session snaps it back, "
                        f"it will be set aside as a source error. Read anything leaning on it with care.",
                    )

                # Session completeness (exchange-aware): of the inputs whose market
                # was OPEN on the panel's newest date, how many actually posted a
                # fresh value rather than a carried-forward one? Markets that were
                # closed that day are legitimately carried and excluded, so a
                # foreign holiday does not trip a false "partial session".
                num = df.select_dtypes(include=[np.number])
                _panel_last = _all_dates.max()
                if len(num) >= 2 and pd.notna(_panel_last):
                    cols = list(num.columns)
                    last_r = num.iloc[-1].to_numpy(dtype=np.float64)
                    prev_r = num.iloc[-2].to_numpy(dtype=np.float64)
                    finite = np.isfinite(last_r) & np.isfinite(prev_r)
                    should_post = np.array(
                        [is_session(_COL.get(c), _panel_last.date()) for c in cols])
                    judged = finite & should_post
                    denom = int(judged.sum())
                    if denom >= 3:
                        fresh_frac = float(((last_r != prev_r) & judged).sum() / denom)
                        # A session still in progress is expected to be mostly
                        # carried forward — that is not a data problem.
                        if fresh_frac < SESSION_FRESH_FLOOR and _panel_last.date() < today:
                            _notice(
                                "warning", "Partial latest session",
                                (f"Only {fresh_frac:.0%} of the markets open on "
                                 f"{_panel_last:%d %b %Y} have posted — the rest are forward-filled "
                                 f"from the prior session, so the inputs behind the latest reading "
                                 f"are stale. Treat it as provisional; refresh once those markets post."),
                            )

                # The target's own last genuine print. Its column is forward-filled
                # across days it did not post, and continuous prices do not repeat
                # exactly, so a run of identical closes at the tail is a carried
                # value. One rule for every source — the sheet targets used to be
                # re-fetched here, on every rerun, to answer the same question.
                if target in df.columns:
                    tv = pd.to_numeric(df[target], errors="coerce").to_numpy()
                    j = len(tv) - 1
                    while j > 0 and np.isfinite(tv[j]) and tv[j] == tv[j - 1]:
                        j -= 1
                    t_last = (pd.Timestamp(_all_dates.iloc[j]).to_pydatetime()
                              if j < len(tv) - 1 and pd.notna(_all_dates.iloc[j]) else None)
                    if t_last is not None and own is None:      # else the status above says it
                        t_behind = trading_days_behind(_tgt_ticker, t_last.date(), today)
                        if t_behind >= 1:
                            if is_session(_tgt_ticker, today) and t_behind == 1:
                                _notice(
                                    "info", f"{target} price not yet updated",
                                    (f"Today's bar is carried forward from {t_last:%d %b %Y} — the "
                                     f"market is open but the last fetch did not return a new price "
                                     f"for it. Refresh data in the rail to pull the latest."),
                                )
                            else:
                                _notice(
                                    "warning", f"{target} data is lagging",
                                    (f"This target last updated {t_last:%d %b %Y} ({t_behind} trading "
                                     f"day{'s' if t_behind > 1 else ''} behind the macro universe) — "
                                     f"later rows carry that value forward, so its latest reading may "
                                     f"be stale."),
                                )
        except Exception as _fe:                      # noqa: BLE001 - never break a run to report
            console.warning(f"Freshness check skipped: {type(_fe).__name__}: {_fe}")
    return _fresh, _notices

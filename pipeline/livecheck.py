"""
Tattva — the live record against the backtest's.

The call record (``data/priors/call_record.json``, written by
``studies/pooled_record.py``) says how often each asset class's calls came
right over the backtest, by side. The closing run keeps one Read per target per
session, as it was issued. This module grades those Reads exactly the way the
backtest graded its calls and asks one question per class and side: is the live
hit rate clearly BELOW what the backtest showed? That is the sign that
something the backtest relied on has stopped holding.

Graded the backtest's way, not the ledger table's way:

* only the closing run's Reads (``issued_by == "close"``): the app's Reads are
  timed by whoever opened the page;
* a CHEAP Read is a long call, a RICH Read a short one, a FAIR Read no call;
* the move is the log return over the record's horizon entered ``lag``
  sessions after the Read's session, on the target's own final prints, and
  never at a close the Read was issued after (:func:`entry_position`): a Read
  issued late is entered at the first close that followed it;
* calls on adjacent sessions share most of their window, so each target counts
  one independent observation per ``horizon`` calls, and a class's count is
  then divided by the record's ``breadth_discount`` (eight Nifty indices are
  not eight markets).

The test is one-sided against the backtest hit rate ``p``:
``z = (live - p) / sqrt(p (1 - p) / n_eff)``. A side is ``below`` at
``z <= -EVIDENCE_T`` (the one standard of evidence across the system), and
reported only once it has ``MIN_INDEPENDENT`` independent calls; until then it
is ``too few``. ``above`` is reported for symmetry and changes nothing.

That test watches for a break and has little power for years: with the
minimum ten independent calls and the halving, a side whose live hit rate is
20% against a backtest's 55% is still ``in line``. So it is
not what confirms a licence. :func:`confirmation` asks the live record for
evidence IN FAVOUR, in the backtest's own units: each call's move in excess of
holding its direction through the live window, over the target's move
standard deviation, pooled with the side's discount, and a t of at least
``CONFIRM_T``. The hit-rate test only warns; nothing else reads it.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from convergence.intelligence import EVIDENCE_T
from core.config import CATALOGUE_TARGETS, asset_class
from core.trust import load_record
from pipeline import ledger

#: Independent calls a class side needs before its live record is judged.
MIN_INDEPENDENT = 10

#: The live excess t a side's record needs to confirm its backtest. One
#: standard error in favour: the backtest has already cleared the family-wise
#: bar, so the live record is asked to agree, not to clear it again. The
#: backtests show no edge today; one just large enough to clear the bar would be
#: about 0.15 of a move's standard deviation per call on a class with 300
#: effective calls, and needs some 45 effective live calls to expect a live t
#: of 1: years of Reads.
CONFIRM_T = 1.0

#: UTC hour a session is taken to close when no exchange calendar says (the
#: currencies' Yahoo day): early, so a doubtful entry moves a session later.
_DEFAULT_CLOSE_HOUR = 21


def session_close(target: str, day) -> pd.Timestamp:
    """When ``target``'s session on ``day`` closes, in UTC."""
    from data.calendars import _CRYPTO, _get_calendar, resolve_exchange
    day = pd.Timestamp(day).normalize()
    mic = resolve_exchange(CATALOGUE_TARGETS.get(target))
    if mic == _CRYPTO:
        return day.tz_localize("UTC") + pd.Timedelta(days=1)
    cal = _get_calendar(mic)
    if cal is not None:
        try:
            if cal.is_session(day):
                return pd.Timestamp(cal.session_close(day)).tz_convert("UTC")
        except Exception:  # noqa: BLE001 - outside the calendar's range: the default below
            pass
    return day.tz_localize("UTC") + pd.Timedelta(hours=_DEFAULT_CLOSE_HOUR)


def entry_position(target: str, index: pd.DatetimeIndex, pos: int, lag: int, issued_at) -> int:
    """Where a Read of ``index[pos]`` is entered: ``lag`` sessions on, and never at a
    close at or before ``issued_at`` (a position not yet in ``index`` when none has closed since)."""
    entry = pos + lag
    if issued_at is None or pd.isna(issued_at):
        return entry
    when = pd.Timestamp(issued_at)
    when = when.tz_localize("UTC") if when.tzinfo is None else when.tz_convert("UTC")
    while entry < len(index) and session_close(target, index[entry]) <= when:
        entry += 1
    return entry

SIDES = {"bullish": "long", "bearish": "short"}


_CALL_COLUMNS = ["target", "class", "side", "date", "entry", "matured", "hit", "ex"]


def live_calls(kept: pd.DataFrame, prints: pd.DataFrame, horizon: int, lag: int,
               through=None) -> pd.DataFrame:
    """One row per matured closing call: target, class, side, date, entry, matured, hit, ex.

    ``ex`` is the call's move in excess of holding its direction through the
    live window (the mean move over every matured closing Read of the target,
    calls or not), over the standard deviation of the target's ``horizon``
    moves in its prints: the backtest's measure (``studies/pooled_record``).
    ``through`` keeps only what had matured by then, and the prints up to it,
    so the same calls give the same numbers at any later time.
    """
    if kept is None or kept.empty or prints is None or prints.empty:
        return pd.DataFrame(columns=_CALL_COLUMNS)
    # A target since removed from the catalogue is no longer graded in its old class.
    closes = kept[(kept.get("issued_by") == "close") & kept["target"].isin(CATALOGUE_TARGETS)]
    if through is not None:
        prints = prints[prints.index <= pd.Timestamp(through)]
    # A Read made on the session before's price says nothing of its own session.
    closes = closes[~ledger.on_carried_price(closes, prints)]
    rows = []
    for target, g in closes.groupby("target"):
        if target not in prints.columns:
            continue
        s = prints[target].dropna()
        s = s[s > 0]
        ix = s.index
        if len(s) <= horizon + 1:
            continue
        lp = np.log(s.to_numpy(dtype=float))
        sd = float(np.std(lp[horizon:] - lp[:-horizon], ddof=1))
        mine = []
        for _, r in g.iterrows():
            d = pd.Timestamp(r["date"]).normalize()
            pos = int(ix.searchsorted(d, side="right")) - 1
            if pos < 0 or ix[pos] != d:
                continue
            entry = entry_position(target, ix, pos, lag, r.get("issued_at"))
            if entry + horizon >= len(s):
                continue
            mine.append((r.get("direction"), d, entry, float(lp[entry + horizon] - lp[entry])))
        if not mine:
            continue
        mu = float(np.mean([m[3] for m in mine]))
        for direction, d, entry, fwd in mine:
            if direction not in SIDES:
                continue
            side = SIDES[direction]
            sign = 1.0 if side == "long" else -1.0
            rows.append({"target": target, "class": asset_class(target), "side": side, "date": d,
                         "entry": ix[entry], "matured": ix[entry + horizon],
                         "hit": (fwd > 0) if side == "long" else (fwd < 0),
                         "ex": sign * (fwd - mu) / sd if sd > 0 else float("nan")})
    return pd.DataFrame(rows, columns=_CALL_COLUMNS)


def _live_t(calls: pd.DataFrame, n_eff: float) -> float:
    """The mean live excess over its standard error, counting ``n_eff`` independent calls."""
    ex = pd.to_numeric(calls.get("ex", pd.Series(dtype=float)), errors="coerce").dropna().to_numpy()
    if len(ex) < 2 or n_eff <= 0:
        return float("nan")
    se = float(np.std(ex, ddof=1) / math.sqrt(max(n_eff, 1.0)))
    return float(np.mean(ex) / se) if se > 0 else float("nan")


def _judge(calls: pd.DataFrame, backtest: dict | None, horizon: int, discount: float) -> dict:
    # A side's own measured dependence (``discount`` in a 3.10.0 record) when it is larger.
    discount = max(discount, float((backtest or {}).get("discount") or 0.0))
    n = int(len(calls))
    per_target = calls.groupby("target").size() if n else pd.Series(dtype=int)
    n_ind = float(sum(c / horizon for c in per_target))
    n_eff = n_ind / discount
    p = (backtest or {}).get("hit")
    p = float(p) / 100.0 if p is not None and np.isfinite(p) else float("nan")
    live = float(calls["hit"].mean()) if n else float("nan")
    out = {"n_calls": n, "n_independent": n_ind, "n_effective": n_eff, "live_hit": live * 100.0,
           "backtest_hit": p * 100.0, "z": float("nan"), "status": "too few",
           "t_live": _live_t(calls, n_eff)}
    if not np.isfinite(p) or not 0.0 < p < 1.0:
        out["status"] = "no backtest"
        return out
    if n_ind < MIN_INDEPENDENT:
        return out
    z = (live - p) / math.sqrt(p * (1.0 - p) / n_eff)
    out["z"] = z
    out["status"] = "below" if z <= -EVIDENCE_T else ("above" if z >= EVIDENCE_T else "in line")
    return out


def live_vs_backtest(kept: pd.DataFrame | None, prints: pd.DataFrame | None,
                     record: dict | None = None) -> dict:
    """``{class: {"long": judgement, "short": judgement}}`` for every class in the record.

    A judgement holds ``n_calls``, ``n_effective``, ``live_hit`` and
    ``backtest_hit`` (percent), ``z`` and ``status`` (too few / in line / below /
    above / no backtest). ``record`` defaults to the shipped call record.
    """
    record = record if record is not None else load_record()
    if not record:
        return {}
    horizon = int(record.get("horizon") or 10)
    lag = int(record.get("lag") or 0)
    discount = float(record.get("breadth_discount") or 1.0)
    calls = live_calls(kept, prints, horizon, lag)
    out = {}
    for cls, rec in (record.get("classes") or {}).items():
        mine = calls[calls["class"] == cls]
        out[cls] = {side: _judge(mine[mine["side"] == side], (rec or {}).get(side), horizon, discount)
                    for side in ("long", "short")}
    return out


def below(result: dict) -> list[tuple[str, str, dict]]:
    """The (class, side, judgement) whose live record is clearly below the backtest."""
    return [(c, s, j) for c, sides in result.items() for s, j in sides.items() if j["status"] == "below"]


def summary(result: dict) -> str:
    """One line for the closing run's log."""
    if not result:
        return "no call record to compare with"
    parts = []
    for c, sides in result.items():
        for s, j in sides.items():
            if j["status"] in ("too few", "no backtest"):
                parts.append(f"{c} {s} {j['status']} ({j['n_calls']} calls)")
            else:
                parts.append(f"{c} {s} {j['status']} ({j['live_hit']:.0f}% live vs {j['backtest_hit']:.0f}%, "
                             f"z {j['z']:+.1f})")
    return "; ".join(parts)


CLASS_NAMES = {"commodity": "commodities", "fx": "currencies", "crypto": "crypto",
               "india_index": "Indian indices", "us_index": "US indices"}


def notice(result: dict, target: str | None = None) -> dict | None:
    """The notice the app shows when the live record of ``target``'s class (any class, without
    a target) is clearly below the backtest; None otherwise."""
    cls = asset_class(target) if target else None
    hits = [(c, s, j) for c, s, j in below(result) if cls is None or c == cls]
    if not hits:
        return None
    said = "; ".join(f"{CLASS_NAMES.get(c, c)} {s} calls {j['live_hit']:.0f}% right live against "
                     f"{j['backtest_hit']:.0f}% in the backtest ({j['n_calls']} calls, z {j['z']:+.1f})"
                     for c, s, j in hits)
    return {
        "kind": "warning", "title": "Live calls are falling short of the backtest",
        "body": (f"{said}. The gap is at least {EVIDENCE_T:g} standard errors, counting overlapping calls "
                 f"once per horizon. Something the backtest relied on may have stopped holding; nothing "
                 f"changes on its own, so read the class's calls with that in mind and look at the System "
                 f"page's live record."),
    }


#: Calendar days between a call's maturity and the Read that counts it: past
#: the revision window, so a replay of that Read counts the same calls.
SETTLED_DAYS = 10


def confirmation(cls: str, side: str, asof=None, kept=None, prints=None, record=None) -> dict | None:
    """The live judgement of one class and side, counting only calls that matured
    at least ``SETTLED_DAYS`` before ``asof`` (default: now). ``kept`` and ``prints``
    default to the data repository's closing Reads and panel; None without one."""
    if kept is None or prints is None:
        from data import store
        kept = store.archived("reads") if kept is None else kept
        prints = store.archived("panel") if prints is None else prints
        if kept is None or prints is None:
            return None
    record = record if record is not None else load_record()
    if not record or cls not in (record.get("classes") or {}):
        return None
    horizon, lag = int(record.get("horizon") or 10), int(record.get("lag") or 0)
    when = pd.Timestamp(asof).tz_localize(None).normalize() if asof is not None \
        else pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
    calls = live_calls(kept, prints, horizon, lag, through=when - pd.Timedelta(days=SETTLED_DAYS))
    if len(calls):
        calls = calls[(calls["class"] == cls) & (calls["side"] == side)]
    j = _judge(calls, record["classes"][cls].get(side), horizon, float(record.get("breadth_discount") or 1.0))
    t = j.get("t_live")
    confirms = (j["n_independent"] >= MIN_INDEPENDENT and j["status"] != "below"
                and t is not None and np.isfinite(t) and t >= CONFIRM_T)
    return dict(j, needed=MIN_INDEPENDENT, needed_t=CONFIRM_T, confirms=bool(confirms))

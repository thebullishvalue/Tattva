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
  sessions after the Read's session, on the target's own final prints;
* calls on adjacent sessions share most of their window, so each target counts
  one independent observation per ``horizon`` calls, and a class's count is
  then divided by the record's ``breadth_discount`` (eight Nifty indices are
  not eight markets).

The test is one-sided against the backtest hit rate ``p``:
``z = (live - p) / sqrt(p (1 - p) / n_eff)``. A side is ``below`` at
``z <= -EVIDENCE_T`` (the one standard of evidence across the system), and
reported only once it has ``MIN_INDEPENDENT`` independent calls; until then it
is ``too few``. ``above`` is reported for symmetry and changes nothing.

It changes nothing either way: no engine reads this. It only says when the live
record has fallen clearly short of the backtest, so a person can look.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from convergence.intelligence import EVIDENCE_T
from core.config import asset_class
from core.trust import load_record

#: Independent calls a class side needs before its live record is judged.
MIN_INDEPENDENT = 10

SIDES = {"bullish": "long", "bearish": "short"}


def live_calls(kept: pd.DataFrame, prints: pd.DataFrame, horizon: int, lag: int) -> pd.DataFrame:
    """One row per matured closing call: target, class, side, date, hit."""
    rows = []
    if kept is None or kept.empty or prints is None or prints.empty:
        return pd.DataFrame(columns=["target", "class", "side", "date", "matured", "hit"])
    closes = kept[(kept.get("issued_by") == "close") & kept["direction"].isin(list(SIDES))]
    for target, g in closes.groupby("target"):
        if target not in prints.columns:
            continue
        s = prints[target].dropna()
        ix = s.index
        for _, r in g.iterrows():
            d = pd.Timestamp(r["date"]).normalize()
            pos = int(ix.searchsorted(d, side="right")) - 1
            if pos < 0 or ix[pos] != d or pos + lag + horizon >= len(s):
                continue
            fwd = math.log(float(s.iloc[pos + lag + horizon]) / float(s.iloc[pos + lag]))
            side = SIDES[r["direction"]]
            rows.append({"target": target, "class": asset_class(target), "side": side, "date": d,
                         "matured": ix[pos + lag + horizon],
                         "hit": (fwd > 0) if side == "long" else (fwd < 0)})
    return pd.DataFrame(rows, columns=["target", "class", "side", "date", "matured", "hit"])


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
    out = {"n_calls": n, "n_effective": n_eff, "live_hit": live * 100.0, "backtest_hit": p * 100.0,
           "z": float("nan"), "status": "too few"}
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
    calls = live_calls(kept, prints, horizon, lag)
    when = pd.Timestamp(asof).tz_localize(None).normalize() if asof is not None \
        else pd.Timestamp.now().normalize()
    calls = calls[(calls["class"] == cls) & (calls["side"] == side)
                  & (pd.to_datetime(calls["matured"]) <= when - pd.Timedelta(days=SETTLED_DAYS))]
    j = _judge(calls, record["classes"][cls].get(side), horizon, float(record.get("breadth_discount") or 1.0))
    return dict(j, needed=MIN_INDEPENDENT)

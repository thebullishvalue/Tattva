"""
Tattva — the call's standing record, by asset class.

``data/priors/call_record.json`` is written by ``studies/pooled_record.py``:
every catalogue target's call graded as issued, pooled within its asset class.
The verdict reads it to decide whether a claim may be called a BUY or a SELL.
One target's own history is a few hundred independent calls at most, which
cannot tell an edge from noise; a class pools several thousand.
"""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

from core.config import asset_class
from core.logger_config import console

RECORD_PATH = Path(__file__).resolve().parent.parent / "data" / "priors" / "call_record.json"

#: A side of a class clears the backtest when its record is at least this many
#: standard errors above zero AND its hit rate beats the majority-direction
#: base on the same sessions.
#:
#: Ten sides are tested at once (five classes × long / short), and only a
#: positive excess licenses, so the bar is one-sided and family-wise: the
#: chance that ANY side clears on noise alone should be about 5%, which is a
#: one-sided 0.5% per side, z ≈ 2.58. At t ≥ 2 that chance was about 21% on
#: every regeneration of the record (audit, December 2026); at t ≥ 1 it was 82%.
LICENCE_T = 2.6

#: The record states two t's for each side: ``t`` (one independent claim per
#: horizon per target, halved for the targets of a class moving together) and
#: ``t_dates`` (that dependence measured: each date's claims averaged into one
#: number). On the Indian indices and crypto the halving understated the
#: dependence by up to 1.4× in t for a rule that claims the same way across the
#: class (purpose audit, December 2026). The gate reads the smaller of the two;
#: a record without ``t_dates`` (written before 3.10.0) clears nothing.
#
#: A side that clears is licensed only when ``pipeline.livecheck.confirmation``
#: says ``confirms``: enough independent closing calls, a live excess t of at
#: least ``livecheck.CONFIRM_T`` in the backtest's units, and not below the
#: backtest's hit rate. "Not below" alone confirmed almost anything: at the
#: minimum count a 20% live hit rate against a 55% backtest is "in line"
#: (full audit, December 2026).

@lru_cache(maxsize=4)
def _load(path: str) -> dict:
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError) as e:
        console.event("source", "failed", "backtest record", why=type(e).__name__, instead="no reading is backed by it")
        return {}


def load_record(path: Path | str | None = None) -> dict:
    """The committed record, or ``{}`` when it is missing or unreadable."""
    return _load(str(path or RECORD_PATH))


def class_record(target: str, record: dict | None = None) -> dict | None:
    """The pooled record of ``target``'s asset class, or None."""
    rec = load_record() if record is None else record
    cls = asset_class(target)
    out = (rec.get("classes") or {}).get(cls) if cls else None
    return dict(out, asset_class=cls) if out else None


def _num(d: dict | None, key: str) -> float | None:
    try:
        v = float((d or {}).get(key))
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def licence_t(side_record: dict | None) -> float | None:
    """The t the gate reads: the smaller of the pooled and the date-clustered t."""
    t, td = _num(side_record, "t"), _num(side_record, "t_dates")
    return None if t is None or td is None else min(t, td)


def clears(side_record: dict | None) -> bool:
    """Does this side's backtest clear the bar? (Not yet a licence: see :func:`licence`.)"""
    t, hit, base = licence_t(side_record), _num(side_record, "hit"), _num(side_record, "base")
    return t is not None and hit is not None and base is not None and t >= LICENCE_T and hit > base


def licence(side_record: dict | None, live: dict | None = None) -> str:
    """``"licensed"``, ``"pending"`` or ``"no"``.

    The backtest proposes and the live record confirms. A side whose backtest
    clears is a licence only once its live record — the closing run's own
    Reads of that class and side, graded the backtest's way
    (``pipeline.livecheck.confirmation``) — has enough independent calls and
    shows the edge itself (``confirms``). Until then it is ``"pending"``: the
    Read says the backtest clears and no BUY or SELL is printed.
    """
    if not clears(side_record):
        return "no"
    return "licensed" if (live or {}).get("confirms") is True else "pending"


def is_licensed(side_record: dict | None, live: dict | None = None) -> bool:
    """Does this side support issuing the call? (:func:`licence` is ``"licensed"``.)"""
    return licence(side_record, live) == "licensed"


def live_confirmation(target: str, side: str, asof=None) -> dict | None:
    """The live record's judgement of ``target``'s class and ``side`` as of ``asof``;
    None when no data repository is configured. Read only for a side that clears."""
    try:
        from pipeline.livecheck import confirmation
        return confirmation(asset_class(target), side, asof)
    except Exception as e:  # noqa: BLE001 - no live record means no confirmation, never a licence
        console.event("source", "failed", "live record", once="live-record", why=f"{type(e).__name__}: {e}",
                      instead="no confirmation given")
        return None

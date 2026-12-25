"""
Tattva — the Read, assembled from a run: one function for the app and the closing run.
तत्त्व (Tattva) — "Principle / Essence"

The Overview's verdict and the ledger's row are built here from a run's
products, so the Read the closing run keeps (``pipeline/closing.py``) is the
Read the Overview would have shown for the same panel, by construction rather
than by a second copy of the assembly. All interpretation stays in
``ui.components.build_hero_verdict``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from core.semantics import claim_direction
from core.trust import class_record, clears, live_confirmation


def swayam_asof(sw: pd.DataFrame | None, asof) -> pd.Series | None:
    """Swayam's row for the valuation's session — never a later or positional one.

    The verdict reads both engines on ONE session: Mūla's published row. When
    Mūla withholds the newest session, Swayam's newest row would otherwise be a
    different day from the valuation it is set beside.
    """
    if sw is None or sw.empty:
        return None
    if asof is None or pd.isna(asof):
        return sw.iloc[-1]
    ix = pd.DatetimeIndex(pd.to_datetime(sw.index, errors="coerce")).normalize()
    hit = np.flatnonzero(ix <= pd.Timestamp(asof).normalize())
    return sw.iloc[hit[-1]] if len(hit) else None


def mula_asof(signal: dict, prep) -> pd.Timestamp | None:
    """The session of Mūla's published row."""
    r = (signal or {}).get("published_row")
    try:
        return pd.Timestamp(prep.calendar[int(r)]) if r is not None else None
    except (IndexError, TypeError, ValueError):
        return None


def breadth_at(swayam_daily: pd.DataFrame | None, asof, native_last=None) -> dict | None:
    """Swayam's oversold / overbought shares on the valuation's session.

    ``asof`` in the result is the session the breadth was READ on. Where the
    target's own bars end before the valuation's session (``native_last``), the
    row is that reading carried forward and keeps the earlier date.
    """
    last = swayam_asof(swayam_daily, asof)
    if last is None:
        return None
    return {"oversold_pct": float(last.get("Oversold_Pct", 0.0)),
            "overbought_pct": float(last.get("Overbought_Pct", 0.0)),
            "asof": (min(pd.Timestamp(last.name), pd.Timestamp(native_last))
                     if native_last is not None and pd.notna(native_last) else last.name)}


def compute_verdict(*, signal: dict, target: str, horizon: int, prep=None,
                    swayam_daily: pd.DataFrame | None = None, swayam_native_last=None, edges: dict | None = None,
                    precedent_summary: dict | None = None,
                    precedent_skill: dict | None = None) -> dict:
    """The verdict for a run. Pure assembly; see ``ui.components.build_hero_verdict``."""
    from analytics.analogs import MIN_EFFECTIVE_N
    from ui.components import build_hero_verdict
    asof = mula_asof(signal, prep) if prep is not None else None
    cls_rec = class_record(target)
    live = None
    try:
        d = claim_direction(float((signal or {}).get("fvo")))
    except (TypeError, ValueError):
        d = 0
    if d:
        side = "long" if d > 0 else "short"
        if clears((cls_rec or {}).get(side)):     # read the live record only for a side that clears
            live = live_confirmation(target, side, asof)
    return build_hero_verdict(
        mula=signal,
        swayam_breadth=breadth_at(swayam_daily, asof, swayam_native_last),
        call=(edges or {}).get("call"),
        class_record=cls_rec,
        precedent=precedent_summary,
        precedent_skill=precedent_skill,
        horizon_days=int(horizon),
        min_precedent_n=MIN_EFFECTIVE_N,
        read=(edges or {}).get("read"),
        mask_inferred=bool(prep is not None and prep.report.get("print_mask") == "inferred"),
        live=live,
    )

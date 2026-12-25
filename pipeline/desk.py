"""
Tattva — the desk: every target's Read at the last close, from the ledger.

The closing run writes a Read of all catalogue targets each night. This turns
the newest of them, and the one before, into one board: where each target
stands, and what changed. Nothing is computed from prices here and nothing is
issued: a board only repeats what the ledger kept.

A change is shown only between two Reads made by the same valuation
(``core.config.VALUATION_SINCE``). When our own code moved the word, the board
says the engine was updated instead of presenting it as news from the market.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from core.config import CATALOGUE_TARGETS, VALUATION_SINCE, asset_class

COLUMNS = ("target", "class", "date", "state", "fvo", "pct", "price", "licensed", "signal",
           "version", "prev_date", "prev_state", "d_fvo", "price_chg", "comparable", "changed", "no_price")


def _ver(v) -> tuple[int, ...]:
    try:
        return tuple(int(x) for x in str(v).split("."))
    except ValueError:
        return (0,)


def comparable(a, b) -> bool:
    """Whether two Reads' versions value a target the same way."""
    if _ver(a) == _ver(b):
        return _ver(a) != (0,)
    return min(_ver(a), _ver(b)) >= _ver(VALUATION_SINCE)


def board(reads: pd.DataFrame | None, targets=None) -> pd.DataFrame:
    """One row per target with a closing Read, cheapest first. Empty when none is kept."""
    if reads is None or reads.empty or "issued_by" not in reads:
        return pd.DataFrame(columns=list(COLUMNS))
    closes = reads[reads["issued_by"] == "close"].sort_values("date")
    rows = []
    for t in (targets if targets is not None else CATALOGUE_TARGETS):
        own = closes[closes["target"] == t]
        if own.empty:
            continue
        r = own.iloc[-1]
        p = own.iloc[-2] if len(own) > 1 else None
        row = dict.fromkeys(COLUMNS)
        row.update(target=t, **{"class": asset_class(t)}, date=pd.Timestamp(r["date"]),
                   state=r["state"], fvo=float(r["fvo"]), pct=float(r["pct"]), price=float(r["price"]),
                   licensed=bool(r["licensed"]), signal=r["signal"], version=r["version"],
                   d_fvo=np.nan, price_chg=np.nan, comparable=False, changed=False, no_price=False)
        if p is not None:
            same = comparable(r["version"], p["version"])
            row.update(prev_date=pd.Timestamp(p["date"]), prev_state=p["state"], comparable=same,
                       changed=bool(same and r["state"] != p["state"]))
            if same:
                row["d_fvo"] = float(r["fvo"]) - float(p["fvo"])
            # The very same price as the Read before: its source had posted nothing new.
            row["no_price"] = bool(r["price"] == p["price"])
            if row["no_price"]:
                row.update(changed=False)
            elif p["price"] and np.isfinite(p["price"]) and np.isfinite(r["price"]):
                row["price_chg"] = (float(r["price"]) / float(p["price"]) - 1.0) * 100.0
        rows.append(row)
    out = pd.DataFrame(rows, columns=list(COLUMNS))
    return out.sort_values("fvo", na_position="last", kind="stable").reset_index(drop=True)


def summary(b: pd.DataFrame) -> dict:
    """The board's headline facts."""
    if b.empty:
        return {}
    newest = b["date"].mode().max()          # most targets' session: crypto trades on when they rest
    prev = b["prev_date"].dropna()
    # A Read made on an unmoved price says nothing about this close: not counted.
    priced = b[~b["no_price"].astype(bool)]
    return {"date": newest, "prev_date": prev.mode().max() if len(prev) else None, "n": len(b),
            "priced": len(priced),
            "cheap": int((priced["fvo"] <= -0.5).sum()), "rich": int((priced["fvo"] >= 0.5).sum()),
            "changed": int(b["changed"].sum()), "compared": int(b["comparable"].sum()),
            "calls": int(b["licensed"].sum()),
            "versions": sorted({str(v) for v in b["version"]}, key=_ver),
            "outdated": any(_ver(v) < _ver(VALUATION_SINCE) for v in b["version"])}

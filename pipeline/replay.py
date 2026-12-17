"""
Tattva — replaying a kept Read on exactly what it read.
तत्त्व (Tattva) — "Principle / Essence"

The source revises its prints (Yahoo rewrites a futures session's bar for a
day or more after the close), and the store keeps every version of every print
with the time it was first seen (``data/store.py``). The closing run computes
its Reads from the store's view at that moment (``pipeline.closing``), so a
kept closing Read can be rebuilt at any later time from the values seen by its
``issued_at``: the same panel, the same bars, the same code.

``nightly_check`` does that once a night, for one Read kept by an earlier run
with this version of the code (rotating through the targets), and the closing
run fails the workflow when the Read does not come back identical. A mismatch
means the stored record and the Read disagree, or an engine is not
deterministic; either is worth knowing the next morning, not a year later.

    python -m pipeline.replay Gold 2026-12-16     # needs TATTVA_STORE_REPO and _TOKEN
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from core.config import CATALOGUE_TARGETS, VERSION
from data import store

#: The fields a replay must reproduce: everything the Read said, and the panel it read.
FIELDS = ("date", "panel", "price", "fvo", "pct", "state", "direction", "signal", "licensed",
          "action", "horizon", "oversold_pct", "overbought_pct", "precedent_pos",
          "precedent_base", "note")


def replay(row) -> dict:
    """The closing Read of ``row``'s target, rebuilt from the values seen by its ``issued_at``."""
    from pipeline.closing import closed_through, closing_row, ohlcv_of, record_bars, record_panel
    asof = pd.Timestamp(row["issued_at"])
    asof = asof.tz_localize("UTC") if asof.tzinfo is None else asof
    through = closed_through(asof)
    rec = record_panel(asof, through)
    if rec is None:
        raise RuntimeError("the store holds no panel seen by then")
    bars = ohlcv_of(record_bars(asof, through), CATALOGUE_TARGETS.get(row["target"]))
    return closing_row(rec, row["target"], issued_at=asof, through=through, ohlcv=bars)


def _equal(a, b) -> bool:
    if a is None or b is None or (isinstance(a, float) and np.isnan(a)) or (isinstance(b, float) and np.isnan(b)):
        na = a is None or (isinstance(a, float) and np.isnan(a))
        nb = b is None or (isinstance(b, float) and np.isnan(b))
        return na and nb
    if isinstance(a, (pd.Timestamp, np.datetime64)) or isinstance(b, (pd.Timestamp, np.datetime64)):
        return pd.Timestamp(a).normalize() == pd.Timestamp(b).normalize()
    if isinstance(a, (int, float, np.number)) and isinstance(b, (int, float, np.number)) \
            and not isinstance(a, bool) and not isinstance(b, bool):
        return abs(float(a) - float(b)) <= 1e-9 * max(abs(float(b)), 1e-12)
    return bool(a == b)


def differences(kept, again: dict) -> dict:
    """``{field: (kept, replayed)}`` for every field that did not come back the same."""
    kept = dict(kept)
    return {f: (kept.get(f), again.get(f)) for f in FIELDS if not _equal(kept.get(f), again.get(f))}


def pick(held: pd.DataFrame | None, before: pd.Timestamp, on=None) -> pd.Series | None:
    """One closing Read to replay: kept by an earlier run of this version, a target a night."""
    if held is None or held.empty:
        return None
    ok = held[(held["issued_by"] == "close") & (held["version"] == VERSION)
              & (pd.to_datetime(held["issued_at"], utc=True) < before)]
    if ok.empty:
        ok = held[(held["issued_by"] == "close") & (held["version"] == VERSION)]
        if ok.empty:
            return None
    last = ok[ok["issued_at"] == ok["issued_at"].max()].sort_values("target").reset_index(drop=True)
    day = pd.Timestamp(on if on is not None else before)
    return last.iloc[int(day.toordinal()) % len(last)]


def nightly_check(now: pd.Timestamp) -> dict:
    """Replay one kept closing Read: ``{"mismatch": bool, "message": str}``."""
    row = pick(store.archived("reads"), now)
    if row is None:
        return {"mismatch": False, "message": f"skipped: no closing Read of {VERSION} kept yet"}
    label = (f"{row['target']} {pd.Timestamp(row['date']):%Y-%m-%d} "
             f"(issued {pd.Timestamp(row['issued_at']):%Y-%m-%d %H:%M} UTC)")
    try:
        again = replay(row)
    except Exception as e:  # noqa: BLE001 - a replay that cannot run is a mismatch
        return {"mismatch": True, "message": f"{label}: could not replay ({type(e).__name__}: {e})"}
    diff = differences(row, again)
    if not diff:
        return {"mismatch": False, "message": f"{label}: identical"}
    shown = "; ".join(f"{k} kept {a!r}, replayed {b!r}" for k, (a, b) in list(diff.items())[:6])
    return {"mismatch": True, "message": f"{label}: MISMATCH {shown}"}


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) != 2:
        print("usage: python -m pipeline.replay TARGET YYYY-MM-DD", file=sys.stderr)
        return 2
    store.configure()
    held = store.archived("reads")
    if held is None:
        print("replay: no data repository", file=sys.stderr)
        return 2
    target, date = argv[0], pd.Timestamp(argv[1]).normalize()
    rows = held[(held["target"] == target) & (held["date"] == date)]
    if rows.empty:
        print(f"replay: no Read kept for {target} on {date:%Y-%m-%d}", file=sys.stderr)
        return 2
    row = rows.iloc[-1]
    if row["version"] != VERSION:
        print(f"replay: kept by {row['version']}, replayed with {VERSION}: differences may be the code's")
    diff = differences(row, replay(row))
    for k, (a, b) in diff.items():
        print(f"replay: {k}: kept {a!r}, replayed {b!r}")
    print("replay: identical" if not diff else f"replay: {len(diff)} field(s) differ")
    return 0 if not diff else 1


if __name__ == "__main__":
    sys.exit(main())

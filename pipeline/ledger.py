"""
Tattva — the ledger: what the Read said, session by session, kept.
तत्त्व (Tattva) — "Principle / Essence"

The record "as issued" that grades the call is rebuilt each run by replaying
the current code over history. That is the right measure of the current code,
and the wrong record of the app: after any change to an engine it shows what
the new code would have said. The ledger is the other record — the Read the
Overview showed for a session, written when it was shown and never rebuilt.

One row per (session, catalogue target), written by one of two issuers:

  * ``close`` — the scheduled closing run (``pipeline/closing.py``), every
    catalogue target after every market has closed. This is the record: one
    comparable Read per target per session, taken at the same moment, whether
    or not anyone opened the app. It outranks any Read the app showed for the
    same session.
  * ``app`` — a Read the Overview showed, kept until the closing run writes
    that session: the latest one shown while the session was the newest the
    app had, and nothing once a newer session exists (the app only ever issues
    a Read for its newest session).

A Read is written only from a live or cached pull, never from a stale snapshot
or the archive alone, and a Read that would write the same row again writes
nothing.

It lives in the data repository beside the panel (``data/store.py``, kind
``reads``). Without a repository, nothing is kept.
"""

from __future__ import annotations

import math
import threading
import time

import numpy as np
import pandas as pd

from core.config import CATALOGUE_TARGETS, VERSION
from data import store

#: Fields compared to decide whether a Read is new (``issued_at`` excluded).
_CONTENT = tuple(c for c in store.READ_COLUMNS if c != "issued_at")

#: Seconds between attempts to save the same Read after a failed save.
RETRY_SECONDS = 300

_seen: dict = {}
_seen_lock = threading.Lock()


def _num(v) -> float:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return float("nan")
    return x if math.isfinite(x) else float("nan")


def read_row(*, verdict: dict, target: str, ticker: str | None, asof, price,
             panel: str | None, swayam_breadth: dict | None = None,
             precedent: dict | None = None, issued_at: pd.Timestamp | None = None,
             issued_by: str = "app", note: str | None = None) -> dict:
    """One ledger row from the verdict the Overview rendered (or would have). Pure."""
    v = verdict or {}
    val = v.get("valuation") or {}
    sw = swayam_breadth or {}
    pr = precedent or {}
    usable = bool(pr.get("usable", False))
    return {
        "date": pd.Timestamp(asof).normalize(),
        "target": str(target),
        "ticker": ticker,
        "issued_at": issued_at if issued_at is not None else pd.Timestamp.now(tz="UTC"),
        "version": VERSION,
        "panel": panel,
        "price": _num(price),
        "fvo": _num(val.get("fvo")),
        "pct": _num(val.get("pct")),
        "state": val.get("state"),
        "direction": v.get("direction"),
        "signal": v.get("signal"),
        "licensed": bool(v.get("licensed", False)),
        "action": (v.get("action") or {}).get("label"),
        "horizon": _num(v.get("horizon_days")),
        "oversold_pct": _num(sw.get("oversold_pct")),
        "overbought_pct": _num(sw.get("overbought_pct")),
        "precedent_pos": _num(pr.get("positive_pct")) if usable else float("nan"),
        "precedent_base": _num(pr.get("base_positive_pct")) if usable else float("nan"),
        "issued_by": issued_by,
        "note": note,
    }


def _same(a: dict, b: dict) -> bool:
    for c in _CONTENT:
        x, y = a.get(c), b.get(c)
        if isinstance(x, float) and isinstance(y, float) and math.isnan(x) and math.isnan(y):
            continue
        if isinstance(x, pd.Timestamp) or isinstance(y, pd.Timestamp):
            if pd.Timestamp(x) != pd.Timestamp(y):
                return False
            continue
        if x != y and not (x is None and y is None):
            return False
    return True


def should_record(row: dict, source: str | None) -> bool:
    """A catalogue target, a real session, and a pull that was live or cached."""
    return (row.get("target") in CATALOGUE_TARGETS
            and pd.notna(row.get("date"))
            and str(source or "live") in ("live", "cache"))


def record(row: dict, source: str | None) -> bool:
    """Keep this Read if it is new. True when a save was started."""
    if store.store() is None or not should_record(row, source):
        return False
    key = tuple(str(row.get(c)) for c in _CONTENT)
    now = time.monotonic()
    with _seen_lock:
        # A Read already handed to a save is not handed again on every rerun.
        # If that save failed it is tried again, at most once every
        # RETRY_SECONDS, so a refused token does not cost an upload per click.
        if key in _seen and (not store.status().get("error") or now - _seen[key] < RETRY_SECONDS):
            return False
        _seen[key] = now
    held = store.archived("reads")
    if held is None:
        with _seen_lock:
            _seen.pop(key, None)        # unreachable: try again on a later rerun
        return False
    closing = row.get("issued_by") == "close"
    if len(held):
        newer = held[(held["target"] == row["target"]) & (held["date"] > row["date"])]
        if len(newer) and not closing:
            return False                # a newer session's Read is kept: this one is no longer the newest
        prior = held[(held["target"] == row["target"]) & (held["date"] == row["date"])]
        if len(prior) and not closing and prior.iloc[-1].get("issued_by") == "close":
            return False                # the closing Read of this session is the record
        if len(prior) and _same(store._tidy_reads(pd.DataFrame([row])).iloc[0].to_dict(),
                                prior.iloc[-1].to_dict()):
            return False
    return bool(store.save("reads", pd.DataFrame([row])))


def record_closing(rows: list[dict], source: str | None) -> list[str]:
    """Keep the closing run's Reads in one save. Returns the months uploaded.

    A closing Read replaces the app's Read of the same session. The FIRST
    closing Read of a session stands: a later run (the backup run, a re-run, a
    manual run) only fills the targets and sessions no closing run has written.
    A Read is the record of what was issued when it was issued; re-issuing it
    hours later, from prints the source has since revised, would rewrite the
    live record with hindsight and move its timing past the close it is graded
    from (``pipeline.livecheck``).
    """
    if store.store() is None:
        return []
    rows = [r for r in rows if r.get("issued_by") == "close" and should_record(r, source)]
    held = store.archived("reads")
    if held is None or not rows:
        return []
    new = []
    for r in rows:
        prior = held[(held["target"] == r["target"]) & (held["date"] == pd.Timestamp(r["date"]))]
        if len(prior) and (prior["issued_by"] == "close").any():
            continue                    # the session's closing Read is already kept: it stands
        new.append(r)
    return store.save("reads", pd.DataFrame(new), background=False) if new else []


#: Business days without a closing Read before the app says the run has stopped.
#: One missed night (a GitHub delay, a holiday) is not news; two in a row are.
CLOSING_LAG_WARN = 3


def closing_lag(held: pd.DataFrame | None = None, today=None) -> dict | None:
    """``{"last": session of the newest closing Read, "behind": business days since}``.

    None when nothing is kept, or no closing Read exists yet (the run has not
    started, so there is nothing to have stopped). Pure when ``held`` is given.
    """
    if held is None:
        held = store.archived("reads") if store.store() is not None else None
    if held is None or held.empty or "issued_by" not in held:
        return None
    closes = held.loc[held["issued_by"] == "close", "date"]
    if closes.empty:
        return None
    last = pd.Timestamp(closes.max()).normalize()
    today = pd.Timestamp(today if today is not None else pd.Timestamp.now(tz="UTC").date()).normalize()
    behind = int(np.busday_count(last.date(), today.date())) if today > last else 0
    return {"last": last, "behind": behind}


def closing_notice(lag: dict | None) -> dict | None:
    """The notice the app shows when the closing run has stopped writing; None while it runs."""
    if not lag or lag["behind"] < CLOSING_LAG_WARN:
        return None
    return {
        "kind": "warning", "title": "The closing run has stopped",
        "body": (f"The newest closing Read is for {lag['last']:%d %b %Y}, {lag['behind']} business days ago, "
                 f"so the ledger is not getting its nightly Read of every target. In the Tattva repository's "
                 f"Actions tab, open Closing run: if it shows as disabled (GitHub pauses a public repository's "
                 f"schedules after 60 days without activity), enable it; if its runs fail with \"cannot be "
                 f"read\", the token has expired or lost access, so make a new one and update both the "
                 f"TATTVA_STORE_TOKEN secret and the app's [storage] github_token. Run workflow catches up "
                 f"tonight's Read; missed sessions are not back-filled."),
    }


def on_carried_price(kept: pd.DataFrame, prints: pd.DataFrame) -> pd.Series:
    """Reads made on the session before's price, because the source had not posted their own.

    Such a Read repeats the previous session's final price to the last digit
    while its own session's final price is another number. It is kept as issued,
    and graded nowhere: it says nothing about the session it is dated.
    """
    out = pd.Series(False, index=kept.index)
    if prints is None or "price" not in kept:
        return out
    for i, r in kept.iterrows():
        if r["target"] not in prints.columns:
            continue
        s = prints[r["target"]].dropna()
        pos = int(s.index.searchsorted(pd.Timestamp(r["date"]).normalize()))
        if 0 < pos < len(s) and s.index[pos] == pd.Timestamp(r["date"]).normalize():
            out.at[i] = bool(r["price"] == s.iloc[pos - 1] and r["price"] != s.iloc[pos])
    return out


def graded(kept: pd.DataFrame, prints: pd.DataFrame | None = None) -> pd.DataFrame:
    """``kept`` with each Read's outcome, measured on the source's FINAL values.

    A Read is judged on what was known when it was issued (it is kept as
    shown) and on what then happened, by the newest values the store holds:
    ``final`` is the target's final print for the Read's session (the Read's
    ``price`` may be a first draft the source later revised), ``after_pct``
    the move from there over the Read's horizon in the target's own sessions
    (NaN while that many have not passed), and ``hit`` whether a bullish or
    bearish Read pointed the right way (None for a neutral one or a pending one).
    """
    out = kept.copy()
    out["final"], out["after_pct"], out["hit"] = np.nan, np.nan, None
    if prints is None:
        prints = store.archived("panel") if store.store() is not None else None
    if prints is None or prints.empty or out.empty:
        return out
    carried = on_carried_price(out, prints)
    for i, r in out.iterrows():
        if r["target"] not in prints.columns or carried.at[i]:
            continue
        s = prints[r["target"]].dropna()
        d = pd.Timestamp(r["date"]).normalize()
        pos = int(s.index.searchsorted(d, side="right")) - 1
        if pos < 0 or s.index[pos] != d:
            continue
        out.at[i, "final"] = float(s.iloc[pos])
        h = r.get("horizon")
        if h is None or not np.isfinite(h) or pos + int(h) >= len(s):
            continue
        move = float(s.iloc[pos + int(h)]) / float(s.iloc[pos]) - 1.0
        out.at[i, "after_pct"] = move * 100.0
        if r.get("direction") == "bullish":
            out.at[i, "hit"] = move > 0
        elif r.get("direction") == "bearish":
            out.at[i, "hit"] = move < 0
    return out


def history(target: str) -> pd.DataFrame:
    """The Reads kept for ``target``, oldest first; empty without a repository."""
    held = store.archived("reads") if store.store() is not None else None
    if held is None or held.empty:
        return pd.DataFrame(columns=list(store.READ_COLUMNS))
    return held[held["target"] == target].sort_values("date").reset_index(drop=True)

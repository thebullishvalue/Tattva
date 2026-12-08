"""
Tattva — grading: the lean every engine publishes, and the call as it is issued.

:func:`series_edge` is the rank IC of a bullish-positive lean against the
h-session forward return, on non-overlapping windows — one measurement, used
for every engine's lean alike. Nothing is fitted here, so every number is
out-of-sample with respect to everything after the date it was published.

:func:`call_record` grades the CALL: claim sessions only, entered at the next
close, in excess of always holding the claimed direction. That is what the
verdict is licensed by (``core.trust``). The two answer different questions —
a lean can rank well while its thresholded call loses to the drift.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from core.config import EXECUTION_LAG
from core.semantics import claim_direction

log = logging.getLogger(__name__)

__all__ = ["series_edge", "claim_outcomes", "call_outcomes", "call_record", "summarise_outcomes",
           "conditional_record", "gap_closure", "state_history", "read_record"]


def _forward_log_return(price: pd.Series, horizon: int, lag: int = EXECUTION_LAG) -> pd.Series:
    """Log return over h sessions entered ``lag`` sessions after the row's date.

    ``log P(t+lag+h) − log P(t+lag)``, on the price series' own calendar and
    before any alignment, so ``h`` always means h sessions of the target.
    """
    p = pd.to_numeric(price, errors="coerce").astype(float)
    p = p[~p.index.duplicated(keep="last")].sort_index()
    lp = np.log(p.where(p > 0))
    return lp.shift(-(int(lag) + int(horizon))) - lp.shift(-int(lag))


def _datetime_index(obj: pd.Series | pd.DataFrame) -> pd.Series | pd.DataFrame:
    out = obj.copy()
    out.index = pd.to_datetime(out.index, errors="coerce")
    out = out[~out.index.isna()]
    out.index = out.index.normalize()
    return out[~out.index.duplicated(keep="last")].sort_index()


def _spearman_ic(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman rank correlation. Returns NaN on degenerate input."""
    if len(x) < 5 or len(x) != len(y):
        return float("nan")
    rx = rankdata(x).astype(np.float64)
    ry = rankdata(y).astype(np.float64)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = np.sqrt((rx * rx).sum() * (ry * ry).sum())
    if denom < 1e-12:
        return float("nan")
    return float((rx * ry).sum() / denom)


# ════════════════════════════════════════════════════════════════════════
# The edge — one measurement of directional skill, for every engine
# ════════════════════════════════════════════════════════════════════════


#: Fewer non-overlapping observations than this in a block and its IC is
#: reported as missing rather than as a number: eight points is already an IC
#: standard error of ~0.4.
MIN_BLOCK_OBS = 8


def _offset_averaged_ic(lean: np.ndarray, fwd: np.ndarray, h: int) -> float:
    """Mean of the h non-overlapping ICs, one per phase offset.

    Sampling every h-th row makes consecutive forward windows disjoint, which
    is what makes the observations independent and the IC's precision honest
    (a daily-sampled IC on overlapping h-day returns overstates it by ~√h).
    Any single offset throws away (h−1)/h of the data and depends on which
    day the sample happens to start; averaging the h offsets uses all of it
    and removes that arbitrariness without re-introducing the overlap inside
    any one of them.
    """
    ics = []
    for o in range(h):
        x, y = lean[o::h], fwd[o::h]
        if len(x) >= 5 and np.nanstd(x) > 0:
            ic = _spearman_ic(x, y)
            if np.isfinite(ic):
                ics.append(ic)
    return float(np.mean(ics)) if ics else float("nan")


def series_edge(
    lean: pd.Series,
    price: pd.Series,
    horizon: int,
    n_blocks: int = 6,
    lag: int = EXECUTION_LAG,
) -> dict:
    """Out-of-sample directional skill of a bullish-positive lean.

    ``lean`` is dated *t* and uses only data available at *t* (every lean the
    system publishes is causal); it is scored against the h-session return
    entered ``lag`` sessions later, ``log P(t+lag+h) − log P(t+lag)``, computed
    on ``price``'s own session calendar. Rows where either is missing
    are dropped. Nothing is fitted here, so every number is out-of-sample with
    respect to everything after the date it was published.

    Returns::

        {"ic", "se", "t", "n", "n_obs", "horizon",
         "hit", "base", "positive_blocks", "scored_blocks", "n_blocks",
         "blocks": [{"start", "end", "n", "ic"}, ...]}

    * ``ic`` — the offset-averaged non-overlapping Spearman IC over the whole
      history (:func:`_offset_averaged_ic`).
    * ``n`` — independent observations, ``n_obs // h``; ``se`` —
      ``1/√(n−3)``, the single-offset standard error (conservative: the
      offset average is somewhat more precise than any one offset, by an
      amount that depends on the series' own autocorrelation); ``t = ic/se``.
    * ``hit`` / ``base`` — directional hit rate on rows with a non-zero lean,
      beside the rate a constant majority-direction call would have scored on
      the same rows. A hit rate is only readable against its own null.
    * ``blocks`` — the same IC within ``n_blocks`` consecutive stretches of
      history: consistently positive is a durable edge, one lucky stretch is
      not. ``positive_blocks`` counts those above zero among the
      ``scored_blocks`` with at least :data:`MIN_BLOCK_OBS` observations.
    """
    h = max(1, int(horizon))
    empty = {"ic": float("nan"), "se": float("nan"), "t": float("nan"), "n": 0,
             "n_obs": 0, "horizon": h, "hit": float("nan"), "base": float("nan"),
             "positive_blocks": 0, "scored_blocks": 0, "n_blocks": int(n_blocks),
             "blocks": []}
    if lean is None or price is None or len(lean) == 0 or len(price) == 0:
        return empty

    lean_s = _datetime_index(pd.to_numeric(pd.Series(lean), errors="coerce").astype(float))
    fwd = _forward_log_return(_datetime_index(pd.Series(price)), h, lag)
    df = pd.DataFrame({"lean": lean_s, "fwd": fwd.reindex(lean_s.index)}).dropna()
    if len(df) < 5 * h:
        out = dict(empty)
        out["n_obs"] = int(len(df))
        return out

    x = df["lean"].to_numpy(dtype=np.float64)
    y = df["fwd"].to_numpy(dtype=np.float64)
    ic = _offset_averaged_ic(x, y, h)
    n_ind = len(df) // h
    se = float(1.0 / np.sqrt(max(n_ind - 3, 1)))

    called = x != 0
    if called.any():
        hit = float(np.mean(np.sign(x[called]) == np.sign(y[called])) * 100.0)
        up = float(np.mean(y[called] > 0))
        base = float(max(up, 1.0 - up) * 100.0)
    else:
        hit = base = float("nan")

    blocks = []
    for part in np.array_split(np.arange(len(df)), max(1, int(n_blocks))):
        if not len(part):
            continue
        nb = len(part) // h
        b_ic = (_offset_averaged_ic(x[part], y[part], h) if nb >= MIN_BLOCK_OBS
                else float("nan"))
        blocks.append({"start": df.index[part[0]], "end": df.index[part[-1]],
                       "n": int(nb), "ic": b_ic})
    scored = [b["ic"] for b in blocks if np.isfinite(b["ic"])]

    return {
        "ic": ic, "se": se, "t": float(ic / se) if np.isfinite(ic) else float("nan"),
        "n": int(n_ind), "n_obs": int(len(df)), "horizon": h,
        "hit": hit, "base": base,
        "positive_blocks": int(sum(1 for v in scored if v > 0)),
        "scored_blocks": int(len(scored)), "n_blocks": int(len(blocks)),
        "blocks": blocks,
    }


# ════════════════════════════════════════════════════════════════════════
# The call record — the call as it is issued, not the lean behind it
# ════════════════════════════════════════════════════════════════════════


def claim_outcomes(direction: pd.Series, published: pd.Series, price: pd.Series,
                   horizon: int, lag: int = EXECUTION_LAG) -> pd.DataFrame:
    """One row per CLAIM session whose forward window has closed.

    ``direction`` is +1 (buy), −1 (sell) or 0 (no claim) per session;
    ``published`` marks the sessions on which a claim could have been made.
    Columns: ``direction``; ``fwd`` — the h-session log return entered ``lag``
    sessions later; ``y = direction × fwd``; and the benchmark the claim has to
    beat, taken over EVERY published session of the same target: ``base`` — how
    often a position in that direction won on any day — and ``ex = direction ×
    (fwd − mean fwd)``, the return in excess of holding that direction always.

    The benchmark is the point. On an asset that drifts up, a buy claim wins
    more than half the time whatever it is conditioned on, so a raw hit rate or
    a raw mean return grades the drift, not the call.
    """
    d = _datetime_index(pd.to_numeric(pd.Series(direction), errors="coerce").astype(float))
    pub = _datetime_index(pd.Series(published).astype(bool)).reindex(d.index, fill_value=False)
    fwd = _forward_log_return(_datetime_index(pd.Series(price)), horizon, lag).reindex(d.index)
    ok = pub & fwd.notna()
    mu = float(fwd[ok].mean()) if ok.any() else float("nan")
    up = float((fwd[ok] > 0).mean()) if ok.any() else float("nan")
    out = pd.DataFrame({"direction": np.sign(d.fillna(0.0)), "fwd": fwd})
    out = out[ok & (out["direction"] != 0)].copy()
    out["y"] = out["direction"] * out["fwd"]
    out["ex"] = out["direction"] * (out["fwd"] - mu)
    out["base"] = np.where(out["direction"] > 0, up, 1.0 - up)
    return out


def call_outcomes(fvo: pd.Series, price: pd.Series, horizon: int,
                  lag: int = EXECUTION_LAG) -> pd.DataFrame:
    """:func:`claim_outcomes` for the shipped rule: contrarian past the claim threshold."""
    f = pd.to_numeric(pd.Series(fvo), errors="coerce").astype(float)
    return claim_outcomes(f.map(claim_direction), f.notna(), price, horizon, lag)


_EMPTY_SIDE = {"n_claims": 0, "n_independent": 0, "hit": float("nan"), "base": float("nan"),
               "mean_bps": float("nan"), "excess_bps": float("nan"), "se_bps": float("nan"),
               "t": float("nan")}


def _side(out: pd.DataFrame, h: int) -> dict:
    n = int(len(out))
    if n == 0:
        return dict(_EMPTY_SIDE)
    ex = out["ex"].to_numpy(dtype=np.float64)
    n_ind = max(n // h, 1)
    se = float(np.std(ex, ddof=1) / np.sqrt(n_ind)) if n > 1 else float("nan")
    mean_ex = float(np.mean(ex))
    return {"n_claims": n, "n_independent": int(n // h),
            "hit": float((out["y"] > 0).mean() * 100.0),
            "base": float(out["base"].mean() * 100.0),
            "mean_bps": float(out["y"].mean() * 1e4),
            "excess_bps": mean_ex * 1e4, "se_bps": se * 1e4,
            "t": float(mean_ex / se) if se and np.isfinite(se) and se > 0 else float("nan")}


def summarise_outcomes(out: pd.DataFrame, horizon: int, n_blocks: int = 6) -> dict:
    """The record of a set of claim outcomes (see :func:`call_outcomes`).

    ``hit`` is the share of claims that made money and ``base`` what the same
    directions would have hit on any day. ``mean_bps`` is the raw mean signed
    return per claim; ``excess_bps`` ± ``se_bps`` is that return in excess of
    always holding the direction, and ``t`` is the excess over its SE. The SE
    counts one independent observation per h claims, because claims on
    adjacent sessions share almost all of their forward window.
    """
    h = max(1, int(horizon))
    rec = _side(out, h)
    rec["horizon"] = h
    rec["long"] = _side(out[out["direction"] > 0], h)
    rec["short"] = _side(out[out["direction"] < 0], h)
    blocks = []
    if len(out):
        for part in np.array_split(np.arange(len(out)), max(1, int(n_blocks))):
            if len(part):
                b = _side(out.iloc[part], h)
                blocks.append({"start": out.index[part[0]], "end": out.index[part[-1]],
                               "n": b["n_claims"], "hit": b["hit"], "base": b["base"],
                               "excess_bps": b["excess_bps"]})
    rec["blocks"] = blocks
    scored = [b for b in blocks if b["n"] >= MIN_BLOCK_OBS * h]
    rec["positive_blocks"] = int(sum(1 for b in scored if b["excess_bps"] > 0))
    rec["scored_blocks"] = int(len(scored))
    return rec


def call_record(fvo: pd.Series, price: pd.Series, horizon: int,
                lag: int = EXECUTION_LAG, n_blocks: int = 6) -> dict:
    """What the call has been worth, graded exactly as it is issued.

    A claim is a session where ``|FVO|`` is past the claim threshold; it is
    entered at the close ``lag`` sessions later and held ``horizon`` sessions.
    This is the number the verdict is licensed by. :func:`series_edge` grades
    the continuous lean on every row, which is a different question: a lean
    can rank well and its thresholded call still lose to the drift.
    """
    rec = summarise_outcomes(call_outcomes(fvo, price, horizon, lag), horizon, n_blocks)
    rec["lag"] = int(lag)
    return rec


# ════════════════════════════════════════════════════════════════════════
# What followed the read — the record each piece of evidence has earned
# ════════════════════════════════════════════════════════════════════════
#
# A reading shown beside the call ("Swayam confirms", "price reverts", "the
# world agrees") claims to say something about how the call will go. These
# functions measure whether it has: the same claim outcomes as the call record,
# split by the reading on the claim day. A reading earns a tone only when the
# split is measured — never from its own value.

#: |t| a split must reach before a reading is shown as helping or hurting.
EVIDENCE_T = 2.0


def conditional_record(fvo: pd.Series, price: pd.Series, horizon: int,
                       condition: pd.Series, lag: int = EXECUTION_LAG) -> dict:
    """The call record split by a reading on the claim day.

    ``condition`` holds ``"with"``, ``"against"`` or anything else (unsplit)
    per session. Returns ``{"with": side, "against": side, "t_diff"}`` where
    each side is graded as :func:`summarise_outcomes` grades a side, and
    ``t_diff`` is the difference in excess return per claim (with − against)
    over its standard error.
    """
    h = max(1, int(horizon))
    out = call_outcomes(fvo, price, h, lag)
    cond = _datetime_index(pd.Series(condition)).reindex(out.index)
    rec = {k: _side(out[(cond == k).to_numpy()], h) for k in ("with", "against")}
    w, a = rec["with"], rec["against"]
    se = float(np.hypot(w["se_bps"], a["se_bps"])) if w["n_claims"] > 1 and a["n_claims"] > 1 else float("nan")
    rec["t_diff"] = (float((w["excess_bps"] - a["excess_bps"]) / se)
                     if np.isfinite(se) and se > 0 else float("nan"))
    rec["horizon"] = h
    return rec


def gap_closure(price: pd.Series, fair_value: pd.Series, fvo: pd.Series, horizon: int,
                lag: int = EXECUTION_LAG) -> dict:
    """How claim gaps actually closed over the call's window, per side.

    For every claim session, the log gap ``log P − log FV`` from ``t+lag`` to
    ``t+lag+h``: how often it narrowed, and how much of the narrowing came from
    PRICE moving toward fair value rather than fair value moving to price. A
    call profits only from the price part.
    """
    h = max(1, int(horizon))
    p = _datetime_index(pd.to_numeric(pd.Series(price), errors="coerce").astype(float))
    fv = _datetime_index(pd.to_numeric(pd.Series(fair_value), errors="coerce").astype(float)).reindex(p.index)
    f = _datetime_index(pd.to_numeric(pd.Series(fvo), errors="coerce").astype(float)).reindex(p.index)
    lp, lfv = np.log(p.where(p > 0)), np.log(fv.where(fv > 0))
    gap = lp - lfv
    g0, g1 = gap.shift(-int(lag)), gap.shift(-(int(lag) + h))
    dp = lp.shift(-(int(lag) + h)) - lp.shift(-int(lag))
    d = f.map(claim_direction)
    frame = pd.DataFrame({"d": d, "g0": g0, "g1": g1, "dp": dp}).dropna()
    frame = frame[frame["d"] != 0]

    def one(x: pd.DataFrame) -> dict:
        n = int(len(x))
        if n == 0:
            return {"n": 0, "narrowed_pct": float("nan"), "closure_pct": float("nan"),
                    "price_share": float("nan")}
        s = np.sign(x["g0"])
        closed = -s * (x["g1"] - x["g0"])               # > 0 when the gap narrowed
        by_price = -s * x["dp"]                          # price's part of it
        mc = float(closed.mean())
        return {"n": n, "narrowed_pct": float((x["g1"].abs() < x["g0"].abs()).mean() * 100.0),
                "closure_pct": float(mc / x["g0"].abs().mean() * 100.0) if x["g0"].abs().mean() > 0 else float("nan"),
                "price_share": float(by_price.mean() / mc * 100.0) if mc > 0 else float("nan")}

    return {"long": one(frame[frame["d"] > 0]), "short": one(frame[frame["d"] < 0]),
            "all": one(frame), "horizon": h}


def state_history(fvo: pd.Series, state_of=None) -> dict:
    """How long the current state word has held, its typical spell, and the lean.

    ``run`` counts the published sessions the latest word has held;
    ``typical`` is the median length of that word's completed spells. The lean
    is the share of published sessions read cheap and rich, and the mean FVO —
    a valuation that sits rich most of the time says so here.
    """
    from core.semantics import valuation_state
    state_of = state_of or valuation_state
    f = pd.to_numeric(pd.Series(fvo), errors="coerce").astype(float).dropna()
    if f.empty:
        return {"state": None, "run": 0, "typical": float("nan"), "spells": 0,
                "cheap_pct": float("nan"), "rich_pct": float("nan"), "mean_fvo": float("nan"), "n": 0}
    words = f.map(state_of).to_numpy()
    change = np.r_[True, words[1:] != words[:-1]]
    spell_id = np.cumsum(change)
    lengths = pd.Series(spell_id).value_counts(sort=False).sort_index().to_numpy()
    spell_word = words[change]
    cur = words[-1]
    done = lengths[:-1][spell_word[:-1] == cur]
    d = f.map(claim_direction)
    return {"state": str(cur), "run": int(lengths[-1]),
            "typical": float(np.median(done)) if len(done) else float("nan"),
            "spells": int(len(done)),
            "cheap_pct": float((d > 0).mean() * 100.0), "rich_pct": float((d < 0).mean() * 100.0),
            "mean_fvo": float(f.mean()), "n": int(len(f))}


def read_record(fvo_ts: pd.DataFrame, price: pd.Series, horizon: int,
                swayam_net: pd.Series | None = None, lag: int = EXECUTION_LAG) -> dict:
    """Everything the Read reports about what followed it, on this target.

    ``fvo_ts`` carries ``FVO`` and, where available, ``FairValue``, ``MRProb``
    and ``XSConsistency``; ``swayam_net`` is the native Swayam net breadth
    (oversold − overbought, as a share). Readings are split relative to the
    claim's own direction.
    """
    h = max(1, int(horizon))
    fvo = pd.to_numeric(fvo_ts["FVO"], errors="coerce").astype(float)
    d = fvo.map(claim_direction).astype(float)
    out: dict = {"horizon": h, "history": state_history(fvo)}

    def _cut(series, with_, against):
        s = pd.Series(np.where(with_(series), "with", np.where(against(series), "against", "")),
                      index=series.index).where(series.notna(), "")
        return s

    if "MRProb" in fvo_ts.columns:
        mr = pd.to_numeric(fvo_ts["MRProb"], errors="coerce")
        out["reversion"] = conditional_record(fvo, price, h, _cut(mr, lambda x: x >= 0.8, lambda x: x < 0.55), lag)
    if "XSConsistency" in fvo_ts.columns:
        xs = pd.to_numeric(fvo_ts["XSConsistency"], errors="coerce")
        out["cross_section"] = conditional_record(fvo, price, h, _cut(xs, lambda x: x >= 0.75, lambda x: x < 0.5), lag)
    if swayam_net is not None and len(swayam_net):
        net = pd.to_numeric(pd.Series(swayam_net), errors="coerce")
        net = net[~net.index.duplicated(keep="last")].reindex(fvo.index)
        al = net * d
        out["convergence"] = conditional_record(fvo, price, h, _cut(al, lambda x: x > 0.1, lambda x: x < -0.1), lag)
    if "MulaDriftPct" in fvo_ts.columns:
        # The error-correction "expected move", graded like any other lean.
        out["drift"] = series_edge(pd.to_numeric(fvo_ts["MulaDriftPct"], errors="coerce"), price, h)
    if "FairValue" in fvo_ts.columns:
        # The gap is measured on the valued close, which is what fair value is in.
        close = fvo_ts["Price"] if "Price" in fvo_ts.columns else price
        out["closure"] = gap_closure(close, pd.to_numeric(fvo_ts["FairValue"], errors="coerce"), fvo, h, lag)
    return out

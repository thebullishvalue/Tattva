"""
Tattva — one target's full analysis, start to finish, with no Streamlit in it.

``run_prepared`` takes a :class:`pipeline.prep.PreparedPanel` and returns a
:class:`RunResult`: Mūla's valuation, Swayam's breadth, the convergence
evidence, every grade, and the precedent base rate. The app, the studies and
the tests all call this one function.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

from analytics.analogs import analog_skill_by_horizon, find_similar_periods, summarize_forward
from convergence import intelligence
from convergence.divergence_detector import CrossSystemDivergenceDetector
from convergence.normalization import consensus_series
from core.config import MIN_DATA_POINTS, STOCK_TARGET_MARKETS, swayam_macro_columns
from core.logger_config import console
from data.calendars import resolve_exchange
from data.fetcher import total_return_index
from core.semantics import breadth_lean, claim_direction, valuation_lean
from engines.mula import MulaEngine
from engines.mula.blocks import block_membership
from engines.swayam import (aggregate_views, build_swayam_frames,
                            default_swayam_members, effective_member_count)
from engines.swayam.kernel import view_skill_weights

from .prep import DATE_COL, PreparedPanel, prepare

Progress = Callable[[int, str, str], None]

#: Net view breadth inside this band is no lean (e.g. 0% oversold vs 0%
#: overbought, the commonest day).
SWAYAM_LEAN_DEAD = 0.10

#: Per-view columns the Swayam page's drill-down reads; the rest is dropped
#: once aggregation has used it.
SWAYAM_DRILLDOWN_COLS = (
    "Close", "MSF_Osc", "MMR_Osc", "Unified_Osc", "Condition",
    "Regime", "Vol_Regime", "Change_Point", "Confidence",
)


@dataclass
class RunResult:
    prepared: PreparedPanel
    engine: MulaEngine
    signal: dict
    model_stats: dict
    fvo_ts: pd.DataFrame
    swayam_daily: pd.DataFrame
    swayam_view_dfs: dict
    swayam_view_weights: dict | None
    swayam_n_eff: float | None
    swayam_native_last: pd.Timestamp | None
    convergence_df: pd.DataFrame
    divergence_events: pd.DataFrame
    hero_series: pd.Series | None
    edges: dict
    precedent_summary: dict | None
    analogs: list = field(default_factory=list)
    precedent_skill: dict | None = None


def _fmt(v, spec, none="n/a"):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return none
    return format(v, spec) if np.isfinite(v) else none


def _slim(dfs: dict) -> dict:
    out = {}
    for name, df in (dfs or {}).items():
        cols = [c for c in SWAYAM_DRILLDOWN_COLS if c in df.columns]
        out[name] = df[cols] if cols else df.iloc[:, :0]
    return out


def swayam_driver_frame(df: pd.DataFrame, target: str) -> pd.DataFrame:
    """The panel Mūla reads, date-indexed, as Swayam's MMR driver pool."""
    if DATE_COL not in df.columns:
        return pd.DataFrame()
    cols = [c for c in df.select_dtypes(include=[np.number]).columns
            if c not in STOCK_TARGET_MARKETS or c == target]
    out = df[[DATE_COL] + cols].copy()
    out.index = pd.to_datetime(out.pop(DATE_COL), errors="coerce").dt.normalize()
    out = out[~out.index.isna()]
    return out[~out.index.duplicated(keep="last")]


# ── Phase: Mūla ─────────────────────────────────────────────────────────────

def run_mula(prep: PreparedPanel, progress: Progress | None = None,
             today: pd.Timestamp | None = None) -> MulaEngine:
    cfg = prep.config
    blk_names, blk_map = block_membership(prep.features)
    console.section("Engine Configuration")
    console.item("Target", prep.target)
    console.item("Cross-section", f"{len(prep.features)} macro instruments → {len(blk_names)} asset-class blocks")
    console.item("Blocks", ", ".join(f"{b}({sum(1 for v in blk_map.values() if v == b)})" for b in blk_names))
    console.item("Observations", f"{len(prep.price)} rows")
    console.item("Burn-in", f"{cfg.fvo_burn_in} rows before first publication")
    console.item("Print Floor", f"{cfg.fvo_min_prints} prints before an instrument may join")
    console.item("Coefficient Memory", f"deltas {cfg.fvo_valuation_deltas}")
    console.item("Min Data Points", MIN_DATA_POINTS)

    engine = MulaEngine()
    cb = None
    if progress is not None:
        cb = lambda pct, msg: progress(int(20 + pct * 20), "Running Mūla", msg)  # noqa: E731
    engine.fit(prep.price, prep.panel, printed=prep.printed, feature_names=prep.features,
               config=cfg, progress_callback=cb, today=today)
    # The analog matcher and the graders key off a column named "Price".
    engine.ts_data["Price"] = prep.price.to_numpy(dtype=np.float64)
    return engine


def _log_mula(engine: MulaEngine, prep: PreparedPanel) -> dict:
    sig = engine.get_current_signal()
    stats = engine.get_model_stats()
    h = prep.config.forecast_horizon
    console.section("Engine Results")
    console.item("Valuation", f"{sig.get('valuation_state', '?')} · oscillator "
                 f"{_fmt(sig.get('fvo'), '+.2f')}σ ({_fmt((sig.get('pct_mispricing') or 0) * 100, '+.2f')}% vs fair value)")
    console.item("Fair Value", f"{_fmt(sig.get('fair_value'), ',.2f')} vs price {_fmt(sig.get('actual'), ',.2f')}")
    if sig.get("asof_row_withheld"):
        console.warning(f"Latest session not valued ({sig.get('withheld_reason')}) — reading is the last valued session")
    console.item("R² vs Trailing Mean", f"{_fmt(stats.get('r2_vs_anchor'), '+.3f')} (high by construction: fair value tracks price)")
    console.item("Model Spread", f"{_fmt((sig.get('model_spread') or 0) * 10000, '.1f')} bps (SD of the fair-value level)")
    console.item("Cross-Section", f"{_fmt(sig.get('xs_consistency'), '.2f')} (leave-one-block-out sign agreement)")
    console.item("Price-side reversion", f"P={_fmt(sig.get('mr_prob'), '.2f')} · κ̂ {_fmt(sig.get('mula_kappa'), '+.4f')}/d · "
                 f"ECM {h}d drift {_fmt(sig.get('expected_drift_pct'), '+.2f')}% "
                 f"± {_fmt(sig.get('drift_sd_pct'), '.2f')}%")
    console.item("Gap Half-Life", f"{_fmt(sig.get('gap_half_life'), '.0f')}d (online AR1) · "
                 f"OU {_fmt(sig.get('ou_half_life'), '.0f')}d (full history)")
    wr = engine.ts_data.get("WithheldReason")
    if wr is not None:
        wr = wr.astype(str)
        counts = wr[wr != ""].value_counts()
        if len(counts):
            console.item("Gaps in the trace", " · ".join(f"{k}: {int(v)}" for k, v in counts.items()))
        bad = int(counts.get("incomplete fetch", 0))
        if bad:
            dates = prep.calendar[np.asarray(wr == "incomplete fetch")]
            console.warning(
                f"{bad} session(s) withheld as INCOMPLETE FETCH "
                f"({', '.join(f'{d:%Y-%m-%d}' for d in list(dates)[-3:])}). The calendar says those "
                f"exchanges were open, so this is a data gap in this run — refresh to fill it.")
    console.item("Factors", f"k={sig.get('k_factors')} above the MP edge · "
                            f"{sig.get('n_available')} instruments printed on the latest row")
    console.item("Market Regime", f"{sig.get('market_regime')} (stress pct {_fmt(sig.get('stress'), '.2f')})")
    console.success(f"Mūla engine complete | {len(engine.ts_data)} output rows "
                    f"({int(engine.ts_data['Valid'].sum())} valued, {engine.min_train_size} burn-in)")
    return sig


# ── Phase: Swayam ───────────────────────────────────────────────────────────

def run_swayam(prep: PreparedPanel, ohlcv: pd.DataFrame | None, drivers: pd.DataFrame,
               progress: Progress | None = None) -> dict:
    """The view bank and its skill-weighted aggregate, on Swayam's own calendar."""
    cfg, h = prep.config, prep.config.forecast_horizon
    out = {"view_dfs": {}, "daily": pd.DataFrame(), "n_eff": None, "view_weights": None}
    if ohlcv is None or ohlcv.empty:
        return out
    console.section("Self-Referential View Bank")
    pool = list(drivers.columns)
    copies = set(prep.report.get("copies") or ())
    cols = [c for c in swayam_macro_columns(prep.target, pool) if c not in copies]
    console.item("Leakage guard", f"{len(pool) - len(cols)} drivers dropped (the target and its near-replicas)")
    members = default_swayam_members(cfg.swayam_lengths, cfg.swayam_roc_frac)
    console.item("Views (bank)", f"{len(members)} · timescale × information-set × mechanism")

    def _cb(done, total, name):
        if progress is not None:
            progress(int(45 + done / max(total, 1) * 30), "Running Swayam", f"{done} of {total} views")

    views = build_swayam_frames(
        ohlcv, drivers, cols, members=members,
        regime_sensitivity=cfg.swayam_regime_sensitivity, base_weight=cfg.swayam_base_weight,
        num_vars=cfg.swayam_mmr_num_vars, oversold=cfg.swayam_oversold,
        overbought=cfg.swayam_overbought, progress_cb=_cb,
    )
    if not views:
        return out
    out["n_eff"] = effective_member_count(views)
    console.success(f"View bank: {len(views)} views · ~{out['n_eff']:.1f} effective")
    weights = view_skill_weights(views, horizon=h)
    out["daily"] = aggregate_views(views, weights=weights)
    if not weights.empty:
        last = weights.iloc[-1].sort_values(ascending=False)
        out["view_weights"] = {k: float(v) for k, v in weights.iloc[-1].items()}
        console.item("Top Views", " · ".join(f"{k} {v:.2f}" for k, v in last.head(4).items()))
    out["view_dfs"] = _slim(views)
    return out


def _onto_calendar(daily: pd.DataFrame, cal: pd.DatetimeIndex) -> tuple[pd.DataFrame, pd.Timestamp | None]:
    """Carry Swayam's aggregate onto the model calendar, marking native rows."""
    if daily.empty:
        return daily, None
    native_last = pd.Timestamp(daily.index.max())
    nd = daily.copy()
    nd.index = pd.to_datetime(nd.index).normalize()
    nd = nd[~nd.index.duplicated(keep="last")].sort_index()
    spine = pd.DatetimeIndex(sorted(cal.normalize().unique()))
    native = set(nd.index)
    out = nd.reindex(spine, method="ffill").dropna(how="all")
    out["_Native"] = out.index.isin(native)
    return out, native_last


# ── Phase: convergence, grades ──────────────────────────────────────────────

def run_convergence(prep: PreparedPanel, fvo_ts: pd.DataFrame, swayam_daily: pd.DataFrame) -> dict:
    """The two engines side by side, session by session.

    ``convergence_df`` has one row per session on which Mūla published and
    Swayam has a row: both leans (bullish-positive), whether Swayam's row was
    observed or carried forward, ``agree`` — 1 when both lean the same way,
    0 when they oppose, NaN when either makes no claim or Swayam's row is
    carried — and ``proxy_agree``, the same with Swayam replaced by minus the
    sign of the 5-session return, which agreement must be read against. Divergence events and
    the normalised consensus are built from the same join.
    """
    empty = {"convergence_df": pd.DataFrame(), "events": CrossSystemDivergenceDetector().get_events(),
             "hero_series": None}
    if swayam_daily is None or swayam_daily.empty or "FVO" not in fvo_ts.columns:
        return empty
    sw = swayam_daily[~swayam_daily.index.duplicated(keep="last")]
    fvo = pd.to_numeric(fvo_ts["FVO"], errors="coerce")
    j = pd.DataFrame({"fvo": fvo}).join(
        sw[[c for c in ("Oversold_Pct", "Overbought_Pct", "Avg_Signal", "_Native") if c in sw.columns]],
        how="inner")
    j = j[j["fvo"].notna() & j["Oversold_Pct"].notna()]
    if j.empty:
        return empty
    j["mula_lean"] = j["fvo"].map(valuation_lean)
    j["swayam_lean"] = [breadth_lean(a, b) for a, b in zip(j["Oversold_Pct"], j["Overbought_Pct"])]
    j["swayam_native"] = j["_Native"].astype(bool) if "_Native" in j.columns else True
    m_dir = j["fvo"].map(claim_direction)
    s_dir = np.sign(j["swayam_lean"].where(j["swayam_lean"].abs() >= SWAYAM_LEAN_DEAD, 0.0))
    # Agreement is counted only on sessions Swayam actually observed: a row
    # carried forward is its last reading, not a second opinion on this one.
    s_dir = s_dir.where(j["swayam_native"], 0.0)
    j["agree"] = np.where((m_dir == 0) | (s_dir == 0), np.nan, (m_dir == s_dir).astype(float))
    # The stand-in. Swayam's lean is, session for session, close to minus the
    # sign of the 5-session return (same sign on ~87% of sessions across the
    # catalogue), and Mūla's gap widens with recent moves too, so the engines
    # agree more often than chance whatever either is worth. ``proxy_agree``
    # is the same agreement with Swayam replaced by −sign(5-session return),
    # on the same sessions: the number an "agreement" has to be read against
    # (catalogue median: 66% for Swayam, 65% for the stand-in — audit Dec 2026).
    if "Price" in fvo_ts.columns:
        lp = np.log(pd.to_numeric(fvo_ts["Price"], errors="coerce").where(lambda x: x > 0))
        r5 = lp.diff(5).reindex(j.index)
        p_dir = -np.sign(r5)
        j["proxy_agree"] = np.where(j["agree"].isna() | ~np.isfinite(r5), np.nan,
                                    (m_dir == p_dir).astype(float))
    else:
        j["proxy_agree"] = np.nan

    detector = CrossSystemDivergenceDetector()
    for row in j.itertuples():
        detector.detect({"fvo": row.fvo},
                        {"oversold_pct": row.Oversold_Pct, "overbought_pct": row.Overbought_Pct,
                         "avg_unified_osc": getattr(row, "Avg_Signal", 0.0)},
                        str(pd.Timestamp(row.Index).date()))
    events = detector.get_events()
    both = j["agree"].dropna()
    console.item("Both engines", f"{len(j)} sessions ({int(j['swayam_native'].sum())} with a native Swayam row)")
    if len(both):
        _px = j["proxy_agree"].dropna()
        console.item("Sign agreement", f"{both.mean():.0%} of the {len(both)} sessions on which both lean"
                     + (f" · a 5-session-return stand-in agrees {_px.mean():.0%}" if len(_px) else ""))
    console.item("Divergence events", len(events))
    consensus = consensus_series(fvo_ts, swayam_daily)
    return {"convergence_df": j[["fvo", "mula_lean", "swayam_lean", "swayam_native", "agree", "proxy_agree"]],
            "events": events,
            "hero_series": (consensus["Consensus"].rename("Consensus") if not consensus.empty else None)}


def _log_read(r: dict) -> None:
    """One console line per measured reading, and the gap-closure split."""
    for k, name in (("reversion", "Reversion"), ("cross_section", "Cross-section"),
                    ("convergence", "Swayam alignment")):
        c = r.get(k)
        if not c:
            continue
        w, a = c["with"], c["against"]
        console.item(f"{name} split", f"with {w['n_claims']} · {_fmt(w['excess_bps'], '+.0f')} bps · "
                     f"against {a['n_claims']} · {_fmt(a['excess_bps'], '+.0f')} bps · "
                     f"t(diff) {_fmt(c['t_diff'], '+.2f')}")
    cl = (r.get("closure") or {}).get("all") or {}
    if cl.get("n"):
        console.item("Gap closure", f"narrowed on {_fmt(cl['narrowed_pct'], '.0f')}% of {cl['n']} claims · "
                     f"price did {_fmt(cl['price_share'], '.0f')}% of the closing")


def grade(prep: PreparedPanel, fvo_ts: pd.DataFrame, swayam_daily: pd.DataFrame) -> dict:
    """Every engine's lean against the h-session forward return."""
    h = prep.config.forecast_horizon
    price = pd.to_numeric(fvo_ts["GradePrice" if "GradePrice" in fvo_ts.columns else "Price"],
                          errors="coerce")
    edges: dict = {}
    try:
        fvo = pd.to_numeric(fvo_ts["FVO"], errors="coerce")
        edges["mula"] = intelligence.series_edge(fvo.map(valuation_lean).where(fvo.notna()), price, h)
        edges["call"] = intelligence.call_record(fvo, price, h)
        c = edges["call"]
        if c["n_claims"]:
            console.item("Call as issued", f"{c['n_claims']} claims · hit {c['hit']:.1f}% vs base "
                         f"{c['base']:.1f}% · excess {c['excess_bps']:+.0f} ± {c['se_bps']:.0f} bps per claim")
        sw_net = None
        if not swayam_daily.empty:
            sw = (swayam_daily[swayam_daily["_Native"].astype(bool)]
                  if "_Native" in swayam_daily.columns else swayam_daily)
            edges["swayam"] = intelligence.series_edge(
                pd.Series([breadth_lean(a, b) for a, b in zip(sw["Oversold_Pct"], sw["Overbought_Pct"])],
                          index=sw.index), price, h)
            sw_net = (pd.to_numeric(sw["Oversold_Pct"], errors="coerce")
                      - pd.to_numeric(sw["Overbought_Pct"], errors="coerce")) / 100.0
            # What breadth is made of: its correlation with the target's own
            # trailing return. Measured across the catalogue it is about −0.7
            # against the last five sessions — an inverted short-term return.
            lp = np.log(price.where(price > 0))
            _n = sw_net[~sw_net.index.duplicated(keep="last")]
            edges["swayam_profile"] = {
                f"corr_m{k}": float(_n.corr((lp - lp.shift(k)).reindex(_n.index)))
                for k in (5, 21)}
        # What followed the read: each reading's split record, how gaps closed.
        edges["read"] = intelligence.read_record(fvo_ts, price, h, sw_net)
        _log_read(edges["read"])
        for k, e in edges.items():
            if k in ("call", "read", "swayam_profile"):
                continue
            console.item(f"{'Mūla' if k == 'mula' else k.capitalize()} edge", (f"IC {e['ic']:+.3f} ± {e['se']:.3f} · {e['n']} calls · "
                                       f"{e['positive_blocks']}/{e['scored_blocks']} periods +")
                         if e and e.get("ic") is not None and np.isfinite(e["ic"]) else "not graded")
    except Exception as e:                           # noqa: BLE001 - a diagnostic, not the run
        console.warning(f"Edge grading skipped: {type(e).__name__}: {e}")
    return edges


def precedent(prep: PreparedPanel, engine: MulaEngine) -> tuple[dict | None, list, dict | None]:
    """The analog base rate at the forecast horizon, the analogs behind it, and
    the matcher's own walk-forward skill at that horizon."""
    cfg = prep.config
    ts = engine.ts_data.copy()
    ts["Date"] = prep.calendar
    summary, analogs, skill = None, [], None
    try:
        hold = tuple(cfg.precedent_horizons)
        analogs = find_similar_periods(ts, prep.target, hold_horizons=hold,
                                       mom_window=cfg.analog_mom_window) or []
        ps = summarize_forward(analogs, hold) if analogs else {}
        hp = int(cfg.forecast_horizon)
        if hp not in ps:
            cands = [x for x in hold if x <= hp]
            hp = max(cands) if cands else min(hold)
        row = ps.get(int(hp))
        if row:
            summary = {"horizon": int(hp), "median": float(row["median"]),
                       "positive_pct": float(row["positive_pct"]),
                       "n": int(row["n"]), "n_eff": float(row.get("n_eff", row["n"])),
                       "p25": float(row.get("p25", float("nan"))),
                       "p75": float(row.get("p75", float("nan"))),
                       "base_positive_pct": float(row.get("base_positive_pct", float("nan"))),
                       "base_median": float(row.get("base_median", float("nan"))),
                       "excess_positive": float(row.get("excess_positive", float("nan"))),
                       "usable": bool(row.get("usable", True)),
                       "note": str(row.get("note", "") or "")}
            sk = analog_skill_by_horizon(ts, prep.target, hold, mom_window=cfg.analog_mom_window,
                                         only=(int(hp),)).get(int(hp))
            if sk:
                skill = {k: (float(sk[k]) if np.isfinite(sk[k]) else None)
                         for k in ("hit", "base", "edge", "edge_se", "edge_t", "ic")} | {
                    "n": int(sk["n"]), "horizon": int(hp), "calib": sk.get("calib") or {}}
        console.item("Analogs", f"{len(analogs)} similar periods · horizons "
                                 f"{', '.join(f'{x}d' for x in hold)}")
        if summary:
            console.item(f"Base rate · {summary['horizon']}d",
                         f"median {summary['median']:+.2f}% · {summary['positive_pct']:.0f}% positive "
                         f"(any window {_fmt(summary['base_positive_pct'], '.0f')}%) · "
                         f"n {summary['n']} (≈{summary['n_eff']:.0f} effective)")
        if skill and skill.get("hit") is not None:
            console.item("Matcher skill", f"hit {skill['hit']:.1f}% vs drift {_fmt(skill['base'], '.1f')}% · "
                                          f"edge t {_fmt(skill.get('edge_t'), '+.2f')} · "
                                          f"{skill['n']} walk-forward calls")
    except Exception as e:                           # noqa: BLE001 - evidence, not the run
        console.warning(f"Precedent read skipped: {type(e).__name__}: {e}")
    return summary, analogs, skill


# ── The whole run ───────────────────────────────────────────────────────────

def run_prepared(prep: PreparedPanel, df: pd.DataFrame | None = None, *,
                 ohlcv: pd.DataFrame | None = None, progress: Progress | None = None,
                 today: pd.Timestamp | None = None) -> RunResult:
    """Run every phase for an already-prepared target.

    ``df`` is the shared model matrix (Swayam's driver pool is read from it);
    ``ohlcv`` the target's own OHLCV, or ``None`` for a target without one —
    Swayam is then skipped and its evidence reads as absent.
    """
    def _p(pct, title, detail=""):
        if progress is not None:
            progress(int(pct), title, detail)

    console.start_phase("MŪLA ENGINE", 2, 5)
    _p(20, "Running Mūla", f"Against {len(prep.features)} instruments, {len(prep.price):,} sessions")
    engine = run_mula(prep, progress, today)
    sig = _log_mula(engine, prep)
    console.end_phase("MŪLA ENGINE")
    _p(40, "Mūla Finished", f"{sig.get('valuation_state', '')} · {_fmt(sig.get('fvo'), '+.2f')}σ")

    # A target that trades seven days a week is read on the model calendar by
    # both engines, so "ten sessions" is the same ten for each.
    if ohlcv is not None and not ohlcv.empty and resolve_exchange(prep.report.get("ticker")) == "CRYPTO":
        _ix = pd.DatetimeIndex(ohlcv.index)
        _ix = (_ix.tz_localize(None) if _ix.tz is not None else _ix).normalize()
        ohlcv = ohlcv[_ix.isin(prep.calendar)]

    console.start_phase("SWAYAM ENGINE", 3, 5)
    _p(42, "Running Swayam", "The target's own price, view by view")
    drivers = swayam_driver_frame(df, prep.target) if df is not None else pd.DataFrame()
    sw = run_swayam(prep, ohlcv, drivers, progress)
    swayam_daily, native_last = _onto_calendar(sw["daily"], prep.calendar)
    console.end_phase("SWAYAM ENGINE")
    _p(75, "Swayam Finished", f"{len(sw['view_dfs'])} views · {len(swayam_daily)} sessions")

    console.start_phase("CONVERGENCE", 4, 5)
    _p(76, "Setting The Engines Side By Side", "Session by session")
    fvo_ts = engine.ts_data.copy()
    fvo_ts["Date"] = prep.calendar
    fvo_ts = fvo_ts.set_index("Date")
    fvo_ts = fvo_ts[~fvo_ts.index.duplicated(keep="last")]
    # What forward returns are graded on: the total return where the target
    # pays dividends, the traded price otherwise. Valuation keeps the close.
    tr = total_return_index(ohlcv)
    if tr is not None:
        tr = tr.reindex(fvo_ts.index).ffill()
        if tr.notna().sum() >= 0.9 * len(fvo_ts):
            fvo_ts["GradePrice"] = tr
            console.item("Grading price", "total return (traded close + dividends, built forward)")
    conv = run_convergence(prep, fvo_ts, swayam_daily)
    _p(93, "Grading Past Readings", f"What price did over the next {prep.config.forecast_horizon} sessions")
    edges = grade(prep, fvo_ts, swayam_daily)
    console.end_phase("CONVERGENCE")

    console.start_phase("PRECEDENT", 5, 5)
    _p(96, "Looking For Precedents", "Past sessions like the latest")
    summary, analogs, skill = precedent(prep, engine)
    console.end_phase("PRECEDENT")
    _p(100, "Analysis Finished", prep.target)

    return RunResult(
        prepared=prep, engine=engine, signal=engine.get_current_signal(),
        model_stats=engine.get_model_stats(), fvo_ts=fvo_ts,
        swayam_daily=swayam_daily, swayam_view_dfs=sw["view_dfs"],
        swayam_view_weights=sw["view_weights"], swayam_n_eff=sw["n_eff"],
        swayam_native_last=native_last,
        convergence_df=conv["convergence_df"], divergence_events=conv["events"],
        hero_series=conv["hero_series"],
        edges=edges, precedent_summary=summary, analogs=analogs, precedent_skill=skill,
    )


def run_target(df: pd.DataFrame, target: str, *, ohlcv: pd.DataFrame | None = None,
               progress: Progress | None = None, today: pd.Timestamp | None = None) -> RunResult:
    """``prepare`` then :func:`run_prepared`. Raises ``PrepError`` on unusable data."""
    return run_prepared(prepare(df, target), df, ohlcv=ohlcv, progress=progress, today=today)

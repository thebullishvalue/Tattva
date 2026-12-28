"""
Tattva — System tab: does the machinery behind the call actually hold up?

Everything here answers a question the engine pages assume the answer to. Each
engine page grades its own lean; this page puts the grades side by side, shows
the call's record as issued (the record that licenses a BUY / SELL), how the
valuation gap has actually closed, and whether the data layer is healthy.

Reading order — the house convention every analysis tab follows:

  1 ANSWER    does any of it work?               Walk-forward edge, every engine
  2 TRUST     may a call be issued?              The call's record, target and class
  3 STATE     how does the gap close?            Closure split: price vs fair value
  4 DETAIL    is the data sound?                 Data layer health, and where it is kept

Every edge is graded against its own standard error (``ui.components.edge_tier``);
a size without its noise band is not shown as an edge. The ADF / KPSS
"is the gap stationary?" cards went: the gap is stationary by construction
on a fair value that tracks price, so they were green on every target.
"""

from __future__ import annotations

import html
import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ui.theme import (chart_layout, style_axes,
                      chart_color, grid_rgba)
from ui.components import (CLASS_WORDS, render_metric_card, render_section_header,
                           render_empty_state, render_chart_panel, render_table_panel,
                           render_interpretation_card, edge_tier, edge_periods)
from core.config import UI_CHART_HEIGHT_MEDIUM
from data.cache import all_caches
from data.circuit_breaker import all_circuits, CircuitState
from data import store as data_store
from pipeline import ledger
from ui import usage

#: The engines graded on the System page, in reading order: key in the
#: ``edges`` session dict → (display name, what is graded).
_EDGE_ROWS = (
    ("mula", "Mūla", "the valuation lean (−oscillator ÷ 2, capped at ±1)"),
    ("swayam", "Swayam", "net breadth (oversold − overbought)"),
)


#: What each kept store holds, as the page names it.
_CACHE_NAMES = {"ohlcv": "Target Prices", "macro": "Market Data", "symbol_resolution": "Stock Symbols"}


def _span(seconds: float) -> str:
    """``3600`` → ``"1 hour"``."""
    for size, word in ((86400, "day"), (3600, "hour"), (60, "minute"), (1, "second")):
        if seconds >= size:
            n = round(seconds / size)
            return f"{n:g} {word}{'s' if n != 1 else ''}"
    return "no time"


def _render_edges(edges: dict, horizon: int) -> None:
    """Every engine's walk-forward edge, side by side, graded one way."""
    rows, bars = [], []
    for key, name, what in _EDGE_ROWS:
        e = (edges or {}).get(key) or {}
        ic = e.get("ic")
        tier, chip = edge_tier(ic, e.get("se"))
        pos, nb = edge_periods(e)
        rows.append({
            "Engine": name, "Lean graded": what,
            "IC": f"{ic:+.3f}" if ic is not None and np.isfinite(ic) else "—",
            "Standard error": f"{e['se']:.3f}" if e.get("se") is not None and np.isfinite(e.get("se")) else "—",
            "Windows": int(e.get("n", 0) or 0),
            "Periods above zero": f"{pos}/{nb}" if nb else "—",
            "Verdict": chip.capitalize(),
        })
        for b in e.get("blocks") or []:
            if b.get("ic") is not None and np.isfinite(b.get("ic")):
                bars.append((name, f"{str(b.get('start'))[:7]}", b.get("ic")))
    if not any(r["IC"] != "—" for r in rows):
        render_empty_state(
            "Nothing graded yet",
            "Each engine needs about a year of readings, after the history it learns from, before its "
            "lean can be graded.",
            eyebrow="System",
        )
        return
    render_table_panel(pd.DataFrame(rows), "system-edges", units=f"IC over the next {horizon} sessions, windows not overlapping", windowed=False,
                       label_col="Engine", max_height=200,
                       footer="IC is how well the lean ranked the moves that followed: 0 = not at all, +1 = perfectly. "
                              "A measured edge needs two standard errors, and a lasting one is above zero in most "
                              "periods, not large in one.")
    if bars:
        fig = go.Figure()
        colours = {"Mūla": "violet", "Swayam": "cyan"}
        for name in dict.fromkeys(n for n, _p, _v in bars):
            pts = [(p, v) for n, p, v in bars if n == name]
            fig.add_trace(go.Bar(x=[p for p, _ in pts], y=[v for _, v in pts], name=name,
                                 marker=dict(color=chart_color(colours.get(name, "slate")))))
        fig.add_hline(y=0, line_color=grid_rgba(0.10), line_width=0.6)
        fig.update_layout(**chart_layout(height=UI_CHART_HEIGHT_MEDIUM), barmode="group")
        style_axes(fig, y_title="IC per period")
        render_chart_panel(fig, "system-edge-blocks", units="IC per period, by engine", windowed=False)


def _render_call_record(edges: dict, target: str, horizon: int) -> None:
    """The call as issued: this target, and its asset class pooled."""
    from core.trust import LICENCE_T, class_record, clears, licence, live_confirmation, load_record
    from pipeline.livecheck import CONFIRM_T, MIN_INDEPENDENT
    render_section_header(
        "The Call's Record",
        f"Every past claim, entered at the next close and held {horizon} sessions, against what the "
        f"same direction earned on any day. Only the asset class's rows can license a call; one "
        f"target's own have too few claims.",
        icon="target", accent="accent",
    )
    own, cls = edges.get("call") or {}, class_record(target) or {}
    disc = float((load_record() or {}).get("breadth_discount") or 1)
    rows = []
    for scope, rec in (("This target", own), (f"Asset class ({CLASS_WORDS.get(cls.get('asset_class'), '—')})", cls)):
        for side, name in (("long", "Buy claims"), ("short", "Sell claims")):
            r = (rec or {}).get(side) or {}
            if not r.get("n_claims"):
                continue
            rows.append({
                "Scope": scope, "Side": name, "Claims": int(r["n_claims"]),
                "Right %": r.get("hit"), "Any day %": r.get("base"),
                "Excess, bps": r.get("excess_bps"), "t": r.get("t"),
                "t (dates)": r.get("t_dates") if scope != "This target" else None,
                "Licensed": ({"licensed": "yes", "pending": "live record pending", "no": "no"}[
                    licence(r, live_confirmation(target, side) if clears(r) else None)]
                    if scope != "This target" else "—"),
            })
    if not rows:
        render_empty_state("No graded claims yet",
                           f"A claim is graded {horizon} sessions after it was entered, and none here is that old.", eyebrow="System")
        return
    render_table_panel(pd.DataFrame(rows), "system-call-record", windowed=False, label_col="Scope",
                       units="excess = earned beyond always holding the direction", max_height=220,
                       col_precision={"Right %": 1, "Any day %": 1, "Excess, bps": 0, "t": 2, "t (dates)": 2,
                                      "Claims": 0},
                       footer=f"A side's backtest clears when the smaller of its two t's is at least {LICENCE_T:g} "
                              f"and it was right more often than on any day. t counts one claim per {horizon} "
                              f"sessions per target and divides by {disc:g} because a class's targets move together; "
                              f"t (dates) measures that from the dates instead. The bar is {LICENCE_T:g}, not 2, "
                              "because ten sides are tested at once. A side that clears is licensed only once its "
                              f"own closing Reads have {MIN_INDEPENDENT} independent calls and a live t of at least "
                              f"{CONFIRM_T:g}.")


def _render_gap(edges: dict, signal: dict, horizon: int) -> None:
    """How Mūla's gap has actually closed on this target — measured, not tested for.

    This section used to ask "is the gap a valid mean-reverting spread?" with
    ADF / KPSS and colour the answer green. On a fair value that is a one-step
    forecast tracking price, the gap is stationary by construction: ADF
    rejected a unit root on every catalogue target (audit, Dec 2026), so the
    green card carried no information about whether the valuation means
    anything. What does carry it is how the gap closed: how often it narrowed
    over the horizon, and how much of that was PRICE moving rather than fair
    value catching up — the part a trade could earn.
    """
    render_section_header(
        "How The Gap Has Closed",
        f"Every past claim on this target, followed {horizon} sessions: did the gap narrow, and "
        f"did price or fair value do the closing? A gap that closes by fair value moving is a "
        f"valuation catching up, not a price forecast.",
        icon="crosshair", accent="violet",
    )
    clo = ((edges.get("read") or {}).get("closure") or {})
    rows = []
    for key, name in (("long", "Cheap claims"), ("short", "Rich claims"), ("all", "All claims")):
        c = clo.get(key) or {}
        if not int(c.get("n", 0) or 0):
            continue
        rows.append({"Claims": name, "Sessions": int(c["n"]),
                     "Narrowed %": c.get("narrowed_pct"), "Gap closed %": c.get("closure_pct"),
                     "Price share %": c.get("price_share")})
    hl = signal.get("ou_half_life")
    hist = (edges.get("read") or {}).get("history") or {}
    bits = []
    if hl is not None and np.isfinite(hl):
        bits.append(f"Over the full history a gap took {float(hl):.0f} sessions to halve, whichever side closed "
                    f"it (Mūla's own card gives recent sessions more weight).")
    if hist.get("typical") is not None and np.isfinite(hist.get("typical")):
        bits.append(f"A spell of one valuation word typically lasts {float(hist['typical']):.0f} sessions.")
    bits.append("Price share: 100% = price did all the closing; 0% = fair value did; below 0 = "
                "price moved further away while fair value closed the gap.")
    if not rows:
        render_empty_state("No finished claims yet",
                           f"A claim is followed for {horizon} sessions, and none on this target is that old.",
                           eyebrow="System")
        return
    render_table_panel(pd.DataFrame(rows), "system-gap-closure", windowed=False, label_col="Claims",
                       units=f"over the next {horizon} sessions", max_height=200,
                       col_precision={"Narrowed %": 0, "Gap closed %": 0, "Price share %": 0, "Sessions": 0},
                       footer=" ".join(bits))


def render_diagnostics_tab(engine, signal, horizon: int = 10):
    """System — edges, learner, gap statistics, data layer."""
    render_section_header(
        "Walk-Forward Edge — Both Engines",
        f"Did the price move the way each engine leaned over the next {horizon} sessions? The same "
        f"grading as on each engine's own page.",
        icon="trending", accent="accent",
    )
    _render_edges(st.session_state.get("edges") or {}, horizon)
    _render_call_record(st.session_state.get("edges") or {},
                        st.session_state.get("active_target", ""), horizon)

    _render_gap(st.session_state.get("edges") or {}, signal, horizon)

    # ═══════════════════════════════════════════════════════════════════════
    # 4. DATA LAYER HEALTH — cache hit rate + circuit breaker state per source
    # ═══════════════════════════════════════════════════════════════════════
    render_section_header(
        "Data Source",
        "How much this server answered from data it already held, and whether the source is answering.",
        icon="database",
        accent="cyan",
    )

    # ── Caches ────────────────────────────────────────────────────────────
    cache_cols = st.columns(len(all_caches()))
    for col, cache in zip(cache_cols, all_caches()):
        s = cache.stats()
        hit_pct = s["hit_rate"] * 100.0
        total = s["hits"] + s["misses"]
        last_fetch = s["last_fetch_time"]
        if last_fetch:
            mins = (time.time() - last_fetch) / 60.0
            sub = f"last fetched {mins:.0f} min ago"
        else:
            sub = "not fetched since the server started"
        with col:
            render_metric_card(
                f"{_CACHE_NAMES.get(s['namespace'], s['namespace'])} Reused",
                f"{hit_pct:.0f}%" if total else "—",
                sub,
                "neutral",       # a new server starts at 0%: that is not a fault
                tooltip=(
                    f"Answered from data already held: {s['hits']:,} of {total:,} requests since the server "
                    f"started. It is held for {_span(s['ttl_seconds'])}, and an older copy stood in when "
                    f"the source failed {s['stale_hits']:,} time{'s' if s['stale_hits'] != 1 else ''}."
                ),
            )

    # ── Circuit Breakers ──────────────────────────────────────────────────
    circ_cols = st.columns(len(all_circuits())) if len(all_circuits()) > 1 else [st.container()]    # a single column stops 1rem short of the edge
    for col, cb in zip(circ_cols, all_circuits()):
        st_dict = cb.get_state()
        state = st_dict["state"]
        if state == CircuitState.CLOSED.value:
            color_cls = "success"
            label_val = "Answering" if st_dict["success_count"] or st_dict["last_failure"] else "Ready"
        elif state == CircuitState.HALF_OPEN.value:
            color_cls = "warning"
            label_val = "Being tested"
        else:
            color_cls = "danger"
            label_val = "Paused"
        last_fail = st_dict["last_failure"]
        if last_fail:
            mins = (time.time() - last_fail) / 60.0
            sub = f"{st_dict['failure_count']} failed in a row · last failure {mins:.0f} min ago"
        else:
            sub = (f"{st_dict['success_count']:,} answered, none failed" if st_dict["success_count"]
                   else "not asked since the server started")
        with col:
            render_metric_card(
                "Yahoo Finance" if st_dict["name"] == "yfinance" else st_dict["name"],
                label_val,
                sub,
                color_cls,
                tooltip=(
                    f"After {st_dict['failure_threshold']} failures in a row Tattva stops asking for "
                    f"{_span(st_dict['recovery_timeout'])}, then tries once before going on."
                ),
            )

    _render_data_home(st.session_state.get("active_target", ""), signal)


def data_home_note(state: dict) -> str:
    """Where the panel and the ledger are kept, in one sentence or two. Pure."""
    import html as _html
    if not state.get("kept"):
        return ("Nothing is kept between restarts: a fresh server fetches all the market data again, and "
                "the Reads shown are not recorded. To keep both, name a private repository under "
                "[storage] in the app's secrets (the Guide says how).")
    where = _html.escape(f"{state['repo']}/{state['path']}")
    if state.get("error"):
        return (f"The data is kept in {where}, but the last exchange with it failed "
                f"({_html.escape(str(state['error']))}). This run used prices fetched live; nothing "
                f"is saved until the repository answers again.")
    kinds = state.get("kinds") or {}
    panel, reads = kinds.get("panel") or {}, kinds.get("reads") or {}
    n = int(panel.get("months") or 0)

    def _month(v) -> str:                     # the store names a month "2026-12"; the page, "Dec 2026"
        try:
            return pd.Period(str(v), freq="M").strftime("%b %Y")
        except (TypeError, ValueError):
            return str(v)
    first, last = _month(panel.get("first")), _month(panel.get("last"))
    span = first if first == last else f"{first} to {last}"
    held = (f"{n:,} month{'s' if n != 1 else ''} of market prices, {span}"
            if n else "no months of prices yet (the first save is on its way)")
    r = int(reads.get("rows") or 0)
    led = f"{r:,} Read{'s' if r != 1 else ''} in the ledger" if r else "no Reads in the ledger yet"
    saved = state.get("saved_at")
    when = ""
    if saved is not None:
        ist = pd.Timestamp(saved).tz_convert("Asia/Kolkata")
        when = f", last saved {ist:%d %b %H:%M} IST"
    return (f"The data is kept in {where}: {held}, and {led}{when}. A restart restores the prices from "
            f"there and fetches only the sessions since; a stored price is never overwritten.")


def live_record_rows(result: dict) -> pd.DataFrame:
    """The live-vs-backtest judgement as the System page's table."""
    from pipeline.livecheck import CLASS_NAMES
    rows = []
    for c, sides in result.items():
        for side, j in sides.items():
            rows.append({"Class": (lambda n: n[:1].upper() + n[1:])(CLASS_NAMES.get(c, c)), "Side": side.capitalize(), "Calls": j["n_calls"],
                         "Independent": j["n_independent"], "Right live %": j["live_hit"],
                         "Right in backtest %": j["backtest_hit"], "z": j["z"], "Live t": j.get("t_live"),
                         "Verdict": j["status"].capitalize()})
    return pd.DataFrame(rows)


def _render_live_record() -> None:
    """The closing run's matured calls against the backtest's record, by class and side."""
    from pipeline import livecheck
    try:
        result = livecheck.live_vs_backtest(data_store.archived("reads"), data_store.archived("panel"))
    except Exception as e:  # noqa: BLE001 - a report must not break the page
        usage.event("source", "failed", "live record", once=True, why=f"{type(e).__name__}: {e}")
        render_empty_state("The live record is not shown",
                           "The kept Reads could not be graded just now. Open this page again in a few minutes.",
                           eyebrow="System")
        return
    if not result:
        return
    from core.trust import load_record
    rec = load_record() or {}
    h, lag, disc = int(rec.get("horizon") or 10), int(rec.get("lag") or 0), float(rec.get("breadth_discount") or 1)
    foot = (f"Each closing Read of cheap or rich is graded as the backtest graded its calls: the move over {h} "
            f"sessions, entered {lag} session{'s' if lag != 1 else ''} after the Read and never at a close it was "
            f"issued after. Calls on adjacent sessions share most of their window, so a target counts one "
            f"independent call per {h}; z and the live t divide that count by at least {disc:g} again, because a "
            f"class's targets move together. A side is judged from {livecheck.MIN_INDEPENDENT} independent calls, "
            f"and is below when it was right less often than the backtest by {livecheck.EVIDENCE_T:g} standard "
            f"errors; a notice then says so. Too few calls for that are expected for years. The live t is what "
            f"the calls earned beyond holding their direction, over its standard error.")
    render_table_panel(live_record_rows(result), "system-live-record", "Live Calls Against The Backtest",
                       context=f"every ready-made target · closing Reads at least {h} sessions old", label_col="Class",
                       max_height=360, col_precision={"Independent": 1, "Right live %": 0, "Right in backtest %": 0,
                                                       "z": 1, "Live t": 2},
                       sign_color_cols={"z", "Live t"}, footer=foot)


def _render_data_home(target: str, signal: dict) -> None:
    """The archive's state, and the Reads the ledger holds for this target."""
    state = data_store.status()
    if not state.get("kept"):
        render_interpretation_card("Where the data is kept", data_home_note(state))
        return
    said = [data_home_note(state)]
    lag = ledger.closing_lag()
    if lag is not None:
        said.append(f"The nightly closing run's newest Read is for {lag['last']:%d %b %Y}"
                    + (", which is current." if lag["behind"] < ledger.CLOSING_LAG_WARN
                       else f", {lag['behind']} business days ago: it has stopped (see the notice above)."))
    else:
        said.append("No closing Read is kept yet; the first arrives after the next 04:01 IST run.")
    said += _kept_reads(target)
    render_interpretation_card("Where the data is kept", "<br><br>".join(said))
    _render_live_record()


def _kept_reads(target: str) -> list[str]:
    """What the ledger holds for this target, in a sentence or two."""
    kept = ledger.history(target)
    if kept.empty:
        return []
    n_close = int((kept["issued_by"] == "close").sum()) if "issued_by" in kept else 0
    return [f"{len(kept):,} Read{'s' if len(kept) != 1 else ''} kept for {html.escape(target)} since "
                f"{pd.Timestamp(kept['date'].min()):%d %b %Y}, {n_close:,} of them by the closing run. "
                f"That run reads every ready-made target once a session, after every market has closed "
                f"(04:01 IST), and its Read is never rewritten; a session it has not reached keeps the last "
                f"Read the app showed. Overview lists the newest under As Issued."]

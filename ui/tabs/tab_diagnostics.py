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

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ui.theme import (chart_layout, style_axes,
                      chart_color, grid_rgba)
from ui.components import (render_metric_card, render_section_header,
                           render_empty_state, render_chart_panel, render_table_panel,
                           render_note, edge_tier, edge_periods)
from core.config import UI_CHART_HEIGHT_MEDIUM
from data.cache import all_caches
from data.circuit_breaker import all_circuits, CircuitState
from data import store as data_store
from pipeline import ledger

#: The engines graded on the System page, in reading order: key in the
#: ``edges`` session dict → (display name, what is graded).
_EDGE_ROWS = (
    ("mula", "Mūla", "the valuation lean (−oscillator ÷ 2, capped at ±1)"),
    ("swayam", "Swayam", "net breadth (oversold − overbought)"),
)


def _render_edges(edges: dict, horizon: int) -> None:
    """Every engine's walk-forward edge, side by side, graded one way."""
    rows, bars = [], []
    for key, name, what in _EDGE_ROWS:
        e = (edges or {}).get(key) or {}
        ic = e.get("ic")
        tier, chip = edge_tier(ic, e.get("se"))
        pos, nb = edge_periods(e)
        rows.append({
            "Engine": name, "Graded": what,
            "IC": f"{ic:+.3f}" if ic is not None and np.isfinite(ic) else "—",
            "± SE": f"{e['se']:.3f}" if e.get("se") is not None and np.isfinite(e.get("se")) else "—",
            "Calls": int(e.get("n", 0) or 0),
            "Periods +": f"{pos}/{nb}" if nb else "—",
            "Read": chip,
        })
        for b in e.get("blocks") or []:
            if b.get("ic") is not None and np.isfinite(b.get("ic")):
                bars.append((name, f"{str(b.get('start'))[:7]}", b.get("ic")))
    if not any(r["IC"] != "—" for r in rows):
        render_empty_state(
            "Nothing graded yet",
            "The walk-forward edges need roughly a year of published history past each "
            "engine's warm-up before a non-overlapping read exists.",
            eyebrow="System",
        )
        return
    render_table_panel(pd.DataFrame(rows), "system-edges", units=f"non-overlapping {horizon}d IC", windowed=False,
                       label_col="Engine", max_height=200)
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
    render_note("Read is the IC against its own standard error: a measured edge needs two of "
                "them. A durable edge is also positive in most periods, not large in one.")


def _render_call_record(edges: dict, target: str, horizon: int) -> None:
    """The call as issued: this target, and its asset class pooled."""
    from core.trust import LICENCE_T, class_record, clears, licence, live_confirmation
    render_section_header(
        "The Call's Record",
        f"Claims as they are issued — entered at the next close, held {horizon} sessions — "
        f"against what the same direction earned on any day. The class row is what licenses "
        f"a call; one target's own rows cannot.",
        icon="target", accent="accent",
    )
    own, cls = edges.get("call") or {}, class_record(target) or {}
    rows = []
    for scope, rec in (("This target", own), (f"Asset class ({cls.get('asset_class', '—')})", cls)):
        for side, name in (("long", "Buy claims"), ("short", "Sell claims")):
            r = (rec or {}).get(side) or {}
            if not r.get("n_claims"):
                continue
            rows.append({
                "Scope": scope, "Side": name, "Claims": int(r["n_claims"]),
                "Hit %": r.get("hit"), "Any-day %": r.get("base"),
                "Excess bps": r.get("excess_bps"), "t": r.get("t"),
                "t (dates)": r.get("t_dates") if scope != "This target" else None,
                "Licensed": ({"licensed": "yes", "pending": "live pending", "no": "no"}[
                    licence(r, live_confirmation(target, side) if clears(r) else None)]
                    if scope != "This target" else "—"),
            })
    if not rows:
        render_empty_state("No graded claims yet",
                           "A claim is graded once its holding window has closed.", eyebrow="System")
        return
    render_table_panel(pd.DataFrame(rows), "system-call-record", windowed=False, label_col="Scope",
                       units="as issued, in excess of always holding the direction", max_height=220,
                       col_precision={"Hit %": 1, "Any-day %": 1, "Excess bps": 0, "t": 2, "t (dates)": 2,
                                      "Claims": 0})
    render_note(f"A side's backtest clears when the smaller of its two t's is at least {LICENCE_T:g} and "
                "its hit rate beats the any-day base. t counts one independent claim per horizon per "
                "target, halved because a class's targets move together; t (dates) measures that "
                f"dependence instead. {LICENCE_T:g}, not 2, because ten sides are tested at once: it keeps "
                "the chance that any side clears on noise near 5%. A side that clears becomes a licence "
                "only once the closing run's own Reads of it (the live record below) have ten "
                "independent calls and a live t of at least 1 in the backtest's units (core/trust.py). "
                "The class record is "
                "regenerated by studies/pooled_record.py.")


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
        "How the Gap Has Closed",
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
    if rows:
        render_table_panel(pd.DataFrame(rows), "system-gap-closure", windowed=False, label_col="Claims",
                           units=f"over the next {horizon} sessions", max_height=200,
                           col_precision={"Narrowed %": 0, "Gap closed %": 0, "Price share %": 0,
                                          "Sessions": 0})
    else:
        render_note("No claim on this target has completed its holding window yet.")
    hl = signal.get("ou_half_life")
    hist = (edges.get("read") or {}).get("history") or {}
    bits = []
    if hl is not None and np.isfinite(hl):
        bits.append(f"The gap's own half-life is {float(hl):.0f} sessions (full-history OU fit) — its "
                    f"persistence however it closes.")
    if hist.get("typical") is not None and np.isfinite(hist.get("typical")):
        bits.append(f"A run of one valuation word typically lasts {float(hist['typical']):.0f} sessions.")
    bits.append("Price share: 100% = price did all the closing; 0% = fair value did; below 0 = "
                "price moved further away while fair value closed the gap.")
    render_note(" ".join(bits))


def render_diagnostics_tab(engine, signal, horizon: int = 10):
    """System — edges, learner, gap statistics, data layer."""
    render_section_header(
        "Walk-Forward Edge — Every Engine",
        f"Each engine's lean against the {horizon}-day forward return, on non-overlapping "
        f"windows: the same grading every engine page shows for itself.",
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
        "Data Layer Health",
        "Two-tier cache statistics and circuit-breaker state for each external service.",
        icon="database",
        accent="cyan",
    )

    # ── Caches ────────────────────────────────────────────────────────────
    cache_cols = st.columns(len(all_caches()))
    for col, cache in zip(cache_cols, all_caches()):
        s = cache.stats()
        hit_pct = s["hit_rate"] * 100.0
        total = s["hits"] + s["misses"]
        # Color: green ≥70% hit rate, amber 30-70%, rose <30% (or no data)
        if total == 0:
            color_cls = "neutral"
        elif hit_pct >= 70:
            color_cls = "success"
        elif hit_pct >= 30:
            color_cls = "warning"
        else:
            color_cls = "danger"
        last_fetch = s["last_fetch_time"]
        if last_fetch:
            mins = (pd.Timestamp.now().timestamp() - last_fetch) / 60.0
            sub = f"{s['disk_entries']} disk · last fetch {mins:.0f}m ago"
        else:
            sub = f"{s['disk_entries']} disk · no fetch this run"
        with col:
            render_metric_card(
                f"CACHE · {s['namespace'].upper()}",
                f"{hit_pct:.0f}%" if total else "—",
                sub,
                color_cls,
                tooltip=(
                    f"{s['hits']} hits / {s['misses']} misses · "
                    f"{s['stale_hits']} stale-fallback · "
                    f"{s['writes']} writes · TTL {s['ttl_seconds']}s · version {s['version']}"
                ),
            )

    # ── Circuit Breakers ──────────────────────────────────────────────────
    circ_cols = st.columns(len(all_circuits()))
    for col, cb in zip(circ_cols, all_circuits()):
        st_dict = cb.get_state()
        state = st_dict["state"]
        if state == CircuitState.CLOSED.value:
            color_cls = "success"
            label_val = "CLOSED"
        elif state == CircuitState.HALF_OPEN.value:
            color_cls = "warning"
            label_val = "HALF-OPEN"
        else:
            color_cls = "danger"
            label_val = "OPEN"
        last_fail = st_dict["last_failure"]
        if last_fail:
            mins = (pd.Timestamp.now().timestamp() - last_fail) / 60.0
            sub = f"{st_dict['failure_count']} fails · last {mins:.0f}m ago"
        else:
            sub = f"{st_dict['success_count']} successful calls"
        with col:
            render_metric_card(
                f"CIRCUIT · {st_dict['name'].upper()}",
                label_val,
                sub,
                color_cls,
                tooltip=(
                    f"Threshold: {st_dict['failure_threshold']} failures · "
                    f"Recovery: {st_dict['recovery_timeout']:.0f}s · "
                    f"OPEN blocks calls; HALF-OPEN allows 1 test call after recovery timeout."
                ),
            )

    _render_data_home(st.session_state.get("active_target", ""), signal)


def data_home_note(state: dict) -> str:
    """Where the panel and the ledger are kept, in one sentence or two. Pure."""
    import html as _html
    if not state.get("kept"):
        return ("Nothing is kept between restarts: a fresh server fetches the whole panel from the "
                "source again, and the Reads shown are not recorded. Name a private repository under "
                "[storage] in the app's secrets to keep the panel's settled prints and a ledger of "
                "every Read there.")
    where = _html.escape(f"{state['repo']}/{state['path']}")
    if state.get("error"):
        return (f"The data is kept in {where}, but the last exchange with it failed "
                f"({_html.escape(str(state['error']))}). This run used the live pull; nothing is "
                f"saved until the repository answers again.")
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
    held = (f"{n:,} month{'s' if n != 1 else ''} of the panel, {span}"
            if n else "no panel months yet (the first save is on its way)")
    r = int(reads.get("rows") or 0)
    led = f"{r:,} Read{'s' if r != 1 else ''} in the ledger" if r else "no Reads in the ledger yet"
    saved = state.get("saved_at")
    when = ""
    if saved is not None:
        ist = pd.Timestamp(saved).tz_convert("Asia/Kolkata")
        when = f", last saved {ist:%d %b %H:%M} IST"
    return (f"The data is kept in {where}: {held}, and {led}{when}. A restart restores the panel from "
            f"there and fetches live only the sessions since; a stored print is never overwritten.")


def live_record_rows(result: dict) -> pd.DataFrame:
    """The live-vs-backtest judgement as the System page's table."""
    from pipeline.livecheck import CLASS_NAMES
    rows = []
    for c, sides in result.items():
        for side, j in sides.items():
            rows.append({"Class": CLASS_NAMES.get(c, c), "Side": side, "Calls": j["n_calls"],
                         "Independent": j["n_effective"], "Live %": j["live_hit"],
                         "Backtest %": j["backtest_hit"], "z": j["z"], "Live t": j.get("t_live"),
                         "Status": j["status"]})
    return pd.DataFrame(rows)


def _render_live_record() -> None:
    """The closing run's matured calls against the backtest's record, by class and side."""
    from pipeline import livecheck
    try:
        result = livecheck.live_vs_backtest(data_store.archived("reads"), data_store.archived("panel"))
    except Exception as e:  # noqa: BLE001 - a report must not break the page
        render_note(f"Live record against the backtest: not measured ({type(e).__name__}).")
        return
    if not result:
        return
    render_table_panel(live_record_rows(result), "system-live-record", "Live Calls Against The Backtest",
                       units="closing Reads whose horizon has passed", windowed=False, label_col="Class",
                       max_height=360, col_precision={"Independent": 1, "Live %": 0, "Backtest %": 0, "z": 1,
                                                       "Live t": 2},
                       sign_color_cols={"z", "Live t"})
    from core.trust import load_record
    rec = load_record() or {}
    h, lag, disc = int(rec.get("horizon") or 10), int(rec.get("lag") or 0), float(rec.get("breadth_discount") or 1)
    render_note(f"Each closing Read of CHEAP or RICH is graded the way the backtest graded its calls: the "
                f"move over {h} sessions entered {lag} session{'s' if lag != 1 else ''} after the Read (and "
                f"never at a close the Read was issued after), on the target's final prints. Calls on "
                f"adjacent sessions share most of their window, so a "
                f"target counts one independent call per horizon, and a class's count is divided by "
                f"{disc:g} because its targets move together. "
                f"A side is judged once it has {livecheck.MIN_INDEPENDENT} independent calls, and is below "
                f"when its live hit rate is at least {livecheck.EVIDENCE_T:g} standard errors under the "
                f"backtest's; the app then says so in the notice rail. That watch has little power for "
                f"years. Live t is the calls' move in excess of holding their direction through the live "
                f"window, in the backtest's units: a side whose backtest clears is licensed only once it "
                f"has {livecheck.MIN_INDEPENDENT} independent calls and a live t of at least "
                f"{livecheck.CONFIRM_T:g}.")


def _render_data_home(target: str, signal: dict) -> None:
    """The archive's state, and the Reads the ledger holds for this target."""
    state = data_store.status()
    render_note(data_home_note(state))
    if not state.get("kept"):
        return
    lag = ledger.closing_lag()
    if lag is not None:
        render_note(f"Closing run: newest closing Read for {lag['last']:%d %b %Y}"
                    + (" (current)." if lag["behind"] < ledger.CLOSING_LAG_WARN
                       else f", {lag['behind']} business days ago: it has stopped (see the notice above)."))
    else:
        render_note("Closing run: no closing Read kept yet; the first arrives after the next 04:01 IST run.")
    _render_live_record()
    kept = ledger.history(target)
    if kept.empty:
        return
    shown = ledger.graded(kept.tail(15)).iloc[::-1]
    now_px = (signal or {}).get("actual")
    rows = []
    for _, r in shown.iterrows():
        px, fin = r.get("price"), r.get("final")
        base = fin if (fin is not None and np.isfinite(fin)) else px
        since = (float(now_px) / float(base) - 1.0) * 100.0 if (now_px and base and np.isfinite(base)) else np.nan
        issued = pd.Timestamp(r["issued_at"]).tz_convert("Asia/Kolkata")
        hit = r.get("hit")
        rows.append({"Session": pd.Timestamp(r["date"]).strftime("%d %b %Y"),
                     "Read": r.get("signal") or "", "State": r.get("state") or "",
                     "Oscillator": r.get("fvo"), "Price": px, "Final": fin, "Since %": since,
                     "After %": r.get("after_pct"),
                     "Right": "" if hit is None else ("yes" if hit else "no"),
                     "Licensed": "yes" if bool(r.get("licensed")) else "",
                     "By": "closing run" if r.get("issued_by") == "close" else "app",
                     "Version": r.get("version") or "", "Issued": f"{issued:%d %b %H:%M} IST"})
    render_table_panel(pd.DataFrame(rows), "system-ledger", "The Read, As It Was Shown",
                       units="kept in the ledger, newest first", windowed=False, label_col="Session",
                       max_height=360, col_precision={"Oscillator": 2, "Price": 2, "Final": 2,
                                                       "Since %": 1, "After %": 1},
                       sign_color_cols={"Oscillator", "Since %", "After %"})
    n_close = int((kept["issued_by"] == "close").sum()) if "issued_by" in kept else 0
    render_note(f"{len(kept):,} Read{'s' if len(kept) != 1 else ''} kept for {target} since "
                f"{pd.Timestamp(kept['date'].min()):%d %b %Y}, {n_close:,} of them by the closing run. "
                f"The closing run reads every catalogue target once a session, after every market has "
                f"closed (04:01 IST), and its Read is the session's record; a session it has not reached "
                f"keeps the last Read the app showed. Written when issued and never rebuilt: unlike the "
                f"record above, the ledger does not change when the engines do. Price is what the Read "
                f"saw; Final is the source's final print for that session, and Since % and After % "
                f"(the move over the Read's horizon, blank until it has passed) are measured from it, "
                f"so a Read is judged on what was known then and on what really happened.")

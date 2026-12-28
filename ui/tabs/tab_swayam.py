"""
Tattva — Swayam tab: what the instrument's own price says about itself.
तत्त्व (Tattva) — "Principle / Essence"

UI — the Swayam view bank: MSF + MMR + regime, read across timescales,
information sets and mechanisms on the target's OWN price.

Reading order — the house convention every analysis tab follows:

  1 ANSWER    what does Swayam say?              Net breadth · effective views · edge
  2 ANCHOR    how has that moved?                Breadth over time
  3 TRUST     has it been worth anything?        Walk-forward edge · view weights
  4 STATE     the regime underneath it           HMM state probabilities · average signal
  5 DETAIL    the evidence behind it             Per-view drill-down

The unit everywhere is a VIEW — one timescale × information-set × mechanism
read of a single price series — never an instrument, a constituent or a
stock. Fifteen views of one price are more correlated than fifteen
instruments would be, which is why the effective view count sits in the
answer row: it is how much independent evidence the breadth number carries.

Sign convention, as everywhere in Tattva (core/semantics.py): the oscillator
reads positive when the views see the instrument stretched UP; the call that
implies is contrarian, so OVERSOLD views are bullish and net breadth is
reported bullish-positive (oversold share minus overbought share).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from analytics.adaptive import tier_now
from ui.theme import (chart_layout, style_axes,
                      chart_color, chart_rgba, grid_rgba)
from ui.components import (EDGE_TONE, IC_HELP, edge_tier, panel_context as _here, render_kpi_strip, render_section_header, render_empty_state,
                           render_chart_panel, render_table_panel, render_edge_panel,
                           window_cutoff)
from core.config import (
    get_instrument_config, InstrumentConfig,
    UI_CHART_HEIGHT_MEDIUM,
    UI_CHART_HEIGHT_LARGE,
)

# ── Tooltip definitions ────────────────────────────────────────────────────
TOOLTIPS = {
    "net_breadth": (
        "Share of Swayam's views that read the price oversold, less the share that read it "
        "overbought, each view counted by its weight. Positive = the price looks depressed; "
        "negative = stretched up. It is built from the target's own recent moves and largely "
        "mirrors them: r is its correlation with the last five sessions' return."
    ),
    "oversold_pct": (
        "Share of the views whose signal is in its oversold zone, each counted by its weight."
    ),
    "overbought_pct": (
        "Share of the views whose signal is in its overbought zone, each counted by its weight."
    ),
    "avg_signal": (
        "The views' signals averaged by weight, from −10 (stretched down) to +10 (stretched up). "
        "The mark is the size it has stayed under on 75% of this instrument's past sessions."
    ),
    "n_eff": (
        "How many independent opinions the views are worth, from how closely they move together "
        "over the full history. Views of one price are never as many opinions as there are views."
    ),
}


#: The drill-down's columns as the page names them.
VIEW_COLUMNS = {"MSF_Osc": "Strength", "MMR_Osc": "Distance from drivers", "Unified_Osc": "Signal",
                "Condition": "Zone", "Vol_Regime": "Volatility", "Change_Point": "Break"}


#: A regime as the chart above the table names it: how the view is stretched, never a call.
REGIME_WORDS = {"BULL": "Stretched up", "BEAR": "Stretched down", "WEAK_BULL": "Mildly up",
                "WEAK_BEAR": "Mildly down", "TRANSITION": "Changing", "NEUTRAL": "Neutral"}


def _view_order(names) -> list[str]:
    """By the sessions a view looks back over (L8 before L14), then by name."""
    def back(k: str) -> int:
        n = k[1:].split("·")[0]
        return int(n) if n.isdigit() else 0
    return sorted(names, key=lambda k: (back(k), k))


def _avg_tier(full: pd.DataFrame) -> float:
    """The Avg_Signal display cut-point — causal p75 of the instrument's own history.

    One rule for one reading: the Convergence page colours the same series
    with the same tier, so the two pages cannot call one value bullish and
    neutral at once (the Swayam page used to hard-code ±2).
    """
    try:
        prior = get_instrument_config(st.session_state.get("active_target", "")).ui_swayam_avg_threshold
    except KeyError:
        prior = InstrumentConfig().ui_swayam_avg_threshold
    if full is None or "Avg_Signal" not in getattr(full, "columns", ()):
        return float(prior)
    return tier_now(pd.to_numeric(full["Avg_Signal"], errors="coerce").to_numpy(dtype=float),
                    float(prior), q=0.75)


# ═══════════════════════════════════════════════════════════════════════
#  CHART BUILDERS
# ═══════════════════════════════════════════════════════════════════════

def _render_breadth_chart(df_n, dates):
    """Net breadth (top) over the oversold / overbought split it is made of."""
    os_ = df_n["Oversold_Pct"].to_numpy(dtype=float)
    ob_ = df_n["Overbought_Pct"].to_numpy(dtype=float)
    net = os_ - ob_
    fig = make_subplots(rows=2, cols=1, row_heights=[0.45, 0.55], shared_xaxes=True,
                        vertical_spacing=0.07)
    fig.add_trace(go.Scatter(x=dates, y=np.clip(net, 0, None), fill="tozeroy",
                             fillcolor=chart_rgba("emerald", 0.12), line=dict(width=0),
                             showlegend=False, hoverinfo="skip"), row=1, col=1)
    fig.add_trace(go.Scatter(x=dates, y=np.clip(net, None, 0), fill="tozeroy",
                             fillcolor=chart_rgba("rose", 0.12), line=dict(width=0),
                             showlegend=False, hoverinfo="skip"), row=1, col=1)
    fig.add_trace(go.Scatter(x=dates, y=net, mode="lines", name="Net breadth",
                             line=dict(color=chart_color("cyan"), width=1.4),
                             hovertemplate="%{y:+.0f} points<extra>Net breadth</extra>"), row=1, col=1)
    fig.add_hline(y=0, line_color=grid_rgba(0.10), line_width=0.6, row=1, col=1)
    fig.add_trace(go.Scatter(x=dates, y=os_, mode="lines", name="Views oversold",
                             fill="tozeroy", fillcolor=chart_rgba("emerald", 0.12),
                             line=dict(color=chart_color("emerald"), width=1.2)), row=2, col=1)
    fig.add_trace(go.Scatter(x=dates, y=ob_, mode="lines", name="Views overbought",
                             fill="tozeroy", fillcolor=chart_rgba("rose", 0.12),
                             line=dict(color=chart_color("rose"), width=1.2)), row=2, col=1)
    fig.update_layout(**chart_layout(height=UI_CHART_HEIGHT_LARGE + 40))
    style_axes(fig, y_title="Net (points)", y_range=[-100, 100], row=1, col=1)
    style_axes(fig, y_title="% of views", y_range=[0, 100], row=2, col=1)
    render_chart_panel(fig, "swayam_breadth", units="% of views, by weight", window=True)


def _render_view_weights(weights: dict | None, n_eff: float | None):
    """Which views the breadth number is actually listening to, today."""
    if not weights:
        render_empty_state(
            "No view weights yet",
            "No view could be weighted on this run, so every view counts equally.",
            eyebrow="Swayam",
        )
        return
    keys = _view_order(weights)
    vals = [float(weights[k]) for k in keys]
    fig = go.Figure(go.Bar(
        x=keys, y=vals,
        marker=dict(color=[chart_color("cyan") if v >= 1.0 else chart_rgba("cyan", 0.45) for v in vals]),
        hovertemplate="%{x}: %{y:.2f}× equal weight<extra></extra>",
    ))
    fig.add_hline(y=1.0, line_dash="dot", line_color=grid_rgba(0.25), line_width=0.6)
    fig.update_layout(**chart_layout(height=UI_CHART_HEIGHT_MEDIUM - 60, show_legend=False))
    style_axes(fig, y_title="× equal weight")
    fig.update_xaxes(tickmode="array", tickvals=keys, ticktext=[k.replace("·", "<br>") for k in keys])
    render_chart_panel(
        fig, "swayam_view_weights", context=_here("latest session · weight of each view"),
        footer=("Dotted line = equal weight. The number after L: sessions looked back over. FULL: price and the "
                "markets that drive it. PRICE: price alone. MOM, STRUCT, FLOW: momentum, trend structure "
                "or volume alone."),
    )


def _render_regime_chart(df_n, dates):
    """HMM state probabilities, named for what the states are.

    Each view's HMM has a high-oscillator state and a low-oscillator state.
    They used to be labelled Bull and Bear, which reads as a call — and under
    Tattva's contrarian read the "bull" state (views persistently stretched
    UP) is the bearish one. Named for what they measure instead.
    """
    fig = go.Figure()
    if "avg_hmm_bull" in df_n.columns:
        fig.add_trace(go.Scatter(x=dates, y=df_n["avg_hmm_bull"].values, mode="lines",
                                 name="P(stretched up)", line=dict(color=chart_color("rose"), width=1.4),
                                 fill="tozeroy", fillcolor=chart_rgba("rose", 0.08)))
    if "avg_hmm_bear" in df_n.columns:
        fig.add_trace(go.Scatter(x=dates, y=df_n["avg_hmm_bear"].values, mode="lines",
                                 name="P(stretched down)", line=dict(color=chart_color("emerald"), width=1.4),
                                 fill="tozeroy", fillcolor=chart_rgba("emerald", 0.08)))
    if {"avg_hmm_bull", "avg_hmm_bear"} <= set(df_n.columns):
        fig.add_trace(go.Scatter(x=dates, y=1.0 - df_n["avg_hmm_bull"].values - df_n["avg_hmm_bear"].values,
                                 mode="lines", name="P(neutral)",
                                 line=dict(color=chart_rgba("slate", 0.5), width=1, dash="dot")))
    fig.add_hline(y=0.5, line_dash="dot", line_color=grid_rgba(0.08), line_width=0.5)
    fig.update_layout(**chart_layout(height=300))
    style_axes(fig, y_title="Probability", y_range=[0, 1])
    render_chart_panel(fig, "swayam_hmm_regime", units="probability")


def _render_avg_signal_chart(df_n, dates, tier):
    """The views' average oscillator, against this instrument's own p75."""
    v = df_n["Avg_Signal"].to_numpy(dtype=float)
    colors = [chart_color("emerald") if x < -tier else chart_color("rose") if x > tier
              else chart_rgba("slate", 0.6) for x in v]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=dates, y=np.clip(v, 0, None), fill="tozeroy",
                             fillcolor=chart_rgba("rose", 0.05), line=dict(width=0),
                             showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=dates, y=np.clip(v, None, 0), fill="tozeroy",
                             fillcolor=chart_rgba("emerald", 0.05), line=dict(width=0),
                             showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=dates, y=v, mode="lines+markers", name="Average signal",
                             line=dict(color=chart_color("cyan"), width=1.3),
                             marker=dict(size=3, color=colors)))
    for y, nm in ((tier, "rose"), (-tier, "emerald")):
        fig.add_hline(y=y, line_color=chart_rgba(nm, 0.25), line_width=0.5, line_dash="dot")
    fig.add_hline(y=0, line_color=grid_rgba(0.06), line_width=0.5)
    fig.update_layout(**chart_layout(height=UI_CHART_HEIGHT_MEDIUM, show_legend=False))
    style_axes(fig, y_title="Average signal")
    render_chart_panel(fig, "swayam_avg_signal", units=f"signal, −10 to +10 · marked past ±{tier:.2f}")


def _render_individual_views(swayam_view_dfs):
    """Per-view oscillators and regime, in member-bank order."""
    if not swayam_view_dfs:
        return
    keys = _view_order(swayam_view_dfs)
    with st.container(key="filterbar"):
        sym = st.selectbox("View", keys, key="swayam_sym_select",
                           help="One way of reading the price. The number after L is the sessions it looks back over; "
                                "FULL, PRICE, MOM, STRUCT and FLOW are what it reads, as under the weights above.")
    if sym and sym in swayam_view_dfs:
        cdf = swayam_view_dfs[sym].iloc[-60:].iloc[::-1].copy()      # newest first, like every table of sessions
        if isinstance(cdf.columns, pd.MultiIndex):
            cdf.columns = [c[0] for c in cdf.columns]
        cols_show = [c for c in ["Close", "MSF_Osc", "MMR_Osc", "Unified_Osc", "Condition",
                                 "Regime", "Vol_Regime", "Change_Point", "Confidence"]
                     if c in cdf.columns]
        if "Change_Point" in cdf.columns:
            cdf["Change_Point"] = np.where(cdf["Change_Point"].fillna(False).astype(bool), "yes", "no")
        shown = cdf[cols_show] if cols_show else cdf
        if "Regime" in shown:
            shown = shown.assign(Regime=shown["Regime"].astype(str).map(lambda r: REGIME_WORDS.get(r, r)))
        for c in ("Vol_Regime", "Condition"):
            if c in shown:
                shown = shown.assign(**{c: shown[c].astype(str).str.replace("_", " ").str.capitalize()})
        # Readings, not outcomes: positive is stretched up, so no green and red by sign.
        render_table_panel(
            shown.rename(columns=VIEW_COLUMNS), "swayam-view-drilldown",
            context=_here(f"{sym} · last {len(shown)} sessions"), index_label="Date", max_rows=60, max_height=520,
            footer="Signals run from −10 (stretched down) to +10 (stretched up). The signal joins two readings: "
                   "strength, from momentum, trend and volume, and distance from what the markets that drive "
                   "the price would explain.",
        )


# ═══════════════════════════════════════════════════════════════════════
#  MAIN RENDER FUNCTION
# ═══════════════════════════════════════════════════════════════════════

def render_swayam_tab(selected_tf: str | None = None, edge: dict | None = None,
                      horizon: int = 10, profile: dict | None = None) -> None:
    """Swayam tab — self-referential breadth, its record, and its views."""
    swayam_daily = st.session_state.get("swayam_daily")
    swayam_view_dfs = st.session_state.get("swayam_view_dfs", {}) or {}
    if swayam_daily is None or swayam_daily.empty:
        render_empty_state(
            "No Swayam breadth for this target",
            "Swayam reads the target's own daily prices and volumes, and the source returned none for this run.",
            eyebrow="Swayam",
        )
        return

    full = swayam_daily[~swayam_daily.index.duplicated(keep="last")].copy()
    for col, default in (("Oversold_Pct", 0.0), ("Overbought_Pct", 0.0), ("Avg_Signal", 0.0)):
        if col not in full.columns:
            full[col] = default
    df_n = full
    _cut = window_cutoff(pd.to_datetime(full.index).max(), selected_tf)
    if _cut is not None:
        df_n = full[pd.to_datetime(full.index) >= _cut]
    dates = list(df_n.index)

    last = full.iloc[-1]
    os_, ob_ = float(last["Oversold_Pct"]), float(last["Overbought_Pct"])
    net = os_ - ob_
    avg = float(last["Avg_Signal"])
    tier = _avg_tier(full)
    n_views = len(swayam_view_dfs) or int(last.get("Total_Analyzed", 0) or 0)
    n_eff = st.session_state.get("swayam_n_eff")
    ic = (edge or {}).get("ic")

    stance = ("depressed — its own views lean oversold" if net > 10 else
              "stretched up — its own views lean overbought" if net < -10 else
              "balanced — its own views are split" if max(os_, ob_) > 10 else
              "ordinary — few of its views read it either way")
    if abs(net) > 10 and max(os_, ob_) < 50:
        stance = (f"only mildly {'depressed' if net > 0 else 'stretched up'} — "
                  f"{100 - os_ - ob_:.0f}% of the views read it neither way")
    render_section_header(
        "Swayam — The Instrument's Own Read",
        f"Net breadth {net:+.0f} points: by weight, {os_:.0f}% of {n_views} views read the price "
        f"oversold and {ob_:.0f}% overbought, so it looks {stance}.",
        icon="activity", accent="cyan",
    )
    try:
        _c5 = float((profile or {}).get("corr_m5"))
        _c5 = _c5 if np.isfinite(_c5) else None
    except (TypeError, ValueError):
        _c5 = None
    render_kpi_strip([
        {"label": "Net Breadth", "value": f"{net:+.0f} points",
         "subtext": (f"oversold − overbought · r {_c5:+.2f} with the 5-session return"
                     if _c5 is not None else "oversold − overbought"),
         # A reading of the target's own recent moves, not a call: neutral.
         "color_class": "neutral",
         "tooltip": TOOLTIPS["net_breadth"]},
        {"label": "Views Oversold", "value": f"{os_:.0f}%", "subtext": f"of {n_views} views, by weight",
         "color_class": "neutral", "tooltip": TOOLTIPS["oversold_pct"]},
        {"label": "Views Overbought", "value": f"{ob_:.0f}%", "subtext": f"of {n_views} views, by weight",
         "color_class": "neutral", "tooltip": TOOLTIPS["overbought_pct"]},
        {"label": "Average Signal", "value": f"{avg:+.2f}",
         "subtext": f"marked past ±{tier:.2f}",
         "color_class": "neutral",
         "tooltip": TOOLTIPS["avg_signal"]},
        {"label": "Effective Views", "value": f"≈{n_eff:.1f}" if n_eff else "—",
         "subtext": f"independent, out of {n_views}", "color_class": "info",
         "tooltip": TOOLTIPS["n_eff"]},
        {"label": "Walk-Forward IC", "value": f"{ic:+.3f}" if ic is not None else "—",
         "subtext": (f"net breadth over {horizon} sessions · {edge_tier(ic, (edge or {}).get('se'))[1].lower()}"
                     if ic is not None else "not yet graded"),
         "color_class": EDGE_TONE.get(edge_tier(ic, (edge or {}).get("se"))[0], "neutral"),
         "tooltip": IC_HELP},
    ], max_cols=6, key="swayam-read")

    render_section_header(
        "Breadth Over Time",
        "Top: net breadth, above zero when the price looks depressed. Bottom: the shares of views "
        "oversold and overbought it is made of.",
        icon="layers", accent="cyan",
    )
    _render_breadth_chart(df_n, dates)

    render_section_header(
        "Walk-Forward Edge",
        f"When Swayam's net breadth leaned one way, did the instrument move that way over the "
        f"next {horizon} sessions? Graded exactly as Mūla's lean is.",
        icon="trending", accent="cyan",
    )
    render_edge_panel(edge, "swayam", what="Swayam's net breadth")

    render_section_header(
        "Which Views Carry Weight",
        "Each view is weighted by how well its own past readings did, and then moved halfway back "
        "to an equal weight, because past skill has lasted only weakly.",
        icon="bar-chart", accent="cyan",
    )
    _render_view_weights(st.session_state.get("swayam_view_weights"), n_eff)

    render_section_header(
        "Regime",
        "How likely the views, on average, find a lasting stretch up, a lasting stretch down, or "
        "neither (a hidden Markov model on each). It follows the past month's move and has no "
        "record of what came next.",
        icon="eye", accent="cyan",
    )
    _render_regime_chart(df_n, dates)

    render_section_header(
        "Average Signal",
        "The views' signals averaged by weight. Past the dotted lines it is stronger than on 75% of "
        "this instrument's past sessions; near zero the views are mild or cancel out.",
        icon="activity", accent="cyan",
    )
    _render_avg_signal_chart(df_n, dates, tier)

    render_section_header(
        "Individual Views",
        "One view at a time, session by session: the readings the breadth is counted from.",
        icon="database",
    )
    _render_individual_views(swayam_view_dfs)

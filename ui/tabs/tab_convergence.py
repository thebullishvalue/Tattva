"""
Tattva — Convergence tab: where the two engines agree, and where they do not.

Evidence about the call, not a second call. This page used to open with a
card titled "TATTVA CONVICTION" — the 50/50 consensus with BUY/SELL words of
its own — which could, and did, contradict the Overview's verdict while
wearing the product's name. The verdict lives on Overview; here every number
is a reading of how far Mūla and Swayam concur, in lean words (bullish /
bearish), never in action words.

Reading order — the house convention every analysis tab follows:

  1 ANSWER    do they agree, and which way?      Agreement (and its stand-in) · consensus · leans
  2 ANCHOR    how has that moved?                The consensus and its two inputs
  3 SHAPE     how do the leans relate?           Lean against lean
  4 DETAIL    where they disagreed               Recent divergences

What it is worth (audit, Dec 2026, 25 catalogue targets with both engines):
the consensus's forward IC is +0.004 (median), and the engines' agreement
(66%) is matched by a stand-in that replaces Swayam with minus the sign of
the 5-session return (65%) — both engines read recent price. So agreement is
shown beside that stand-in, nothing here is coloured as good or bad, and the
divergence count no longer appears on the Overview as a "risk": claims after
a divergence did no worse than the rest.

Sign convention (core/semantics.py): every series here is a READING —
negative = stretched down (cheap / oversold), which the call reads as bullish.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from analytics.adaptive import tier_now
from core.config import DIV_LOOKBACK, UI_CHART_HEIGHT_STACKED, UI_CHART_HEIGHT_MEDIUM
from core.config import get_instrument_config, InstrumentConfig
from core.semantics import CLAIM_SIGMA, valuation_state
from convergence.normalization import consensus_series
from ui.theme import chart_layout, style_axes, chart_color, chart_rgba, grid_rgba, panel_bg
from ui.components import (render_kpi_strip, render_section_header, render_empty_state,
                           render_info_box, render_chart_panel, render_table_panel,
                           render_note)

#: Sessions the agreement share is taken over.
AGREE_WINDOW = 60

TOOLTIPS = {
    "agreement": (
        "Of the recent sessions on which BOTH engines leaned — Mūla past its claim "
        "threshold, Swayam's net breadth past ±10 points on a session it observed — the "
        "share on which they leaned the same way. Read it against the stand-in: the same "
        "agreement with Swayam replaced by minus the sign of the 5-session return. Swayam "
        "matches that stand-in on most sessions, so agreement mostly says how recent price "
        "moves line up with the gap — a description, not a confirmation."
    ),
    "consensus": (
        "The average of the two engines' readings, each scaled by its own history without "
        "re-centring, so zero still means 'no reading': Mūla's oscillator and Swayam's "
        "average signal. Negative = both lean stretched down (bullish under the contrarian "
        "read). Classified at this instrument's own p90 / p75."
    ),
}


def _window_index(ts_filtered) -> pd.Timestamp | None:
    """First date of the active chart window (None = all)."""
    if ts_filtered is None or ts_filtered.empty or "Date" not in ts_filtered.columns:
        return None
    first = pd.to_datetime(ts_filtered["Date"], errors="coerce").min()
    return first.normalize() if pd.notna(first) else None


def _marker_style(values, strong, moderate):
    """Colour carries direction, size carries tier — from each date's own tier."""
    colors, sizes = [], []
    for v, s, m in zip(values, strong, moderate):
        if not np.isfinite(v):
            colors.append(chart_rgba("slate", 0.4)); sizes.append(3)
        elif v <= -s:
            colors.append(chart_color("emerald")); sizes.append(8)
        elif v <= -m:
            colors.append(chart_rgba("emerald", 0.9)); sizes.append(6)
        elif v >= s:
            colors.append(chart_color("rose")); sizes.append(8)
        elif v >= m:
            colors.append(chart_rgba("rose", 0.9)); sizes.append(6)
        else:
            colors.append(chart_rgba("slate", 0.5)); sizes.append(4)
    return dict(size=sizes, color=colors, line=dict(width=1, color=panel_bg()))


def _render_consensus_chart(cs: pd.DataFrame, sw_tier: float) -> None:
    """Consensus (top) over the two readings it averages."""
    d = list(cs.index)
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, row_heights=[0.46, 0.27, 0.27],
                        vertical_spacing=0.05)
    c = cs["Consensus"].to_numpy(dtype=float)
    fig.add_trace(go.Scatter(x=d, y=np.clip(c, 0, None), fill="tozeroy",
                             fillcolor=chart_rgba("rose", 0.06), line=dict(width=0),
                             showlegend=False, hoverinfo="skip"), row=1, col=1)
    fig.add_trace(go.Scatter(x=d, y=np.clip(c, None, 0), fill="tozeroy",
                             fillcolor=chart_rgba("emerald", 0.06), line=dict(width=0),
                             showlegend=False, hoverinfo="skip"), row=1, col=1)
    fig.add_trace(go.Scatter(x=d, y=c, mode="lines+markers", name="Consensus",
                             line=dict(color=chart_rgba("slate", 0.6), width=1.2),
                             marker=_marker_style(c, cs["Strong"], cs["Moderate"]),
                             customdata=cs["Label"],
                             hovertemplate="%{y:+.2f} · %{customdata}<extra>Consensus</extra>"),
                  row=1, col=1)
    # The tier a marker was judged against, drawn as a step so the dots and the
    # line always tell the same story about the same date.
    _step = dict(mode="lines", line=dict(width=0.5, dash="dot"), hoverinfo="skip", showlegend=False)
    fig.add_trace(go.Scatter(x=d, y=cs["Strong"], line_color=chart_rgba("rose", 0.2), **_step), row=1, col=1)
    fig.add_trace(go.Scatter(x=d, y=-cs["Strong"], line_color=chart_rgba("emerald", 0.2), **_step), row=1, col=1)
    fig.add_hline(y=0, line_color=grid_rgba(0.06), line_width=0.5, row=1, col=1)

    a = cs["RawA"].to_numpy(dtype=float)
    fig.add_hrect(y0=-CLAIM_SIGMA, y1=CLAIM_SIGMA, fillcolor=grid_rgba(0.05), line_width=0, row=2, col=1)
    fig.add_trace(go.Scatter(x=d, y=a, mode="lines", name="Mūla oscillator",
                             line=dict(color=chart_color("violet"), width=1.2),
                             hovertemplate="%{y:+.2f}σ<extra>Mūla</extra>"), row=2, col=1)
    fig.add_hline(y=0, line_color=grid_rgba(0.06), line_width=0.5, row=2, col=1)

    n = cs["RawN"].to_numpy(dtype=float)
    fig.add_trace(go.Scatter(x=d, y=n, mode="lines", name="Swayam average signal",
                             line=dict(color=chart_color("cyan"), width=1.2),
                             hovertemplate="%{y:+.2f}<extra>Swayam</extra>"), row=3, col=1)
    for y, nm in ((sw_tier, "rose"), (-sw_tier, "emerald")):
        fig.add_hline(y=y, line_dash="dot", line_color=chart_rgba(nm, 0.25), line_width=0.5, row=3, col=1)
    fig.add_hline(y=0, line_color=grid_rgba(0.06), line_width=0.5, row=3, col=1)

    fig.update_layout(**chart_layout(height=UI_CHART_HEIGHT_STACKED, show_legend=False))
    style_axes(fig, y_title="Consensus", row=1, col=1)
    style_axes(fig, y_title="Mūla σ", row=2, col=1)
    style_axes(fig, y_title="Swayam", row=3, col=1)
    render_chart_panel(fig, "convergence_overlay", units="consensus · Mūla σ · Swayam signal", window=True)


def _render_lean_scatter(cdf: pd.DataFrame) -> None:
    """Mūla's lean against Swayam's, one point per session in the window."""
    fig = go.Figure()
    x = cdf["mula_lean"].to_numpy(dtype=float)
    y = cdf["swayam_lean"].to_numpy(dtype=float)
    same = np.sign(x) == np.sign(y)
    for mask, name, colour in ((same, "Same way", "cyan"), (~same, "Opposite", "slate")):
        fig.add_trace(go.Scatter(
            x=x[mask], y=y[mask], mode="markers", name=name,
            marker=dict(size=5, color=chart_rgba(colour, 0.55), line=dict(width=0)),
            customdata=[d.strftime("%d %b %Y") for d in cdf.index[mask]],
            hovertemplate="Mūla %{x:+.2f} · Swayam %{y:+.2f}<br>%{customdata}<extra></extra>"))
    if len(cdf):
        fig.add_trace(go.Scatter(
            x=[x[-1]], y=[y[-1]], mode="markers", name="Latest",
            marker=dict(size=11, color=chart_color("accent"), line=dict(width=1.5, color=panel_bg())),
            customdata=[f"{cdf.index[-1]:%d %b %Y}"],
            hovertemplate="Latest · Mūla %{x:+.2f} · Swayam %{y:+.2f}<br>%{customdata}<extra></extra>"))
    fig.add_hline(y=0, line_color=grid_rgba(0.10), line_width=0.6)
    fig.add_vline(x=0, line_color=grid_rgba(0.10), line_width=0.6)
    fig.update_layout(**chart_layout(height=UI_CHART_HEIGHT_MEDIUM))
    fig.update_layout(hovermode="closest")      # one point at a time: unified, its heading was a bare "−0.445"
    style_axes(fig, x_title="Mūla lean (bullish +)", y_title="Swayam lean (bullish +)")
    render_chart_panel(fig, "convergence_scatter", units="leans, bullish-positive, −1 … +1")


def _stance(word) -> str:
    """An engine's stance as words: EXTREME_BULLISH → Extreme bullish."""
    return str(word).replace("_", " ").capitalize()


def _render_divergences(window: int) -> None:
    """The divergence events, as a table — the last few sessions' worth. Descriptive only."""
    ev = st.session_state.get("divergence_events")
    if ev is None or not len(ev):
        render_note("No divergence events: wherever both engines read, they did not point "
                    "opposite ways.")
        return
    e = ev.copy()
    e.index = pd.to_datetime(e.index, errors="coerce")
    e = e[~e.index.isna()].sort_index(ascending=False)
    cdf = st.session_state.get("convergence_df")
    sessions = (pd.DatetimeIndex(pd.to_datetime(cdf.index, errors="coerce")).dropna().sort_values()
                if cdf is not None and not cdf.empty else pd.DatetimeIndex([]))
    start = sessions[max(0, len(sessions) - window)] if len(sessions) else None
    recent = e[e.index >= start] if start is not None else e.iloc[:0]
    shown = (recent if len(recent) else e).head(15)
    tbl = pd.DataFrame({
        "Type": shown["divergence_type"].str.replace("_", " ").str.title().str.replace("Mula", "Mūla"),
        "Mūla": shown["mula_stance"].map(_stance), "Swayam": shown["swayam_stance"].map(_stance),
        "Severity": shown["severity"].round(2),
        "Persistent": np.where(shown["persistent"].astype(bool), "yes", "no"),
        "What happened": shown["description"],
    }, index=shown.index)
    render_table_panel(
        tbl, "convergence-divergences", index_label="Date", windowed=False,
        units=(f"{len(recent)} in the last {window} sessions" if len(recent)
               else f"none in the last {window} sessions — most recent shown"),
        max_rows=15, max_height=420,
    )


def render_convergence_tab(ts_filtered=None, horizon: int = 10):   # noqa: ARG001
    """Convergence — the two engines side by side."""
    cdf = st.session_state.get("convergence_df")
    fvo_ts = st.session_state.get("fvo_ts")
    swayam_daily = st.session_state.get("swayam_daily")
    if cdf is None or cdf.empty:
        render_empty_state(
            "No convergence read for this target",
            "Convergence needs sessions where both engines published. Swayam reads the "
            "target's own OHLCV, and none was available this run.",
            eyebrow="Convergence",
        )
        return
    try:
        _icfg = get_instrument_config(st.session_state.get("active_target", ""))
    except KeyError:
        _icfg = InstrumentConfig()

    cs = consensus_series(fvo_ts, swayam_daily)
    cdf = cdf.copy()
    cdf.index = pd.to_datetime(cdf.index, errors="coerce")
    cdf = cdf[~cdf.index.isna()]
    first = _window_index(ts_filtered)

    # ── 1 · The answer ────────────────────────────────────────────────────
    both = cdf["agree"].dropna()
    recent = both.tail(AGREE_WINDOW)
    agree = float(recent.mean()) if len(recent) >= 10 else float("nan")
    agree_all = float(both.mean()) if len(both) else float("nan")
    _px = cdf["proxy_agree"].dropna() if "proxy_agree" in cdf.columns else pd.Series(dtype=float)
    proxy_all = float(_px.mean()) if len(_px) else float("nan")
    cons_v = float(cs["Consensus"].iloc[-1]) if not cs.empty else None
    cons_lbl = str(cs["Label"].iloc[-1]) if not cs.empty else "—"
    m_fvo = float(cs["RawA"].iloc[-1]) if not cs.empty else None
    s_avg = float(cs["RawN"].iloc[-1]) if not cs.empty else None
    _sw_tier = tier_now(pd.to_numeric(swayam_daily.get("Avg_Signal"), errors="coerce").to_numpy(dtype=float)
                        if swayam_daily is not None and "Avg_Signal" in swayam_daily.columns else np.array([]),
                        _icfg.ui_swayam_avg_threshold, q=0.75)

    summary = (f"Mūla reads the instrument {valuation_state(m_fvo).lower()} ({m_fvo:+.2f}) and Swayam's "
               f"views average {s_avg:+.2f}; the consensus "
               f"{'is neutral' if cons_lbl.upper() == 'NEUTRAL' else 'leans ' + cons_lbl.lower()}."
               + (f" On the last {len(recent)} sessions both leaned, they leaned the same way {agree:.0%} "
                  f"of the time." if np.isfinite(agree) else "")
               if cons_v is not None else "The engines share too little history for a consensus yet.")
    render_section_header("Convergence — Do the Engines Agree?", summary, icon="target")
    render_kpi_strip([
        {"label": "Agreement", "value": f"{agree:.0%}" if np.isfinite(agree) else "—",
         "subtext": ((f"full history {agree_all:.0%}"
                      + (f" · 5-session stand-in {proxy_all:.0%}" if np.isfinite(proxy_all) else ""))
                     if np.isfinite(agree_all) else "too few sessions on which both lean"),
         "color_class": "neutral", "tooltip": TOOLTIPS["agreement"]},
        {"label": "Consensus", "value": f"{cons_v:+.2f}" if cons_v is not None else "—",
         "subtext": cons_lbl.title() if cons_v is not None else "not enough overlap",
         "color_class": "neutral", "tooltip": TOOLTIPS["consensus"]},
        {"label": "Mūla Reads", "value": f"{m_fvo:+.2f}" if m_fvo is not None else "—",
         "subtext": valuation_state(m_fvo).title() if m_fvo is not None else "—",
         "color_class": "neutral"},
        {"label": "Swayam Reads", "value": f"{s_avg:+.2f}" if s_avg is not None else "—",
         "subtext": f"average signal · tier ±{_sw_tier:.2f}",
         "color_class": "neutral"},
    ], max_cols=4, key="conv-read")

    # Breadth carried forward: the Swayam tail can end before the model spine.
    _nn_last = st.session_state.get("swayam_native_last")
    if _nn_last is not None and len(cdf) and pd.Timestamp(_nn_last).normalize() < cdf.index[-1].normalize():
        render_info_box(
            "Swayam carried forward",
            f"The instrument's own OHLCV ends {pd.Timestamp(_nn_last):%d %b %Y}; later sessions "
            f"(through {cdf.index[-1]:%d %b %Y}) carry Swayam's last reading forward, so its side of "
            f"the comparison is provisional on those dates.",
            color="amber",
        )

    # ── 2 · The consensus and its inputs ─────────────────────────────────
    render_section_header(
        "Consensus — The Two Readings, Averaged",
        "Top: the consensus, each marker classified at the tier knowable on its own date. "
        f"Below: Mūla's oscillator (shaded ±{CLAIM_SIGMA:g} = no claim) and Swayam's average "
        "signal. Negative = stretched down.",
        icon="layers", accent="cyan",
    )
    if cs.empty or len(cs) < 10:
        render_empty_state(
            "Building consensus history",
            "Each reading is scaled by its own history, which needs a few weeks of overlap "
            "before the scale is trusted.",
            eyebrow="Convergence",
        )
    else:
        view = cs[cs.index >= first] if first is not None else cs
        _render_consensus_chart(view if len(view) else cs, _sw_tier)

    # ── 3 · The two leans against each other ─────────────────────────────
    render_section_header(
        "Lean Against Lean",
        "Each session in the window: Mūla's valuation lean across, Swayam's breadth lean up. "
        "Points in the upper-right and lower-left are sessions the engines leaned the same way.",
        icon="cpu", accent="accent",
    )
    cview = cdf[cdf.index >= first] if first is not None else cdf
    _render_lean_scatter(cview if len(cview) else cdf)
    render_note("Agreement between the engines is described here, not graded: neither engine's "
                "lean has a measured edge on its own (System page), and their agreement is not "
                "an input to the verdict beyond Swayam's row in the evidence, which is toned "
                "only by whether claims with and against Swayam have differed.")

    # ── 4 · Where they disagreed ──────────────────────────────────────────
    render_section_header(
        "Divergences",
        "Sessions where the engines pointed opposite ways, or one read strongly while the other "
        "did not. A description: claims made after a divergence have not done worse than the "
        "rest, so the Overview does not count them as a risk.",
        icon="alert-triangle", accent="amber",
    )
    _render_divergences(DIV_LOOKBACK)

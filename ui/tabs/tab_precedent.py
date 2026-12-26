"""
Tattva — Precedent tab: what happened last time the state looked like this.

Covariance-aware Mahalanobis analog matching over the state the SYSTEM
measures — momentum, realised volatility, the Mūla valuation oscillator and its
window agreement, market stress and valuation confidence — under a Theiler
exclusion window so the returned analogs are distinct episodes rather than
adjacent days of one episode. The output is an empirical base rate: no model
is fitted to forward returns to produce it.

What it is worth (audit, Dec 2026, 28 targets, walk-forward): nothing beyond
the target's own drift. The share of analogs that rose was uncalibrated —
when they said 25% rose, 58% did; when they said 88%, 54% did — and the
matcher called direction less often than simply assuming the target's past
drift (10 sessions: 52.4% vs 54.5%; 60 sessions: 54.2% vs 59.0%, rank IC
−0.09). Of 168 target × horizon cells it beat drift by two standard errors
in 3 (chance) and lost in 39. No feature set fixed it. So every base rate on this page is printed
against that drift, the matcher's skill is graded against it with a standard
error, and the page shows this target's own calibration rather than a
"strongest horizon" picked from six.

It is NOT independent of the engines: the state it matches on is the
engines' own output, so "the last times the state looked like this" means
"the last times Mūla read it like this".

Reading order — the house convention every analysis tab follows:

  1 ANSWER    what happened after states like today's?   Base rate vs drift
  2 TRUST     has the matcher been worth anything?       Skill vs drift · calibration
  3 DETAIL    the evidence behind it                     The analog cards themselves
"""

from __future__ import annotations

import html as html_mod

#: Analog cards rendered. The base rate is computed over every returned
#: episode, not just these — see the section description.
MAX_ANALOG_CARDS = 10

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from analytics.analogs import (
    find_similar_periods, summarize_forward,
    analog_skill_by_horizon,
)
from core.semantics import valuation_state
from pipeline import results
from ui.components import (
    render_section_header,
    render_metric_card,
    render_interpretation_card,
    render_empty_state,
    render_chart_panel,
    render_note,
    )
from ui.theme import (_zero_unsigned, chart_layout, style_axes,
                      chart_color, chart_rgba)


def _classify_state(fvo: float) -> tuple[str, str, str]:
    """Map the valuation oscillator to (tier class, chip tone, label).

    Describes WHERE the target sat versus its macro-implied level — cheap or
    rich — not what happened next; the forward tiles carry the realised outcome.
    The word comes from ``core.semantics.valuation_state``, the one classifier
    the hero and the Mūla page use too: this page used to cut at ±1σ while the
    hero cut at ±0.5σ, so a −0.7σ day was "cheap" on Overview and "Fair" here.
    """
    state = valuation_state(fvo)
    # A state, not a call: uncoloured, as on every other page.
    return {
        "VERY CHEAP": ("tier-hold", "neutral", "Very cheap"),
        "CHEAP": ("tier-hold", "neutral-outline", "Cheap"),
        "RICH": ("tier-hold", "neutral-outline", "Rich"),
        "VERY RICH": ("tier-hold", "neutral", "Very rich"),
    }.get(state, ("tier-hold", "neutral", "Fair"))


def _render_fwd_tile(horizon: int, val: float | None) -> str:
    """One forward-return tile in the analog card footer grid."""
    if val is None:
        return (
            f'<div class="analog-fwd-tile neutral">'
            f'<span class="analog-fwd-label">+{horizon}D</span>'
            f'<span class="analog-fwd-value">—</span>'
            f"</div>"
        )
    text = _zero_unsigned(f"{val:+.1f}%")
    cls = "neutral" if text[0] not in "+-" else "pos" if val > 0 else "neg"      # what prints as 0.0% is neither
    return (
        f'<div class="analog-fwd-tile {cls}">'
        f'<span class="analog-fwd-label">+{horizon}D</span>'
        f'<span class="analog-fwd-value">{text}</span>'
        f"</div>"
    )


def _render_period_card(period: dict, target: str, hold_horizons: tuple[int, ...]) -> None:
    """Render one analog-period card — Obsidian Quant fidelity (ported)."""
    fvo = period.get("fvo", 0.0)
    stress = period.get("stress", 0.5)
    similarity_pct = period["similarity"] * 100
    day_txt = f"{pd.Timestamp(period['date']):%d %b %Y}"
    price_val = period["price"]
    tier_cls, chip_tone, badge_label = _classify_state(fvo)
    tone_base, outline = (chip_tone[:-8], True) if chip_tone.endswith("-outline") else (chip_tone, False)
    badge_html = (
        f'<span class="chip chip-{tone_base}{" chip-outline" if outline else ""}">'
        f'{html_mod.escape(badge_label)}</span>'
    )
    fwd = period["fwd"]
    fwd_tiles = "".join(_render_fwd_tile(int(h), fwd.get(int(h))) for h in hold_horizons)
    # Grid adapts to the horizon count (6 for PRECEDENT_HORIZONS) so tiles fill
    # the row instead of left-packing into the legacy 4-column track.
    grid_style = f"grid-template-columns:repeat({max(1, len(hold_horizons))},1fr);"

    # The valuation at the analog's date is a reading, not an outcome: uncoloured.
    z_color = "neutral"

    # NOTE: the f-string below must stay flush-left with NO blank lines — Streamlit
    # feeds it to a CommonMark parser; a blank line closes the HTML block and the
    # rest renders as raw text. (Same rule as Arthagati's analog card.)
    st.markdown(
        f"""\
<div class="analog-card {tier_cls}">
  <div class="analog-card-head">
    <div class="analog-card-id">
      <div class="analog-eyebrow">Analog · Historical Match</div>
      <div class="analog-symbol">{day_txt}</div>
    </div>
    {badge_html}
  </div>
  <div class="analog-stat-row">
    <div class="analog-stat">
      <span class="analog-stat-label">Similarity</span>
      <span class="analog-stat-value accent">{similarity_pct:.1f}%</span>
    </div>
    <div class="analog-stat">
      <span class="analog-stat-label">Valuation (Mūla)</span>
      <span class="analog-stat-value {z_color}">{fvo:+.2f}&sigma;</span>
    </div>
    <div class="analog-stat">
      <span class="analog-stat-label">Market Stress</span>
      <span class="analog-stat-value">{stress:.0%}</span>
    </div>
    <div class="analog-stat">
      <span class="analog-stat-label">{html_mod.escape(target)} at T</span>
      <span class="analog-stat-value">{price_val:,.2f}</span>
    </div>
  </div>
  <div class="analog-fwd-block">
    <div class="analog-fwd-block-label">Forward {html_mod.escape(target)} Return</div>
    <div class="analog-fwd-grid" style="{grid_style}">{fwd_tiles}</div>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )


def render_precedent_tab(
    ts,
    active_target: str,
    hold_horizons: tuple[int, ...],
    mom_window: int,
    fwd_horizon: int,
    precomputed_periods: list[dict] | None = None,
) -> None:
    """Render the Precedent view — analog cards + base-rate summary + backtest.

    ``precomputed_periods``: an already-computed analog list (from
    ``analytics.analogs.find_similar_periods``, called with the SAME
    ``display_hold`` this function would derive below) that the caller may
    pass in to skip recomputation. app.py computes this once for the hero
    card's precedent read and passes it here too — the tab used to call
    ``find_similar_periods`` a second time for the identical
    (ts, target, mom_window), redoing the expensive feature-frame build
    and Mahalanobis distance/Theiler selection work
    (audit finding F18). ``None`` (e.g. a cache-key mismatch) falls back to
    computing it here exactly as before.
    """

    # Display horizons = the FIXED precedent term structure passed in by app.py
    # (core.config.PRECEDENT_HORIZONS = 1/3/5/10/20/60d), horizon-independent. 1d is
    # a normal member here — the former "honorary" caveat is gone; the
    # Analog-Skill walk-forward chart below discloses per-horizon edge (incl.
    # where 1d/60d are weak) honestly via IC + p-value rather than a blanket note.
    display_hold = tuple(hold_horizons)

    render_section_header(
        title="Precedent — What Followed States Like Today's",
        description=(f"The most similar distinct historical states of the system (Mahalanobis on "
                     f"Mūla's valuation, its window agreement, stress, confidence, momentum and "
                     f"volatility) and what {active_target} did next, across "
                     f"{'/'.join(str(h) for h in display_hold)}d."),
        icon="compass",
        accent="accent",
    )

    if ts is None or len(ts) == 0 or "Price" not in getattr(ts, "columns", []):
        render_empty_state(
            "No engine time-series available",
            "Precedent matching needs a fitted engine run to draw its state features from.",
            eyebrow="Precedent",
            action_label="Run analysis in the sidebar, then return to this page.",
        )
        return

    periods = precomputed_periods if precomputed_periods is not None else find_similar_periods(
        ts, active_target, hold_horizons=display_hold, mom_window=mom_window,
    )
    if not periods:
        render_empty_state(
            "Not enough historical data",
            f"Too few distinct historical episodes matched {html_mod.escape(active_target)}'s "
            "current state closely enough to form a base rate.",
            eyebrow="Precedent",
        )
        return

    # ── Forward-return base-rate summary (one card per horizon) ──────────────
    from analytics.analogs import MIN_EFFECTIVE_N as _MIN_N
    summary = summarize_forward(periods, display_hold)
    _notes: list[str] = []
    if summary:
        cols = st.columns(len(summary), gap="small")
        for col, (h, s) in zip(cols, summary.items()):
            n_raw = int(s.get("n", 0) or 0)
            n_eff = float(s.get("n_eff", n_raw) or 0.0)
            # The SAME usability rule the hero's precedent gate applies, so this
            # page cannot print a confident green base rate the Overview just
            # called "too few effective analogs to read".
            usable = bool(s.get("usable", True)) and n_eff >= _MIN_N
            if not usable and s.get("note"):
                _notes.append(f"+{h}d: {s['note']}")
            with col:
                render_metric_card(
                    label=f"+{h}D Median Return",
                    value=_zero_unsigned(f"{s['median']:+.1f}%"),
                    subtext=((f"{s['positive_pct']:.0f}% rose vs {s['base_positive_pct']:.0f}% any window"
                              if np.isfinite(s.get("base_positive_pct", np.nan))
                              else f"{s['positive_pct']:.0f}% rose")
                             + f" · ≈{n_eff:.0f} effective"
                             if usable else f"insufficient precedent · ≈{n_eff:.0f} effective"),
                    # A base rate, not a forecast: its sign is not graded here.
                    color_class="neutral",
                )
    for _n in dict.fromkeys(_notes):
        render_note(_n)

    render_interpretation_card(
        title="A Base Rate, Read Against the Target's Own Drift",
        body=(
            "What " + html_mod.escape(active_target) + " did after the most similar past "
            "states, beside what it did after <strong>every</strong> past session over the same "
            "horizon. Only the difference could be about today's state; the rest is the "
            "instrument's trend. Across the catalogue that difference has not predicted "
            "anything (the skill and calibration below say whether it has here), so read it as "
            "what this reading has preceded, not as a forecast. Every analog is a distinct "
            "episode (a Theiler window keeps adjacent days of one episode out); the "
            "\u201ceffective\u201d count discounts for how unevenly they are weighted."
        ),
        color="info",
    )


    # ── Analog SKILL — term structure across ALL precedent horizons ─────────
    # The base-rate cards above are a *snapshot* (today's analog pool). This
    # asks the harder, walk-forward question at EVERY horizon at once: across
    # history, how well did the analog matcher's prediction track what actually
    # happened +Hd later? Reading the whole term structure (1/3/5/10/20/60d)
    # shows WHERE the analog has edge — typically strongest at ~10-20d and
    # fading at the 1d and 60d ends, which the per-horizon IC/p-value below
    # discloses honestly. Cached per config (O(n·grid·|H|)).
    _askk = (f"analog_skill::{active_target}|{'/'.join(map(str, hold_horizons))}|"
             f"{mom_window}|{len(ts)}|"
             f"{float(pd.to_numeric(ts['Price'], errors='coerce').iloc[-1]):.6g}")
    _askc = st.session_state.get("_analog_skill_cache")
    if _askc is None or _askc.get("key") != _askk:
        try:
            def _walk():
                return analog_skill_by_horizon(
                    ts, active_target, tuple(hold_horizons), mom_window=mom_window)
            _run = st.session_state.get("run_key")
            _skill = results.memo(f"skill|{_askk}|{_run}", _walk) if _run else _walk()
        except Exception:
            _skill = {}
        _askc = {"key": _askk, "skill": _skill}
        st.session_state["_analog_skill_cache"] = _askc
    _skill = _askc["skill"]

    _scored = {h: s for h, s in _skill.items() if np.isfinite(s.get("ic", np.nan))}
    if _scored:
        render_section_header(
            title="Analog Skill — Term Structure",
            description=("Walk-forward, at each horizon: how often the matcher called direction "
                         "right, against simply assuming the target's own past drift. Bars = "
                         "the difference in points; coloured only where it is two standard "
                         "errors from zero. Hover for the rank IC and n."),
            icon="bar-chart",
            accent="cyan",
        )
        _hs_sorted = sorted(_scored.keys())
        _edges = [_scored[h].get("edge", float("nan")) for h in _hs_sorted]
        _ts = [_scored[h].get("edge_t", float("nan")) for h in _hs_sorted]
        # Colour only a MEASURED difference from drift (|t| ≥ 2): the old
        # sign-of-edge colouring painted noise green or red.
        _bar_colors = [chart_color("emerald") if np.isfinite(t) and t >= 2.0
                       else chart_color("rose") if np.isfinite(t) and t <= -2.0
                       else chart_rgba("slate", 0.55) for t in _ts]
        _cust = [[_scored[h]["hit"], _scored[h].get("base", float("nan")), _scored[h]["n"],
                  _scored[h]["ic"], _scored[h].get("edge_se", float("nan")),
                  _scored[h].get("edge_t", float("nan"))] for h in _hs_sorted]
        _fig_ts = go.Figure()
        _fig_ts.add_trace(go.Bar(
            x=[f"+{h}d" for h in _hs_sorted], y=_edges,
            marker=dict(color=_bar_colors),
            error_y=dict(type="data", array=[2 * c[4] if np.isfinite(c[4]) else 0 for c in _cust],
                         color=chart_rgba("slate", 0.45), thickness=1),
            customdata=_cust,
            hovertemplate=("Horizon %{x}<br>Hit %{customdata[0]:.1f}% vs drift %{customdata[1]:.1f}%"
                           "<br>Edge %{y:+.1f} ± %{customdata[4]:.1f} pts (t %{customdata[5]:+.2f})"
                           "<br>Rank IC %{customdata[3]:+.3f} · n=%{customdata[2]}<extra></extra>"),
        ))
        _fig_ts.add_hline(y=0, line_color=chart_rgba("slate", 0.35), line_width=1)
        _fig_ts.update_layout(**chart_layout(height=300, show_legend=False))
        style_axes(_fig_ts, y_title="Hit rate − drift's (points)", x_title="Holding horizon")
        render_chart_panel(_fig_ts, "analog_skill_term_structure", units="points vs drift · ±2 SE",
                           windowed=False)

        _n_meas = sum(1 for t in _ts if np.isfinite(t) and t >= 2.0)
        _n_neg = sum(1 for t in _ts if np.isfinite(t) and t <= -2.0)
        render_note(
            (f"The matcher beat drift by two standard errors at {_n_meas} of {len(_ts)} horizons"
             + (f" and lost to it at {_n_neg}" if _n_neg else "") + ". "
             if _n_meas or _n_neg else
             f"At none of the {len(_ts)} horizons does the matcher differ from drift by two "
             f"standard errors. ")
            + "No horizon is singled out as \u201cstrongest\u201d: the best of six noisy "
              "numbers is selected, not measured."
        )
        # This target's own calibration at the forecast horizon: when the analogs
        # leaned clearly away from drift, did the outcome follow them?
        _cal = (_scored.get(fwd_horizon) or {}).get("calib") or {}
        _parts = []
        for key, word in (("above", "above"), ("below", "below")):
            c = _cal.get(key)
            if c and c.get("n"):
                _parts.append(f"on the {c['n']} windows where they sat 10+ points {word} drift "
                              f"(said {c['said']:.0f}% vs drift {c['drift']:.0f}%), "
                              f"{c['rose']:.0f}% rose")
        if _parts:
            render_note(f"Calibration at +{fwd_horizon}d on this target — "
                        + "; ".join(_parts) + ". A calibrated matcher would put the outcome "
                        "near what it said, not near drift.")

    # (The 'Analog Predictions Over Time' section stood here: a per-as-of-date
    # predicted-vs-realised scatter for the active horizon. It restated, at
    # much greater length, what the term-structure chart above already says
    # — and its own summary line was the term structure's headline number.)

    # ── Analog period cards (2-column grid) ─────────────────────────────────
    render_section_header(
        title="Top Analog Periods",
        description=(f"The {min(len(periods), MAX_ANALOG_CARDS)} closest of "
                     f"{len(periods)} distinct episodes behind the base rate above"),
        icon="layers",
    )

    # Cards show the closest few; the base rate above is computed over ALL
    # returned episodes (see analytics.analogs.find_similar_periods).
    # "small" like every other grid in the app — this was the one call site
    # using a wider gutter, so the analog cards sat further apart than the
    # metric cards directly above them.
    analog_cols = st.columns(2, gap="small")
    for i, period in enumerate(periods[:MAX_ANALOG_CARDS]):
        with analog_cols[i % 2]:
            _render_period_card(period, active_target, display_hold)

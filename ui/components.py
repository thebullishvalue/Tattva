"""
Tattva — Reusable UI components: metric cards, signal badges, headers, section headers.
तत्त्व (Tattva) — "Principle / Essence"

UI — "Graphite" institutional terminal design language (see ui/theme.py).

Every function here emits markup for classes defined in ui/theme.css and
nothing else: no inline colours, no inline type. If a component needs a new
look, the rule belongs in the stylesheet, so the light theme keeps working
as a token swap rather than needing a parallel set of Python branches.
"""

from __future__ import annotations

import datetime as _dt
import html as html_mod
import re
import re as _re
from contextlib import contextmanager as _contextmanager
from pathlib import Path

import pandas as pd
import numpy as np
import streamlit as st
from streamlit.components.v1 import html as _components_html


# ── SVG Icons (inline, no external deps) — with ARIA labels for accessibility

ICONS = {
    "chart":      '<svg aria-label="Chart icon" role="img" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg>',
    "cube":       '<svg aria-label="Cube icon" role="img" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><path d="M21 16V8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16z"/><polyline points="3.27 6.96 12 12.01 20.73 6.96"/><line x1="12" y1="22.08" x2="12" y2="12"/></svg>',
    "target":     '<svg aria-label="Target icon" role="img" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/></svg>',
    "layers":     '<svg aria-label="Layers icon" role="img" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/></svg>',
    "bar-chart":  '<svg aria-label="Bar chart icon" role="img" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><line x1="18" y1="20" x2="18" y2="10"/><line x1="12" y1="20" x2="12" y2="4"/><line x1="6" y1="20" x2="6" y2="14"/></svg>',
    "activity":   '<svg aria-label="Activity icon" role="img" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg>',
    "crosshair":  '<svg aria-label="Crosshair icon" role="img" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><circle cx="12" cy="12" r="10"/><line x1="22" y1="12" x2="18" y2="12"/><line x1="6" y1="12" x2="2" y2="12"/><line x1="12" y1="6" x2="12" y2="2"/><line x1="12" y1="22" x2="12" y2="18"/></svg>',
    "cpu":        '<svg aria-label="CPU icon" role="img" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><rect x="4" y="4" width="16" height="16" rx="2" ry="2"/><rect x="9" y="9" width="6" height="6"/><line x1="9" y1="1" x2="9" y2="4"/><line x1="15" y1="1" x2="15" y2="4"/><line x1="9" y1="20" x2="9" y2="23"/><line x1="15" y1="20" x2="15" y2="23"/><line x1="20" y1="9" x2="23" y2="9"/><line x1="20" y1="14" x2="23" y2="14"/><line x1="1" y1="9" x2="4" y2="9"/><line x1="1" y1="14" x2="4" y2="14"/></svg>',
    "zap":        '<svg aria-label="Zap icon" role="img" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/></svg>',
    "shield":     '<svg aria-label="Shield icon" role="img" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/></svg>',
    "globe":      '<svg aria-label="Globe icon" role="img" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><circle cx="12" cy="12" r="9"/><path d="M3 12h18M12 3c2.5 2.6 3.8 5.6 3.8 9s-1.3 6.4-3.8 9c-2.5-2.6-3.8-5.6-3.8-9s1.3-6.4 3.8-9z"/></svg>',
    "database":   '<svg aria-label="Database icon" role="img" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M21 12c0 1.66-4 3-9 3s-9-1.34-9-3"/><path d="M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5"/></svg>',
    "trending":   '<svg aria-label="Trending icon" role="img" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><polyline points="23 6 13.5 15.5 8.5 10.5 1 18"/><polyline points="17 6 23 6 23 12"/></svg>',
    "eye":        '<svg aria-label="Eye icon" role="img" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><path d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z"/><circle cx="12" cy="12" r="3"/></svg>',
    "play":       '<svg aria-label="Play icon" role="img" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="10"/><polygon points="10 8 16 12 10 16 10 8"/></svg>',
    "chevron-right": '<svg aria-label="Expand icon" role="img" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="9 18 15 12 9 6"/></svg>',
    "sun":        '<svg aria-label="Light mode icon" role="img" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><circle cx="12" cy="12" r="5"/><line x1="12" y1="1" x2="12" y2="3"/><line x1="12" y1="21" x2="12" y2="23"/><line x1="4.22" y1="4.22" x2="5.64" y2="5.64"/><line x1="18.36" y1="18.36" x2="19.78" y2="19.78"/><line x1="1" y1="12" x2="3" y2="12"/><line x1="21" y1="12" x2="23" y2="12"/><line x1="4.22" y1="19.78" x2="5.64" y2="18.36"/><line x1="18.36" y1="5.64" x2="19.78" y2="4.22"/></svg>',
    "moon":       '<svg aria-label="Dark mode icon" role="img" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/></svg>',
    "download":   '<svg aria-label="Download icon" role="img" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg>',
    "briefcase":  '<svg aria-label="Portfolio icon" role="img" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><rect x="2" y="7" width="20" height="14" rx="2" ry="2"/><path d="M16 21V5a2 2 0 0 0-2-2h-4a2 2 0 0 0-2 2v16"/></svg>',
    "compass":    '<svg aria-label="Regime icon" role="img" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><circle cx="12" cy="12" r="10"/><polygon points="16.24 7.76 14.12 14.12 7.76 16.24 9.88 9.88 16.24 7.76"/></svg>',
    "rocket":     '<svg aria-label="Strong Bull icon" role="img" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M4.5 16.5c-1.5 1.26-2 5-2 5s3.74-.5 5-2c.71-.84.7-2.13-.09-2.91a2.18 2.18 0 0 0-2.91-.09z"/><path d="m12 15-3-3a22 22 0 0 1 2-3.95A12.88 12.88 0 0 1 22 2c0 2.72-.78 7.5-3 11a22.35 22.35 0 0 1-4 2z"/><path d="M9 12H4s.55-3.03 2-4.5c1.62-1.63 5-2.5 5-2.5"/><path d="M12 15v5s3.03-.55 4.5-2c1.63-1.62 2.5-5 2.5-5"/></svg>',
    "trending-up": '<svg aria-label="Bull icon" role="img" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><polyline points="22 7 13.5 15.5 8.5 10.5 2 17"/><polyline points="16 7 22 7 22 13"/></svg>',
    "trending-down": '<svg aria-label="Bear icon" role="img" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><polyline points="22 17 13.5 8.5 8.5 13.5 2 7"/><polyline points="16 17 22 17 22 11"/></svg>',
    "arrow-up-right": '<svg aria-label="Weak Bull icon" role="img" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><line x1="7" y1="17" x2="17" y2="7"/><polyline points="7 7 17 7 17 17"/></svg>',
    "arrow-down-right": '<svg aria-label="Weak Bear icon" role="img" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><line x1="7" y1="7" x2="17" y2="17"/><polyline points="17 7 17 17 7 17"/></svg>',
    "arrow-up":   '<svg aria-label="Up" role="img" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="12" y1="19" x2="12" y2="5"/><polyline points="5 12 12 5 19 12"/></svg>',
    "arrow-down": '<svg aria-label="Down" role="img" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="12" y1="5" x2="12" y2="19"/><polyline points="19 12 12 19 5 12"/></svg>',
    "move-horizontal": '<svg aria-label="Chop icon" role="img" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><polyline points="18 8 22 12 18 16"/><polyline points="6 8 2 12 6 16"/><line x1="2" y1="12" x2="22" y2="12"/></svg>',
    "alert-triangle": '<svg aria-label="Crisis icon" role="img" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>',
    "help-circle": '<svg aria-label="Unknown icon" role="img" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><path d="M9.09 9a3 3 0 0 1 5.83 1c0 2-3 3-3 3"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>',
    "circle":     '<svg aria-label="Circle" role="img" viewBox="0 0 24 24" fill="currentColor" stroke="none"><circle cx="12" cy="12" r="10"/></svg>',
    "check-circle": '<svg aria-label="Check" role="img" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/></svg>',
    "scale":      '<svg aria-label="Weighting icon" role="img" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="m16 16 3-8 3 8c-.87.65-1.92 1-3 1s-2.13-.35-3-1Z"/><path d="m2 16 3-8 3 8c-.87.65-1.92 1-3 1s-2.13-.35-3-1Z"/><path d="M7 21h10"/><path d="M12 3v18"/><path d="M3 7h18"/></svg>',
}


#: The app's single icon drawing style. Every icon is normalised to these by
#: ``get_icon`` regardless of what its own SVG literal declares — the set was
#: pasted in over time and carries three different stroke weights and a mix of
#: butt/round terminals, which is exactly how an icon set stops reading as a
#: set. One weight, round terminals, no fills.
ICON_STROKE = 1.6
_ICON_LINECAP = "round"


def get_icon(name: str, size: int = 18, stroke_width: float | None = None) -> str:
    """Return an SVG icon normalised to the app's one icon style.

    ``stroke_width`` is accepted for call sites that predate ``ICON_STROKE``
    but is deliberately clamped: the two callers that passed 1.8 and 2 were
    drawing the same icons as everything else, one and two notches heavier,
    inside components that sat side by side.
    """
    import re
    base_svg = ICONS.get(name, ICONS["chart"])

    # Strip whatever the literal declared, so the result cannot inherit a
    # per-icon weight or terminal style.
    # Only on the outer <svg> tag: <rect> carries its own width/height, and
    # stripping those drew the cpu / grid / briefcase icons blank or dotted.
    head, sep, body = base_svg.partition(">")
    for attr in ("width", "height", "stroke-width", "stroke-linecap", "stroke-linejoin"):
        head = re.sub(rf'\s+{attr}="[^"]*"', "", head)
    for attr in ("stroke-width", "stroke-linecap", "stroke-linejoin"):
        body = re.sub(rf'\s+{attr}="[^"]*"', "", body)
    base_svg = head + sep + body

    sw = ICON_STROKE if stroke_width is None else min(float(stroke_width), 1.75)
    return base_svg.replace(
        "<svg",
        f'<svg width="{size}" height="{size}" stroke-width="{sw}" '
        f'stroke-linecap="{_ICON_LINECAP}" stroke-linejoin="{_ICON_LINECAP}"',
    )


def render_section_header(
    title: str,
    description: str = "",
    icon: str = "chart",
    accent: str = "",
) -> None:
    """Render a styled section header with icon, title, and optional description.

    Args:
        title: Section title (rendered uppercase).
        description: Optional one-line description below title.
        icon: Key from ICONS dict.
        accent: CSS color class — "", "cyan", "emerald", "violet", "rose".
    """
    svg = get_icon(icon, size=16)
    icon_class = f"icon {accent}" if accent else "icon"
    hdr_class = f"section-hdr {accent}" if accent else "section-hdr"
    # `.desc` is a DIRECT child of the header, not nested inside `.text`. The
    # header is a two-row grid — icon and title on row 1, description on row 2
    # under the title — and a nested description is not a grid item, so it
    # could not be placed and fell back to flowing under the title with its
    # own margin. That is the gap that made the subtitle read as a detached
    # paragraph.
    desc_html = f'<div class="desc">{_glue(html_mod.escape(description))}</div>' if description else ""
    st.markdown(
        f'<div class="{hdr_class}">'
        f'<div class="{icon_class}">{svg}</div>'
        f'<div class="text"><h3>{_glue(html_mod.escape(title))}</h3></div>'
        f'{desc_html}'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_sub_header(title: str) -> None:
    """A labelled division INSIDE a section — one tier below a section header.

    Mono micro-label, no icon, no rule. Used where a section has two named
    parts (Diagnostics' "Importance Over Time" above its history table), which
    the tab files had been hand-rolling as inline-styled divs at three
    different sizes.
    """
    st.markdown(f'<div class="sub-head">{_glue(html_mod.escape(title))}</div>',
                unsafe_allow_html=True)


def render_control_hint(text: str) -> None:
    """Render the canonical terse helper caption beneath a control.

    This is the single source of truth for the "sub-control hint" tier — the
    uppercase micro-caption used by e.g. the "Swayam basket · producer
    cross-section" and Signal-Horizon hints. Use it instead of ``st.caption``
    for control helper text so the sidebar/tab fine-print stays one coherent
    visual hierarchy. Keep the text terse and ``·``-separated.
    """
    st.markdown(
        f'<div class="control-hint">{_glue(html_mod.escape(text))}</div>',
        unsafe_allow_html=True,
    )


def render_note(text: str) -> None:
    """The one caption tier — a note under a chart, table or control.

    Replaces bare ``st.caption`` everywhere. Streamlit's caption renders in
    its own sans face at its own size with its own margin, so eight of them
    scattered across four tab files read as eight different kinds of aside.
    This is the same object as ``render_control_hint`` (identical styling on
    purpose) named for its other use, so a reader of the tab code does not
    have to know that "control hint" also means "chart footnote".
    """
    st.markdown(
        f'<div class="control-hint">{text}</div>',
        unsafe_allow_html=True,
    )


# ═══════════════════════════════════════════════════════════════════════
#  PANEL SYSTEM — one anatomy for every framed thing in the app
# ═══════════════════════════════════════════════════════════════════════
#
# A panel is: header (title / context, meta and chip right) · body · footer.
# Charts, tables and embedded iframes all use it, so a screen mixing them
# reads as one grid instead of as several products sharing a page.
#
# It is a real ``st.container`` rather than an HTML string because the body
# holds WIDGETS — a Plotly figure, a components.v1 iframe — which no amount
# of markdown can wrap. The container carries `key="panel-<id>"`, and
# theme.css styles `[class*="st-key-panel-"]`.

def _glue(html: str) -> str:
    """Running text that breaks after a dot, never before it, and never inside a date, a "\u2265 1" or a rupee figure."""
    html = re.sub(r"(\u20b9[\d.,]+) (L|Cr)\b", "\\1\u00a0\\2", html)
    html = re.sub(r"\b(\d{1,2}) (Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\b(?: (\d{4}|\d{2})\b(?![.,:]\d))?",
                  lambda m: "\u00a0".join(g for g in m.groups() if g), html)
    html = re.sub(r"(?:(?<= )([A-Za-z]) )?([\u2265\u2264]) (?=[\d\u20b9])",
                  lambda m: (m[1] + "\u00a0" if m[1] else "") + m[2] + "\u00a0", html)
    html = re.sub(r"(?<=[ (])([tp]) (?=[+\u2212-]?\d)", "\\1\u00a0", html)
    return re.sub(r"([+\u2212-])\u20b9", "\\1\u2060\u20b9", html).replace(" \u00b7 ", "\u00a0\u00b7 ")


def _own_case(html: str) -> str:
    """Escaped heading text whose Greek letters keep their case: headings are set in capitals, and σ became Σ, a sum."""
    # The mono face draws a combining hat beside its letter, so the hat is laid over it.
    html = re.sub(r"([α-ω])\u0302", r'\1<span style="position:absolute;left:0">ˆ</span>', html)
    return re.sub(r"[α-ω](<span [^>]*>ˆ</span>)?", r'<span style="text-transform:none;position:relative">\g<0></span>', html)


def _phrases(text) -> str:
    """Escaped, with each part of "A · B · C" kept whole, so a line that wraps breaks at a dot."""
    parts = _own_case(html_mod.escape(str(text))).split(" · ")
    if len(parts) == 1:
        return parts[0]
    return " ".join(f'<span class="phrase">{p}{chr(0xa0) + "·" if i < len(parts) - 1 else ""}</span>'
                    for i, p in enumerate(parts))


def render_panel_header(
    title: str = "",
    *,
    context: str = "",
    meta: str = "",
    chip: "tuple[str, str] | None" = None,
) -> None:
    """Render a panel header.

    ``title`` — what the panel shows. Omit it when the section header
    directly above already names the panel; a panel header that restates the
    section header is a second title, not a header.
    ``context`` — the panel's own metadata (instrument, window, units).
    ``meta``/``chip`` — right-aligned status: as-of, source, freshness.
    """
    if not (title or context or meta or chip):
        return
    left = ""
    if title:
        left += f'<span class="ph-title">{html_mod.escape(title)}</span>'
    if context:
        left += f'<span class="ph-context">{_phrases(context)}</span>'
    right = ""
    if meta:
        right += f'<span>{html_mod.escape(meta)}</span>'
    if chip:
        right += render_chip(chip[0], chip[1], as_html=True) or ""
    st.markdown(
        f'<div class="panel-hdr"><div class="ph-left">{left}</div>'
        f'<div class="ph-right{" on" if right else ""}">{right}</div></div>',
        unsafe_allow_html=True,
    )


@_contextmanager
def panel(
    key: str,
    title: str = "",
    *,
    context: str = "",
    meta: str = "",
    chip: "tuple[str, str] | None" = None,
    footer: str = "",
    window: bool = False,
    actions=None,
):
    """Context manager wrapping any content in the shared panel chrome.

    ``with panel("fvo-fairvalue", context="GOLD · 6M"): st.plotly_chart(...)``

    Use it directly for anything that is neither a chart nor a table (an
    embedded widget, a bespoke layout) so that thing still belongs to the
    system rather than sitting on the page unframed.

    ``actions`` draws the buttons that act on what the panel holds, such as a table's download, on the
    panel's foot band; ``footer`` then stands on the same band, to their left.
    """
    with st.container(key=f"panel-{key}"):
        if window:
            # A widget cannot live inside the header's HTML string, so the
            # header and the control are emitted as two siblings of one
            # container, and `.st-key-panelrow-*` turns that container's
            # vertical block into a centred row. Columns were the obvious
            # choice here and the wrong one: `stColumn` computes to zero
            # height, so the header hung 8px off the control's centre line and
            # no amount of override CSS pulled it back. Siblings in a single
            # flex row centre against each other by construction.
            with st.container(key=f"panelrow-{key}"):
                render_panel_header(title, context=context, meta=meta, chip=chip)
                render_window_control(key)
        else:
            render_panel_header(title, context=context, meta=meta, chip=chip)
        yield
        if actions:
            with panel_foot(key, footer):
                actions()
        elif footer:
            st.markdown(f'<div class="panel-foot">{footer}</div>', unsafe_allow_html=True)


def panel_foot(key: str, note: str = ""):
    """The band that closes a panel holding something to press: ``note`` (escaped HTML) on the left, what the
    caller draws on the right."""
    foot = st.container(key=f"footband-{key}", horizontal=True, gap="small", vertical_alignment="center",
                        horizontal_alignment="right")
    if note:
        foot.markdown(f'<div class="foot-note">{_glue(note)}</div>', unsafe_allow_html=True)
    return foot


def default_chart_context(units: str = "", windowed: bool = True) -> str:
    """The context line every chart panel gets for free: instrument · window.

    Read from session state rather than threaded through every call site,
    which is both less plumbing and strictly more correct — a context built
    from the same keys the command bar reads cannot disagree with it.

    ``windowed=False`` for panels the chart window does not frame (an edge
    graded over the whole history, today's driver snapshot): they used to
    print "6M" in their header like every other panel, a claim about the
    data on them that was false.
    """
    parts = [
        str(st.session_state.get("active_target", "") or "").upper(),
        str(st.session_state.get("tf_selected", "") or "") if windowed else "full history",
    ]
    if units:
        parts.append(units)
    return " · ".join(p for p in parts if p)


def panel_context(text: str) -> str:
    """The context line of a panel that is neither windowed nor the full history (today's weights, the last
    ten samples): the instrument and ``text``."""
    return " · ".join(p for p in (str(st.session_state.get("active_target", "") or "").upper(), text) if p)


#: What an IC is, wherever one is shown.
IC_HELP = ("How well the lean ranked the moves that followed (a rank correlation, IC): 0 = not at all, "
           "+1 = perfectly, below 0 = the wrong way round. Windows do not overlap. The ± is one standard "
           "error, how much of the figure can be chance: under two of them it is within noise.")


def render_chart_panel(
    fig,
    key: str,
    title: str = "",
    *,
    units: str = "",
    context: str | None = None,
    meta: str = "",
    chip: "tuple[str, str] | None" = None,
    footer: str = "",
    window: bool = False,
    windowed: bool = True,
) -> None:
    """Render a Plotly figure inside the shared panel chrome.

    The ONE way a chart reaches the screen in this app. Every call passes the
    same ``PLOTLY_CONFIG``, which is what removes the stock Plotly toolbar and
    its logo — previously eighteen of the app's charts shipped Plotly's own
    chrome, complete with a link out to plotly.com.

    ``title`` is normally EMPTY. Every chart in Tattva already sits under a
    ``render_section_header`` that names it and explains how to read it; a
    panel title would be that title again, four pixels lower. What the section
    header cannot say is which instrument and window the plot is actually
    drawn on, so that is what the panel header carries — supplied
    automatically from session state, with ``units`` appended.
    """
    from ui.theme import PLOTLY_CONFIG, fix_hover_formats   # local: avoids a circular import
    ctx = default_chart_context(units, windowed) if context is None else context
    with panel(key, title, context=ctx, meta=meta, chip=chip, footer=footer,
               window=window):
        fix_hover_formats(fig)
        st.plotly_chart(fig, width="stretch", key=f"chart-{key}", config=PLOTLY_CONFIG)


#: Calendar span of each chart window. Charts cut on calendar time (a 6M
#: window is six calendar months whatever the instrument's session count);
#: TIMEFRAME_TRADING_DAYS is the same windows in sessions, for the one path
#: that has no dates. Keyed identically — asserted — so the two cannot drift.
_WINDOW_MONTHS = {"3M": 3, "6M": 6, "1Y": 12, "2Y": 24}


def window_cutoff(last, tf: str | None):
    """First date shown under chart window ``tf`` ending at ``last``; None = all."""
    from core.config import TIMEFRAME_TRADING_DAYS
    assert set(_WINDOW_MONTHS) == set(TIMEFRAME_TRADING_DAYS), "window keys drifted"
    if not tf or tf not in _WINDOW_MONTHS or last is None or pd.isna(last):
        return None
    return pd.Timestamp(last) - pd.DateOffset(months=_WINDOW_MONTHS[tf])


def render_window_control(key: str = "window") -> None:
    """The chart-window selector, rendered inside a panel header.

    It used to sit in a toolbar strip docked under the command bar — page
    chrome, physically distant from the thing it changes. A control that
    reframes a chart belongs ON that chart, so it now renders in the panel
    header, right-aligned opposite the panel's context line.

    All charts on a page share one window, so exactly one panel per page
    carries the control (``render_chart_panel(..., window=True)``). It writes
    the shared ``tf_selected`` key that the page's series filtering reads.
    """
    from core.config import TIMEFRAME_TRADING_DAYS
    options = list(TIMEFRAME_TRADING_DAYS) + ["ALL"]
    if st.session_state.get("tf_selected") not in options:
        st.session_state["tf_selected"] = "6M"
    # The choice lives in a plain session key (tf_selected); each panel's control only shows it.
    # As the widget's own key, the choice was dropped on any page that does not draw the control
    # (Streamlit deletes the state of a widget a run does not reach, and keys a widget by page),
    # so a window picked on one page came back as the default after a visit to another. Each
    # panel's control now has its own key, starts from the choice and writes it back, and the
    # chosen segment cannot be clicked off.
    choice = st.session_state["tf_selected"]
    wkey = f"tf_{key}"

    st.session_state[wkey] = choice      # the lit segment pressed again gives None: it stays lit (no default: Streamlit then warns)

    def _sync() -> None:
        picked = st.session_state.get(wkey)
        if picked is not None:
            st.session_state["tf_selected"] = picked

    picked = st.segmented_control(
        "Window", options, key=wkey, label_visibility="collapsed", on_change=_sync,
        help="How far back the page shows, here and in every panel whose heading names the "
             "window. The engines always use the full history.",
    )
    if picked != choice:            # the chosen segment clicked off, or a stale state: show the choice
        del st.session_state[wkey]
        st.rerun()


def render_table_panel(
    df,
    key: str,
    title: str = "",
    *,
    units: str = "",
    context: str | None = None,
    meta: str = "",
    chip: "tuple[str, str] | None" = None,
    footer: str = "",
    window: bool = False,
    windowed: bool = True,
    actions=None,
    **table_kwargs,
) -> None:
    """Render a DataFrame inside the shared panel chrome.

    Same header anatomy — and the same ``units``/``context`` contract — as
    ``render_chart_panel``, deliberately, so a table and a chart sitting side
    by side are visibly the same kind of object.

    ``units`` MUST be declared here rather than left to ``**table_kwargs``:
    without it, every ``units=`` at a call site fell through to
    ``render_data_table``, which has no such parameter, and the page died with
    ``render_data_table() got an unexpected keyword argument 'units'``.
    Remaining kwargs still pass through to the table renderer.
    """
    ctx = default_chart_context(units, windowed) if context is None else context
    with panel(key, title, context=ctx, meta=meta, chip=chip, footer=footer, actions=actions,
               window=window):
        render_data_table(df, **table_kwargs)


def render_chip(label: str, tone: str = "neutral", *, as_html: bool = False) -> str | None:
    """Render (or return) a status chip — one badge system for the whole app.

    ``tone``: ``accent`` / ``success`` / ``danger`` / ``warning`` / ``info`` /
    ``neutral``. Used for analog-tier badges, session/freshness state, and
    any other "state in a word" reading (previously several one-off HTML
    blocks with their own colour logic). Pass ``as_html=True`` to get the raw
    ``<span>`` back for composition inside a larger ``st.markdown`` call
    (e.g. ``render_top_bar``) instead of rendering it standalone.
    """
    html = f'<span class="chip chip-{html_mod.escape(tone)}">{html_mod.escape(label)}</span>'
    if as_html:
        return html
    st.markdown(html, unsafe_allow_html=True)
    return None


def _figure(value) -> str:
    """A card's value, with its longest word's length: theme.css sets the row smaller when that would not fit."""
    text = str(value)
    longest = min(20, max((len(word) for word in text.split(" ")), default=0))
    return f'<h2 class="n{longest}" data-n="{longest}"><span>{html_mod.escape(text)}</span></h2>'


def render_metric_card(
    label: str,
    value: str,
    subtext: str = "",
    color_class: str = "neutral",
    tooltip: str = "",
    icon: str = "",
) -> None:
    """Render a terminal-styled metric card with optional tooltip.

    Args:
        label: Card label (rendered uppercase).
        value: Primary metric value.
        subtext: Optional secondary description below value.
        color_class: Semantic color — "neutral", "success", "danger", "warning", "info", "violet".
        tooltip: Optional hover explanation text.
        icon: Optional ICONS key — small icon inlined before the label.
    """
    tooltip_html = ""
    if tooltip:
        tooltip_html = (
            f'<div class="metric-tooltip" data-tooltip="{html_mod.escape(tooltip)}">'
            f'<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">'
            f'<circle cx="12" cy="12" r="10"/><path d="M9.09 9a3 3 0 0 1 5.83 1c0 2-3 3-3 3"/>'
            f'<line x1="12" y1="17" x2="12.01" y2="17"/></svg>'
            f'<span class="metric-tooltip-text">{html_mod.escape(tooltip)}</span>'
            f'</div>'
        )

    sub_metric_html = f'<div class="sub-metric">{_glue(html_mod.escape(subtext))}</div>' if subtext else ""
    icon_html = f'<span class="card-icon">{get_icon(icon, size=12)}</span> ' if icon else ""
    st.markdown(
        f'<div class="metric-card {html_mod.escape(color_class)}">'
        f'<span class="label">{icon_html}{_own_case(_glue(html_mod.escape(label)))}</span>'
        f"{_figure(value)}"
        f"{sub_metric_html}"
        f"{tooltip_html}"
        f"</div>",
        unsafe_allow_html=True,
    )


def render_kpi_strip(items: list[dict], *, max_cols: int = 5, key: str = "kpi-strip") -> None:
    """Lay out ``render_metric_card`` items in rows of at most ``max_cols``.

    Each item is the keyword set ``render_metric_card`` takes: ``label``,
    ``value``, and optionally ``subtext``/``color_class``/``tooltip``/
    ``icon``. Used for the Overview page's KPI row — caps row width so cards
    never squeeze past legibility (wraps to a second row instead of the
    6-wide layouts elsewhere in the app that get tight on narrow viewports).
    """
    if not items:
        return
    with st.container(key=key):
        for i in range(0, len(items), max_cols):
            row = items[i:i + max_cols]
            cols = st.columns(len(row), gap="small")
            for c, item in zip(cols, row):
                with c:
                    render_metric_card(
                        label=item.get("label", ""),
                        value=item.get("value", ""),
                        subtext=item.get("subtext", ""),
                        color_class=item.get("color_class", "neutral"),
                        tooltip=item.get("tooltip", ""),
                        icon=item.get("icon", ""),
                    )


def render_header(title: str, tagline: str) -> None:
    """Render the cold-start masthead.

    Stacked, not inline: the mark reads at display size on its own line and
    the tagline sits under it as a rule-delimited subtitle. Inline (the
    previous arrangement) the two competed for the same optical line and the
    mark ended up the same size as a section heading — which is what a
    masthead must not be, since it is the only thing on a cold-start screen
    that says what the application is.
    """
    head, tail = (title[:3], title[3:]) if len(title) > 3 else (title, "")
    st.markdown(
        f'<div class="premium-header">'
        f'<div class="title">{html_mod.escape(head)}'
        f'<span class="accent-ink">{html_mod.escape(tail)}</span></div>'
        f'<div class="tagline">{html_mod.escape(tagline)}</div>'
        f"</div>",
        unsafe_allow_html=True,
    )


def render_nav_brand(title: str = "TATTVA", tagline: str = "तत्त्व · Cross-Asset Valuation") -> None:
    """Render the control rail's brand block.

    The mark is split so the second half carries the accent — a product mark
    that is one flat colour reads as a heading, not as a mark. Left-aligned
    (not centred) because everything below it in the rail is left-aligned,
    and a centred mark over a left-aligned column is the single most common
    tell of a template.
    """
    head, tail = (title[:3], title[3:]) if len(title) > 3 else (title, "")
    own, _, what = tagline.partition(" · ")
    st.markdown(
        f'<div class="nav-brand">'
        f'<div class="mark">{html_mod.escape(head)}'
        f'<span class="accent-ink">{html_mod.escape(tail)}</span></div>'
        f'<div class="tagline"><span>{html_mod.escape(own)}</span><span class="what"> · {html_mod.escape(what)}</span></div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def _short(words: "str | tuple[str, str] | None") -> str:
    """A fact's shorter name, and shorter value, for the band alone: the bar itself does not show them."""
    label, value = words if isinstance(words, tuple) else (words, "")
    return "".join(f'<span class="{c}">{html_mod.escape(w)}</span>' for c, w in (("cb-short", label), ("cb-brief", value)) if w)


def render_top_bar(
    *,
    target: str = "",
    eyebrow: str = "Instrument",
    price: float | None = None,
    change_pct: float | None = None,
    status_label: str = "",
    status_tone: str = "neutral",
    meta: str = "",
    meta_items: "list[tuple[str, str]] | None" = None,
    open_strip: bool = False,
    band: "dict[str, str | tuple[str, str]] | None" = None,
    band_keep: bool = False,
) -> None:
    """Render the command bar — the first element on every page.

    Reading order left to right is *identity → value → trust*: which
    instrument, what it is worth, and whether the data behind that is
    current. Nothing renders above this bar; data-quality notices that used
    to sit on top of the page now hang below it in the notice rail, so the
    instrument is always the first thing on screen.

    ``target``/``price``/``change_pct`` describe the active instrument (omit
    price/change when unresolved, e.g. before the target column has loaded).
    ``status_label``/``status_tone`` render as one chip summarising freshness
    at a glance — the full explanation lives in the notice rail below.
    ``meta_items`` are the facts, two to six key/value pairs in a row of cells,
    the as-of date last; ``meta`` is the legacy single-caption form and is
    folded into them. Where each part stands at which width: theme.css, "TWO BANDS". ``open_strip=True`` leaves the bottom corners square
    for a ``toolbar_strip`` to dock flush underneath.

    ``band`` names the facts that go up with the headline value to the band over the page once this bar has scrolled away
    (theme.py, _BAND_JS), each with the shorter label it takes there ("" for its own), or that and a shorter value for a phone. ``band_keep``: the status is not
    about the data's age, so on a phone it does not take a fact's place.
    """
    instrument_html = ""
    if target:
        instrument_html = (
            f'<div class="cb-instrument">'
            f'<span class="eyebrow">{html_mod.escape(eyebrow)}</span>'
            f'<span class="sym">{_phrases(target)}</span>'
            f'</div>'
        )
    quote_html = ""
    if price is not None:
        # `change_pct` is in PERCENT POINTS (-0.42 == -0.42%), the same unit it
        # is printed in. It used to arrive as a fraction and be formatted with
        # "%.2f%%", so every sub-1% session — i.e. most of them — printed as
        # "0.00%". Flat band is a half basis point.
        chg = change_pct if change_pct is not None else 0.0
        chg_cls = "up" if chg > 0.005 else "down" if chg < -0.005 else "flat"
        arrow = "▲" if chg_cls == "up" else "▼" if chg_cls == "down" else "▬"
        # Arrow carries the sign, so the number is unsigned — "▼ 0.42%", not
        # "▼ -0.42%". Direction is stated twice (glyph + colour) and never by
        # colour alone, for red/green deficiency.
        chg_html = (
            f'<span class="chg {chg_cls}">{arrow} {abs(chg):.2f}%</span>'
            if change_pct is not None else ""
        )
        quote_html = (
            f'<div class="cb-quote"><span class="px">{price:,.2f}</span>{chg_html}</div>'
        )

    items = list(meta_items or [])
    band = band or {}
    if meta:
        items.append(("As of", meta.replace("As of ", "")))
    meta_html = "".join(
        f'<div class="cb-meta{" lead" * (k in band)}"><span class="k">{html_mod.escape(str(k))}</span>'
        f'{_short(band.get(k))}'
        f'<span class="v">{_phrases(v)}</span></div>'
        for k, v in items if v
    )
    chip_html = render_chip(status_label, status_tone, as_html=True) if status_label else ""
    status_html = f'<div class="cb-status">{chip_html}</div>' if chip_html else ""
    facts_html = f'<div class="cb-facts of{meta_html.count("cb-meta")}">{meta_html}</div>' if meta_html else ""
    open_cls = " open" if open_strip else ""
    st.markdown(
        f'<div class="command-bar{open_cls}{" keep" * band_keep}"><div class="cb-in">'
        f'<div class="cb-head">'
        f'<div class="cb-brand"><span class="mark">TAT<span class="accent-ink">TVA</span></span>'
        f'<span class="sub">तत्त्व</span></div>'
        f'{instrument_html}{quote_html}'
        f'{status_html}'
        f'</div>'
        f'{facts_html}'
        f'</div></div>',
        unsafe_allow_html=True,
    )


def render_notice_rail(notices: "list[dict] | None") -> None:
    """Render queued data-quality notices as a compact rail under the chrome.

    Each notice is ``{"kind": "warning"|"info", "title": str, "body": str}``.
    These used to render as full-width boxes at the very top of the page —
    three of them (stale source, partial session, carried-forward
    predictors) pushed the instrument itself below the fold, so on exactly
    the days the data most needed scrutiny the interface led with an apology
    instead of a price. One row each, severity on the left rule, title and
    explanation on one line: same information, a third of the vertical cost,
    and now BELOW the thing it qualifies rather than above it.
    """
    if not notices:
        return
    rows = "".join(
        f'<div class="notice {html_mod.escape(n.get("kind", "info"))}">'
        f'<div class="n-title">{html_mod.escape(n.get("title", ""))}</div>'
        f'<div class="n-body">{n.get("body", "")}</div>'
        f'</div>'
        for n in notices
    )
    st.markdown(f'<div class="notice-rail">{rows}</div>', unsafe_allow_html=True)


def render_rail_readout(rows: "list[tuple[str, str, str]]") -> None:
    """Render the rail's session readout — ``(label, value, tone)`` rows.

    ``tone`` is "" / "accent" / "long" / "short" / "caution". Values are
    right-aligned and tabular so a changed number is seen rather than read.
    """
    if not rows:
        return
    body = "".join(
        f'<div class="row"><span class="k">{html_mod.escape(str(k))}</span>'
        f'<span class="v {html_mod.escape(tone)}">{html_mod.escape(str(v))}</span></div>'
        for k, v, tone in rows
    )
    st.markdown(f'<div class="rail-readout">{body}</div>', unsafe_allow_html=True)


#: Instruments on the tape, in reading order: the broad risk complex, then
#: rates, then the dollar, then the commodity and volatility poles. Ordered
#: by what a desk checks first rather than alphabetically — a tape is scanned
#: peripherally, and a familiar running order is what makes that possible.
TICKER_INSTRUMENTS: tuple[str, ...] = (
    "US Large Cap (S&P 500)", "US Nasdaq 100", "US Small Cap (Russell 2000)",
    "Global Equity (ACWI)", "Japan Equity (EWJ)", "Eurozone Equity (EZU)",
    "Emerging Markets Equity", "India Equity",
    "US 10-Year Treasury Yield", "US Treasury Long (20Y+)",
    "US Corporate Investment Grade", "US High Yield Corporate",
    "Dollar Index", "EUR/USD", "USD/JPY", "USD/INR",
    "Gold", "Silver", "Copper", "Crude Oil", "Brent Crude", "Natural Gas",
    "Broad Commodity Index (DBC)", "Equity Volatility (VIX)",
)


#: Display-name overrides for the tape. Used only where the yfinance ticker
#: is not what a desk would call the instrument (a futures root with an "=F"
#: suffix, an index with a caret) — everywhere else the real ticker is the
#: right label, because that is what a tape shows.
_TAPE_ALIAS: dict[str, str] = {
    "GC=F": "GOLD", "SI=F": "SILVER", "HG=F": "COPPER", "PL=F": "PLAT",
    "CL=F": "WTI", "BZ=F": "BRENT", "NG=F": "NATGAS",
    "^VIX": "VIX", "^MOVE": "MOVE", "^TNX": "US10Y", "^TYX": "US30Y",
    "^FVX": "US5Y", "^IRX": "US3M",
    "DX-Y.NYB": "DXY", "EURUSD=X": "EURUSD", "JPY=X": "USDJPY",
    "INR=X": "USDINR", "CNY=X": "USDCNY",
}


def _tape_symbol(column: str) -> str:
    """Ticker for a macro column, as a tape would print it.

    Resolves the display name back through the config maps to its real symbol
    — "US Nasdaq 100" prints as QQQ, not as a name truncated mid-word. Falls
    back to a word-boundary-safe abbreviation for anything unmapped (a
    Google-Sheet series, a user column), because cutting "US Nasdaq 100" to
    "US Nasdaq 10" is worse than showing fewer words.
    """
    try:
        from core.config import (COMMODITY_TARGETS, GLOBAL_MACRO_MAP,
                                 MACRO_SYMBOLS_YF)
        lookup = {**GLOBAL_MACRO_MAP, **MACRO_SYMBOLS_YF, **COMMODITY_TARGETS}
    except Exception:
        lookup = {}
    tkr = lookup.get(column)
    if tkr:
        if tkr in _TAPE_ALIAS:
            return _TAPE_ALIAS[tkr]
        # Strip exchange suffixes (.NS/.L/.TO) and index carets for display.
        clean = tkr.lstrip("^").split(".")[0].replace("=X", "").replace("=F", "")
        if clean:
            return clean.upper()[:10]
    # Unmapped: prefer a trailing parenthetical, else whole words up to 12 chars.
    if "(" in column and column.rstrip().endswith(")"):
        return column.split("(")[-1].rstrip(")")[:10].upper()
    out = ""
    for word in column.split():
        if len(out) + len(word) + 1 > 12:
            break
        out = f"{out} {word}".strip()
    return (out or column[:12]).upper()


def render_ticker(frame, instruments: tuple[str, ...] = TICKER_INSTRUMENTS,
                  seconds_per_item: float = 3.6) -> None:
    """Render the running tape from the already-fetched macro panel.

    No additional network call: the panel behind the valuation engine already
    holds every one of these instruments, so the tape is a view of the data the
    run is using rather than a second, possibly disagreeing, source.

    The track is emitted TWICE and animated to -50%, which is what makes the
    loop seamless — at the moment the first copy leaves the viewport the second
    is exactly where the first began. Duration scales with item count so the
    scroll speed stays constant no matter how many instruments are listed;
    a tape that accelerates as you add symbols is unreadable.

    Direction is carried by an arrow glyph as well as by colour. Roughly 8% of
    men have red/green colour deficiency, and the sign of a move is the one
    reading here that must never be ambiguous.
    """
    if frame is None or not len(frame):
        return
    cols = [c for c in instruments if c in getattr(frame, "columns", ())]
    if not cols:
        return

    if len(frame) < 2:
        return
    # Each instrument's last two PRINTS, not the frame's last two rows. A market
    # that did not trade is carried forward in the frame, so on a holiday the
    # whole tape read 0.00%. Twenty rows reach past any closure.
    from data.fetcher import unpack_mask
    tail = frame[cols].tail(20)
    mask = unpack_mask((frame.attrs or {}).get("printed"), frame.index)
    if mask is not None:
        tail = tail.where(mask.reindex(columns=cols, fill_value=True).tail(20))

    items: list[str] = []
    for c in cols:
        prints = pd.to_numeric(tail[c], errors="coerce").dropna()
        if len(prints) < 2:
            continue
        p1, p0 = float(prints.iloc[-1]), float(prints.iloc[-2])
        if not (np.isfinite(p1) and np.isfinite(p0)) or p0 == 0:
            continue
        chg = (p1 / p0 - 1.0) * 100.0
        cls, arrow = (("up", "▲") if chg > 0.005 else
                      ("down", "▼") if chg < -0.005 else ("flat", "•"))
        sym = _tape_symbol(c)
        px = f"{p1:,.2f}" if abs(p1) < 10000 else f"{p1:,.0f}"
        items.append(
            f'<span class="tt-item">'
            f'<span class="tt-sym">{html_mod.escape(sym)}</span>'
            f'<span class="tt-px">{px}</span>'
            f'<span class="tt-chg {cls}" data-arrow="{arrow}">{abs(chg):.2f}%</span>'
            f'</span><span class="tt-sep">|</span>'
        )
    if not items:
        return

    run = "".join(items)
    duration = max(40.0, len(items) * float(seconds_per_item))
    st.markdown(
        f'<div class="ticker" role="marquee" aria-label="Macro tape, each market at its last session">'
        f'<details class="tt-hold"><summary aria-label="Pause the tape" title="Pause the tape"></summary></details>'
        f'<div class="tt-track" style="--tt-duration:{duration:.0f}s">{run}<span class="tt-copy" aria-hidden="true">{run}</span></div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_empty_state(
    title: str,
    body: str,
    *,
    eyebrow: str = "",
    action_label: str = "",
) -> None:
    """Render a professional, icon-free empty/degraded state.

    One system for every "nothing to show yet" moment in the app — cold
    start (no data loaded), "no weights yet", "no usable precedent", short-
    history guards — rather than each tab hand-rolling its own notice.
    ``body`` may carry simple inline HTML (``<strong>``, line breaks), same
    convention as ``render_interpretation_card``. ``action_label`` is a short
    hint at what to do next (e.g. "Pick a target in the sidebar, then Run
    Analysis"), not a real button — the actual control lives wherever it
    already does (sidebar, etc.); this just points at it.
    """
    eyebrow_html = f'<div class="es-eyebrow">{html_mod.escape(eyebrow)}</div>' if eyebrow else ""
    action_html = f'<div class="es-action">{html_mod.escape(action_label)}</div>' if action_label else ""
    st.markdown(
        f'<div class="empty-state">'
        f'{eyebrow_html}'
        f'<div class="es-title">{html_mod.escape(title)}</div>'
        f'<div class="es-body">{body}</div>'
        f'{action_html}'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_info_box(title: str, content: str, color: str = "cyan") -> None:
    """Render an info box. ``color`` is applied as a modifier class (cyan / amber /
    emerald / rose / violet) so callers can theme it; was previously ignored."""
    st.markdown(
        f'<div class="info-box {html_mod.escape(color)}">'
        f"<h4>{html_mod.escape(title)}</h4>"
        f"<p>{_glue(html_mod.escape(content))}</p>"
        f"</div>",
        unsafe_allow_html=True,
    )


def render_interpretation_card(
    title: str,
    body: str,
    color: str = "neutral",
) -> None:
    """Render a state-aware interpretation card — terminal readout style.

    Args:
        title: Short state label (e.g. "NEUTRAL", "STRONG OVERSOLD").
        body: One-paragraph explanation (raw HTML allowed — caller is trusted).
        color: Semantic color — "neutral", "success", "danger", "warning", "info".
    """
    st.markdown(
        f'<div class="interp-card {html_mod.escape(color)}">'
        f'<div class="interp-title">{html_mod.escape(title)}</div>'
        f'<div class="interp-body">{body}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


# (``render_nishkarsh_signal_card`` lived here. It was a thin wrapper that
# called build_hero_verdict with a signature three rewrites out of date, had no
# callers anywhere in the app, and would have raised TypeError if one had
# appeared.)


# ── Data-table styling tokens ──────────────────────────────────────────
# render_data_table renders into an isolated components.v1.html iframe, which
# does NOT inherit the app's CSS variables — so the theme values it needs are
# mirrored here as literals, in BOTH a dark and light set. Any change to the
# corresponding --token in theme.css/ui.theme.LIGHT_TOKENS has to be made
# here too; there is no way around that while the table lives in an iframe,
# and a stale colour here is the visible symptom. Header rule/hover use the
# primary ACCENT (not amber — amber is caution/warning only in this system).
_TABLE_TOKENS_DARK = {
    "ink_primary":   "#E1E7F0",   # --ink
    "ink_tertiary":  "#B0B9C6",   # --ink-tertiary
    "border":        "rgba(255, 255, 255, 0.14)",   # --line
    "border_subtle": "rgba(255, 255, 255, 0.07)",   # --line-faint
    "accent":        "#9DBDF9",   # --accent
    "emerald":       "#5CDDBB",   # --long   (positive numeric cells)
    "rose":          "#F4A39C",   # --short  (negative numeric cells)
    "accent_border": "rgba(157, 189, 249, 0.34)",
    "accent_hover":  "rgba(157, 189, 249, 0.08)",
    "row_odd":       "rgba(255, 255, 255, 0.015)",
    "row_even":      "transparent",
    "surface_a":     "#1C2025",   # --surface-1
    "surface_b":     "#1C2025",
    "header_a":      "#262B32",   # --surface-2
    "header_b":      "#262B32",
}
_TABLE_TOKENS_LIGHT = {
    "ink_primary":   "#141920",   # --ink
    "ink_tertiary":  "#444E5B",   # --ink-tertiary
    "border":        "rgba(15, 23, 42, 0.18)",   # --line
    "border_subtle": "rgba(15, 23, 42, 0.08)",   # --line-faint
    "accent":        "#114C8C",   # --accent
    "emerald":       "#07594A",   # --long   (positive numeric cells)
    "rose":          "#8A1F3B",   # --short  (negative numeric cells)
    "accent_border": "rgba(17, 76, 140, 0.34)",
    "accent_hover":  "rgba(17, 76, 140, 0.08)",
    "row_odd":       "rgba(15, 23, 42, 0.022)",
    "row_even":      "transparent",
    "surface_a":     "#FFFFFF",   # --surface-1
    "surface_b":     "#FFFFFF",
    "header_a":      "#F3F5F8",   # --surface-2
    "header_b":      "#F3F5F8",
}


def _table_tokens() -> dict:
    """Active-theme token set for the iframe-isolated data table."""
    return _TABLE_TOKENS_LIGHT if st.session_state.get("theme") == "light" else _TABLE_TOKENS_DARK

#: Webfont the iframe must import for itself, for the same isolation reason.
_TABLE_FONTS = ("https://fonts.googleapis.com/css2?"
                "family=JetBrains+Mono:wght@400..700&display=swap")

#: The signs those files leave out, ₹ among them: the page's own block (ui/theme.css, SIGNS).
_TABLE_SIGNS = _re.search(r"/\* SIGNS.*?\*/(.*?)/\* end of SIGNS", Path(__file__).with_name("theme.css").read_text(encoding="utf-8"), _re.S)[1]


# ═══════════════════════════════════════════════════════════════════════
#  THE VERDICT — a valuation state, and a call only where one is licensed
# ═══════════════════════════════════════════════════════════════════════
#
# Mūla says where the target sits against the cross-section: cheap, fair or
# rich. That state is always shown. Whether it may be called a BUY or a SELL is
# a separate question with a measured answer — the pooled record of that call,
# as issued, for the target's asset class (core.trust). Where the record does
# not support the call, the page says so and prints the record.
#
# The six readings under the state are evidence, shown with their numbers.
# They are not multiplied into a score: graded on past claims, their product
# did not separate good calls from bad, so presenting it as conviction would
# claim a calibration it does not have.

from core.semantics import (CLAIM_SIGMA as _CLAIM_SIGMA,  # noqa: E402
                            DEEP_SIGMA as _DEEP_SIGMA, claim_direction as _claim_direction)
from core.trust import LICENCE_T as _LICENCE_T, licence as _licence, licence_t as _licence_t  # noqa: E402
from convergence.intelligence import EVIDENCE_T as _EVIDENCE_T  # noqa: E402


def _gate(value: float, lo: float, hi: float) -> float:
    """Map a reading onto [0, 1] for its bar: ``lo`` empty, ``hi`` full."""
    if value is None or not np.isfinite(value):
        return 0.5
    if hi == lo:
        return 1.0
    return float(np.clip((value - lo) / (hi - lo), 0.02, 1.0))


#: Display names of the evidence rows, in order.
GATE_TITLES = {
    "mispricing": "Mispricing", "reversion": "Reversion", "cross_section": "Cross-section",
    "convergence": "Convergence", "edge": "Record", "precedent": "Precedent",
}

#: How an asset class is named in a sentence.
CLASS_WORDS = {"commodity": "commodities", "fx": "currencies", "crypto": "crypto",
               "india_index": "Indian equities", "us_index": "US equities"}


def edge_periods(edge: dict | None) -> tuple[int, int]:
    """``(positive, scored)`` periods of an edge read."""
    e = edge or {}
    blocks = [b for b in (e.get("blocks") or [])
              if b.get("ic") is not None and np.isfinite(b.get("ic"))]
    scored = int(e.get("scored_blocks", len(blocks)) or 0)
    return int(e.get("positive_blocks", 0) or 0), scored


def edge_tier(ic: float | None, se: float | None = None) -> tuple[str, str]:
    """``(tier, chip)`` for a walk-forward IC — the one scale every page uses.

    Graded against its own standard error, never by size alone: with 100–300
    non-overlapping calls the 1-SE band is ±0.06–0.10, so an IC of +0.07 is
    noise that a fixed "≥ 0.05 = modest edge" cut-off used to paint green.
    ``measured`` / ``negative`` need ``EVIDENCE_T`` standard errors either side
    of zero — the same bar every measured reading in the Read has to clear.
    Without an SE the read is ``unproven`` whatever its size.
    """
    if ic is None or not np.isfinite(ic):
        return "uncalibrated", "NO READ"
    try:
        se = float(se)
    except (TypeError, ValueError):
        se = float("nan")
    if not np.isfinite(se) or se <= 0:
        return "unproven", "NOT GRADED AGAINST NOISE"
    t = ic / se
    if t >= _EVIDENCE_T:
        return "measured", "MEASURED EDGE"
    if t <= -_EVIDENCE_T:
        return "negative", "MEASURED NEGATIVE"
    return "noise", "WITHIN NOISE"


#: Tone of an edge tier wherever an IC is shown.
EDGE_TONE = {"measured": "success", "negative": "danger"}


def _f(d: dict | None, key: str, default=None):
    """A finite float from a dict, else ``default``."""
    try:
        v = float((d or {}).get(key))
    except (TypeError, ValueError):
        return default
    return v if np.isfinite(v) else default


def ordinal_percentile(p: float | None) -> str:
    """``"91st percentile"`` for a share in [0, 1]; ``""`` when missing."""
    if p is None or not np.isfinite(p):
        return ""
    n = int(round(float(p) * 100))
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix} percentile"


def _tone(value: float) -> str:
    return "supports" if value >= 0.75 else "against" if value < 0.35 else "neutral"


def _shown_t(side: dict | None) -> float | None:
    """The t a record is shown with: the one the gate reads, the smaller of the pooled
    and the date-clustered (``core.trust.licence_t``). A single target's own record has
    only the one."""
    lt = _licence_t(side)
    return lt if lt is not None else _f(side, "t")


def record_sentence(side: dict | None, what: str) -> str:
    """One sentence for a pooled or per-target call record."""
    n = int((side or {}).get("n_claims", 0) or 0)
    hit, base, ex = (_f(side, k) for k in ("hit", "base", "excess_bps"))
    t = _shown_t(side)
    if not n or hit is None or base is None:
        return f"No graded {what} yet."
    return (f"{what[0].upper() + what[1:]} hit {hit:.1f}% against {base:.1f}% for the same "
            f"direction on any day, over {n:,} claims"
            + (f" ({ex:+.0f} bps per claim in excess of holding, t {t:+.2f})."
               if ex is not None and t is not None else "."))


def build_hero_verdict(
    *,
    mula: dict,
    swayam_breadth: dict | None,
    call: dict | None,
    class_record: dict | None,
    precedent: dict | None,
    precedent_skill: dict | None = None,
    horizon_days: int = 10,
    min_precedent_n: int = 8,
    read: dict | None = None,
    mask_inferred: bool = False,
    live: dict | None = None,
) -> dict:
    """The verdict: a valuation state, whether a call is licensed, and the evidence.

    ``mula`` is ``MulaEngine.get_current_signal()``; ``call`` is this target's
    own as-issued record (``convergence.intelligence.call_record``);
    ``class_record`` the pooled record of its asset class
    (``core.trust.class_record``); ``precedent`` the base-rate summary and
    ``precedent_skill`` the matcher's own walk-forward at the horizon;
    ``read`` what followed past reads on this target
    (``convergence.intelligence.read_record``). A reading's tone comes from
    that measured record, never from its own value: it shows as helping or
    hurting only when claims made with it and against it differ by
    ``EVIDENCE_T`` standard errors (``t_diff``).

    Returns ``{signal, signal_class, direction, valuation, licensed, record,
    action, headline, followed, context, limit, evidence, caveat, trust,
    horizon_days}``.
    ``signal`` is BUY / SELL only when the called side of the class record is
    licensed (``core.trust.licence``: its backtest clears AND ``live``, the
    live record's judgement of that class and side, confirms it); otherwise it
    is the state word, and a side whose backtest clears but whose live record
    has not confirmed it is said to be pending.
    Pure data in and out — see tests/test_hero_verdict.py.
    """
    h = int(horizon_days)
    fvo = _f(mula, "fvo")
    pct = (_f(mula, "pct_mispricing", 0.0) or 0.0) * 100.0
    dir_ = _claim_direction(fvo)
    direction = "bullish" if dir_ > 0 else "bearish" if dir_ < 0 else "neutral"
    verb = "cheap" if dir_ > 0 else "rich" if dir_ < 0 else "fairly valued"
    side = "below" if pct < 0 else "above"

    # ── Is the call licensed? ───────────────────────────────────────────
    side_key = "long" if dir_ > 0 else "short"
    side_rec = (class_record or {}).get(side_key) if dir_ else None
    gate = _licence(side_rec, live) if dir_ else "no"
    licensed, pending = gate == "licensed", gate == "pending"
    cls_word = CLASS_WORDS.get((class_record or {}).get("asset_class"), "this asset class")
    call_word = "buy" if dir_ > 0 else "sell"

    rows: list[dict] = []

    def _add(name, value, label, detail, tone=None):
        rows.append({"name": name, "title": GATE_TITLES[name], "value": float(value),
                     "tone": tone or _tone(float(value)), "label": label, "detail": detail})

    rd = read or {}

    def _measured(key: str, bucket: str | None, what: str) -> tuple[float, str, str]:
        """``(bar, tone, sentence)`` for a reading, from its measured split."""
        c = rd.get(key)
        if not c:
            return 0.5, "neutral", "Not yet graded on this target."
        w, a = c.get("with") or {}, c.get("against") or {}

        def _part(sd, name):
            n = int(sd.get("n_claims", 0) or 0)
            ex, se = _f(sd, "excess_bps"), _f(sd, "se_bps")
            if not n or ex is None:
                return f"{name}: no claims"
            return f"{name}: {n:,} claims, {ex:+.0f}" + (f" ± {se:.0f}" if se is not None else "") + " bps"
        sentence = (f"Graded on this target ({what}) — {_part(w, 'with')}; {_part(a, 'against')}, "
                    f"per claim in excess of holding.")
        td = _f(c, "t_diff")
        if td is not None:
            sentence += f" Difference t {td:+.2f}."
        # The tone answers "does this reading CHANGE how the claim goes?" — the
        # difference between claims made with and against it — never the
        # bucket's own t. A bucket's t mostly restates the call's overall record
        # (Bitcoin's "blocks agree" bucket was t −2.9 because Bitcoin's claims
        # lose either way, t_diff −0.2), which the Record row already reports.
        if td is None or not dir_ or bucket not in ("with", "against"):
            return 0.5, "neutral", sentence
        t_cur = td if bucket == "with" else -td
        tone = ("supports" if t_cur >= _EVIDENCE_T else
                "against" if t_cur <= -_EVIDENCE_T else "neutral")
        return _gate(t_cur, -_EVIDENCE_T, _EVIDENCE_T), tone, sentence

    # ── 1. Is it mispriced at all? ──────────────────────────────────────
    if fvo is None:
        _add("mispricing", 0.02, "no valuation",
             "Mūla has published no valuation yet for this instrument.")
    elif dir_ == 0:
        _add("mispricing", _gate(abs(fvo), _CLAIM_SIGMA, _DEEP_SIGMA), "within noise",
             f"{abs(pct):.1f}% {side} fair value, {fvo:+.2f} — inside the normal "
             f"day-to-day noise of price around fair value (±{_CLAIM_SIGMA:.1f}).", tone="info")
    else:
        _add("mispricing", _gate(abs(fvo), _CLAIM_SIGMA, _DEEP_SIGMA), f"{abs(fvo):.2f} {verb}",
             f"{abs(pct):.1f}% {side} the level the macro cross-section implies "
             f"({fvo:+.2f} on the gap's scale). The size of a gap is a reading, not a forecast.",
             tone="info")

    # ── 2. Does PRICE close the gap? ────────────────────────────────────
    rev = _f(mula, "mr_prob")
    w_led = (_f(mula, "w_valuation", 0.0) or 0.0) + (_f(mula, "w_full", 0.0) or 0.0)
    kappa, hl = _f(mula, "mula_kappa"), _f(mula, "mula_half_life")
    clo = ((rd.get("closure") or {}).get(side_key if dir_ else "all") or {})
    clo_txt = ""
    if int(clo.get("n", 0) or 0) and _f(clo, "narrowed_pct") is not None:
        ps = _f(clo, "price_share")
        clo_txt = (f" Over the {int(clo['n']):,} past {verb if dir_ else 'claim'} sessions on this target "
                   f"the gap narrowed within {h} sessions {clo['narrowed_pct']:.0f}% of the time"
                   + ("; on average it did not close." if ps is None else
                      f"; price moved away from fair value on average, so fair value did all of the "
                      f"closing (price share {ps:.0f}%)." if ps < 0 else
                      f"; price did {ps:.0f}% of that closing and fair value the rest." if ps < 100 else
                      f"; price did all of the closing (price share {ps:.0f}%).")
                   )
    if rev is None:
        _add("reversion", 0.5, "not read yet",
             "The error-correction layer has not accumulated enough history to read." + clo_txt,
             tone="neutral")
    else:
        bucket = "with" if rev >= 0.8 else "against" if rev < 0.55 else None
        bits = []
        if kappa is not None:
            bits.append(f"Price closes {kappa:+.4f} of the gap per session"
                        + (f" (half of it in {hl:.0f})" if hl is not None and hl < 2000 else ""))
        bits.append(f"P(price-side reversion) {rev:.0%}")
        bits.append(f"forecasts that use the gap carry {w_led:.0%} of the weight")
        bar, tone, sent = _measured("reversion", bucket, "P ≥ 80% vs < 55%")
        _add("reversion", bar, f"P(reverts) {rev:.0%}",
             "; ".join(bits) + "." + clo_txt + " " + sent, tone=tone)

    # ── 3. Does the cross-section agree on the sign? ────────────────────
    xs = _f(mula, "xs_consistency")
    if xs is None:
        _add("cross_section", 0.5, "no cross-section read",
             "The refits without each asset-class block are missing for this session.", tone="neutral")
    else:
        bucket = "with" if xs >= 0.75 else "against" if xs < 0.5 else None
        bar, tone, sent = _measured("cross_section", bucket, "agreement ≥ 0.75 vs < 0.5")
        _add("cross_section", bar,
             ("nothing to confirm" if dir_ == 0 else
              "blocks agree" if xs >= 0.75 else
              "blocks split" if xs >= 0.5 else "blocks disagree"),
             f"How far refits without each asset-class block agree on the gap's sign, over recent "
             f"sessions: {xs:.2f} (1 = all, 0 = evenly split). " + sent, tone=tone)

    # ── 4. Do the instrument's own internals lean the same way? ─────────
    if swayam_breadth:
        os_ = float(swayam_breadth.get("oversold_pct", 0.0) or 0.0)
        ob_ = float(swayam_breadth.get("overbought_pct", 0.0) or 0.0)
        net = (os_ - ob_) / 100.0
        aligned = net * dir_ if dir_ else abs(net)
        bucket = ("with" if aligned > 0.1 else "against" if aligned < -0.1 else None) if dir_ else None
        bar, tone, sent = _measured("convergence", bucket, "aligned > +10 points vs < −10 points")
        when = swayam_breadth.get("asof")
        when_txt = f" on {pd.Timestamp(when):%d %b %Y}" if when is not None and pd.notna(when) else ""
        _add("convergence", bar,
             ("nothing to confirm" if dir_ == 0 else
              "Swayam aligned" if aligned > 0.1 else
              "Swayam opposed" if aligned < -0.1 else "Swayam split"),
             f"Swayam net breadth {net:+.0%}{when_txt} ({os_:.0f}% of views oversold, "
             f"{ob_:.0f}% overbought). " + sent, tone=tone)
    else:
        _add("convergence", 0.5, "no Swayam read",
             "Swayam produced no breadth for the valuation's session.", tone="neutral")

    # ── 5. What has this call been worth? ───────────────────────────────
    own = (call or {}).get(side_key) if dir_ else call
    t_cls = _shown_t(side_rec if dir_ else class_record)
    if dir_ and side_rec:
        label = "licensed" if licensed else "live record pending" if pending else "not licensed"
    elif class_record:
        label = "nothing to grade"
    else:
        label = "no record"
    _add("edge", _gate(t_cls, -_LICENCE_T, _LICENCE_T) if t_cls is not None else 0.5, label,
         record_sentence(side_rec if dir_ else class_record,
                         f"{call_word + ' ' if dir_ else ''}claims in {cls_word}")
         + " " + record_sentence(own, "on this target they"),
         # Coloured by the rule the foot states: two standard errors, either way.
         tone=("neutral" if t_cls is None or not dir_ else
               "supports" if t_cls >= _EVIDENCE_T else "against" if t_cls <= -_EVIDENCE_T else "neutral"))

    # ── 6. Did it pay the last times this state occurred? ───────────────
    # Every base rate is read against the target's own drift over the same
    # pool: "68% rose" on an instrument whose every window rose 65% of the
    # time is drift, not precedent. The matcher earns a say only when its
    # walk-forward beats assuming that drift by EVIDENCE_T standard errors
    # (analytics.analogs.analog_skill_by_horizon). Audited Dec 2026: no
    # target clears it, and the share of analogs that rose was uncalibrated
    # (25% said → 58% rose; 88% said → 54% rose).
    p_n = _f(precedent, "n_eff", 0.0) or 0.0
    p_pos = _f(precedent, "positive_pct")
    p_base = _f(precedent, "base_positive_pct")
    p_h = int((precedent or {}).get("horizon", h) or h)
    usable = bool((precedent or {}).get("usable", True))
    sk_edge, sk_n = _f(precedent_skill, "edge"), int((precedent_skill or {}).get("n", 0) or 0)
    sk_t, sk_base, sk_hit = (_f(precedent_skill, "edge_t"), _f(precedent_skill, "base"),
                             _f(precedent_skill, "hit"))
    skilled = sk_t is not None and sk_t >= _EVIDENCE_T and sk_n >= 20
    if precedent and usable and p_n >= min_precedent_n and p_pos is not None:
        base_txt = (f"{p_pos:.0f}% of the closest analogs rose over the next {p_h} sessions"
                    + (f", against {p_base:.0f}% of every {p_h}-session window on this target"
                       if p_base is not None else "")
                    + f" (≈{p_n:.0f} effective episodes; median "
                    f"{(_f(precedent, 'median', 0.0) or 0.0):+.2f}%).")
        if not skilled:
            why = (f"in walk-forward it called direction right {sk_hit:.0f}% of the time against "
                   f"{sk_base:.0f}% for simply assuming the target's own drift "
                   f"({sk_edge:+.1f} points, t {sk_t:+.2f}, {sk_n} windows)"
                   if sk_hit is not None and sk_base is not None and sk_t is not None and sk_n
                   else "it has too few completed windows to grade")
            _add("precedent", 0.5, "matcher unproven",
                 f"{base_txt} The matcher has not beaten drift at this horizon: {why}.", tone="neutral")
        else:
            exc = (p_pos - p_base) if p_base is not None else (p_pos - 50.0)
            agree = 0.5 + (exc / 100.0) * (1 if dir_ > 0 else -1 if dir_ < 0 else 0)
            label = ("nothing to test" if dir_ == 0 else
                     "precedent agrees" if agree > 0.55 else
                     "precedent disagrees" if agree < 0.45 else "precedent split")
            _add("precedent", _gate(agree, 0.35, 0.65), label,
                 base_txt + f" The matcher has beaten drift here (t {sk_t:+.2f}).",
                 tone=("supports" if agree > 0.55 else "against" if agree < 0.45 else "neutral")
                 if dir_ else "neutral")
    else:
        why = str((precedent or {}).get("note") or "").strip()
        _add("precedent", 0.5, "no usable precedent",
             why if why else f"The matches are worth ≈{p_n:.0f} equally close ones, and {min_precedent_n:.0f} are needed.",
             tone="neutral")

    # ── The word ────────────────────────────────────────────────────────
    state = str((mula or {}).get("valuation_state") or "").upper()
    if fvo is None:
        signal, level, label, prose = "NO VALUATION", "novaluation", "NO CALL", "nothing has been valued yet"
        headline = "No valuation has been published for this instrument yet."
        limit = "There is nothing to call until Mūla publishes a valuation."
    elif dir_ == 0:
        signal, level, label, prose = "FAIR", "noclaim", "NO CALL", "fairly valued — nothing to act on"
        headline = (f"Fair: {abs(pct):.1f}% {side} fair value, within half a typical "
                    f"session's miss of it ({fvo:+.2f}).")
        limit = (f"No directional claim: the gap is within ±{_CLAIM_SIGMA:.1f} of its one-session "
                 f"spread.")
    elif licensed:
        signal = "BUY" if dir_ > 0 else "SELL"
        level, label, prose = "licensed", "GRADED CALL", "the class record supports this call"
        headline = (f"{signal} — {abs(pct):.1f}% {verb} versus the level the macro "
                    f"cross-section implies.")
        limit = record_sentence(side_rec, f"{call_word} claims in {cls_word}")
    else:
        signal = "CHEAP" if dir_ > 0 else "RICH"
        level, label, prose = "unlicensed", "NO GRADED CALL", "the record does not support acting on it"
        headline = (f"{state.title() or signal.title()}: {abs(pct):.1f}% {side} the level the macro "
                    f"cross-section implies ({fvo:+.2f}). No {call_word} call is issued.")
        if pending:
            lv = live or {}
            have, t_live = _f(lv, "n_independent"), _f(lv, "t_live")
            limit = (record_sentence(side_rec, f"{call_word} claims in {cls_word}")
                     + f" The backtest clears the bar (t {_licence_t(side_rec):.2f} ≥ {_LICENCE_T:.1f}); "
                     + "a call is printed once the live record confirms it"
                     + (f" ({have:.1f} independent closing calls of {int(lv.get('needed', 0))} needed; "
                        + (f"live t {t_live:+.2f} of {float(lv.get('needed_t', 0)):+.1f} needed"
                           if t_live is not None else "no live t yet")
                        + (", and its hit rate is below the backtest's" if lv.get("status") == "below" else "")
                        + ")." if have is not None else
                        " (no live record is kept here)."))
        elif side_rec and int(side_rec.get("n_claims", 0) or 0):
            limit = (record_sentence(side_rec, f"{call_word} claims in {cls_word}")
                     + f" A call needs t ≥ {_LICENCE_T:.1f} (the smaller of its two t's, on System), "
                       f"a hit rate above that base, and the live record's confirmation.")
        else:
            limit = f"There is no graded record of {call_word} claims in {cls_word}, so no call is issued."

    # ── What followed this word before, on this target ─────────────────
    followed = None
    own_side = (call or {}).get(side_key) if dir_ else None
    n_own = int((own_side or {}).get("n_claims", 0) or 0)
    ex_own, se_own = _f(own_side, "excess_bps"), _f(own_side, "se_bps")
    if dir_ and n_own and ex_own is not None:
        rel = ex_own * dir_                          # price's move vs its usual h-session move
        t_own = _f(own_side, "t")
        verdict_txt = ("the contrarian read has paid here" if t_own is not None and t_own >= _EVIDENCE_T else
                       "the contrarian read has lost here" if t_own is not None and t_own <= -_EVIDENCE_T else
                       "no measurable tendency either way")
        followed = (f"After the {n_own:,} past {verb} sessions on this target, price moved "
                    f"{rel:+.0f}" + (f" ± {se_own:.0f}" if se_own is not None else "")
                    + f" bps against its usual {h}-session move — {verdict_txt}.")
        if clo_txt:
            followed += clo_txt.replace(f" Over the {int(clo['n']):,} past {verb} sessions on this target",
                                        " Over those sessions", 1)
    elif dir_ == 0 and fvo is not None:
        followed = "A fair reading carries no claim, so there is nothing to grade after it."

    # ── How long it has held, and how this target usually reads ────────
    hist = rd.get("history") or {}
    context = None
    if fvo is not None and hist.get("state"):
        run, typ = int(hist.get("run", 0) or 0), _f(hist, "typical")
        bits = [f"{str(hist['state']).title()} for {run} session{'s' if run != 1 else ''}"
                + (f" (spells of this word typically last {typ:.0f})" if typ is not None else "")]
        cp, rp = _f(hist, "cheap_pct"), _f(hist, "rich_pct")
        if cp is not None and rp is not None:
            lean = ("rich" if rp > cp + 10 else "cheap" if cp > rp + 10 else None)
            bits.append(f"over its history this target read cheap on {cp:.0f}% and rich on {rp:.0f}% "
                        f"of sessions" + (f" — it leans {lean}" if lean else ""))
        context = "; ".join(bits) + "."

    # No "risk" line. It counted Mūla/Swayam divergence events in the recent
    # window, ungraded; on real data an event touched ~70% of claims and claims
    # after one did no worse than the rest (−15 ± 16 vs −57 ± 29 bps, audit Dec
    # 2026). Whether Swayam's lean changes the outcome is measured, and shown,
    # in the convergence row.
    caveat = None
    if (mula or {}).get("asof_row_withheld"):
        reason = str((mula or {}).get("withheld_reason") or "withheld")
        caveat = (f"The latest session was not valued ({reason}); every reading above is "
                  f"from the last session that was.")
    if mask_inferred:
        caveat = ((caveat + " ") if caveat else "") + (
            "The data carried no vendor print record, so which quotes were fresh prints was "
            "inferred; the valuation can differ from one built on the vendor record.")

    shown = side_rec if dir_ else class_record
    trust = {"tier": "licensed" if licensed else "unlicensed" if shown else "norecord",
             "chip": ("LICENSED" if licensed else "LIVE PENDING" if pending else
                      "NOT LICENSED" if shown else "NO RECORD"),
             "hit": _f(shown, "hit"), "base": _f(shown, "base"), "t": _shown_t(shown),
             "excess_bps": _f(shown, "excess_bps"),
             "n": int((shown or {}).get("n_claims", 0) or 0), "asset_class": cls_word}

    return {
        "signal": signal,
        "signal_class": ("buy" if signal == "BUY" else "sell" if signal == "SELL" else "hold"),
        "direction": direction,
        "valuation": {"fvo": fvo, "pct": pct, "verb": verb, "side": side,
                      "state": (mula or {}).get("valuation_state"),
                      "percentile": _f(mula, "gap_percentile"),
                      "run": int(hist.get("run", 0) or 0) if hist else None,
                      "typical": _f(hist, "typical")},
        "licensed": licensed,
        "record": shown,
        "headline": headline,
        "followed": followed,
        "context": context,
        "limit": limit,
        "evidence": rows,
        "caveat": caveat,
        "trust": trust,
        "action": {"level": level, "label": label, "prose": prose},
        "horizon_days": h,
    }


def render_hero_card(verdict: dict) -> None:
    """Render the verdict: the state, whether a call is issued and why, then the evidence."""
    trust = verdict["trust"]
    chip_style = {
        "norecord":   ("var(--ink-tertiary)", "var(--surface-2)"),
        "unlicensed": ("var(--caution)", "var(--caution-fill)"),
        "licensed":   ("var(--long)", "var(--long-fill)"),
    }.get(trust["tier"], ("var(--ink-tertiary)", "var(--surface-2)"))
    rec_text = (f"{trust['asset_class']} &bull; hit {trust['hit']:.1f}% vs {trust['base']:.1f}% "
                f"&bull; t {trust['t']:+.2f}"
                if trust.get("hit") is not None and trust.get("base") is not None
                and trust.get("t") is not None else "no pooled record")

    action = verdict["action"]
    tier_color = {"licensed": "var(--long)", "unlicensed": "var(--caution)"}.get(
        action["level"], "var(--ink-tertiary)")

    rows = "".join(
        f'<div class="hero-gate">'
        f'<span class="hero-gate-name">{html_mod.escape(g["title"])}</span>'
        f'<span class="hero-gate-bar"><i style="width:{max(2, round(g["value"] * 100))}%;'
        f'background:{"var(--short)" if g["tone"] == "against" else "var(--long)" if g["tone"] == "supports" else "var(--ink-tertiary)" if g["tone"] == "info" else "var(--caution)"};">'
        f'</i></span>'
        f'<span class="hero-gate-label">{html_mod.escape(g["label"])}</span>'
        f'<span class="hero-gate-detail">{html_mod.escape(g["detail"])}</span>'
        f'</div>'
        for g in verdict["evidence"]
    )
    flags = "".join(
        f'<div class="hero-risk">{html_mod.escape(t)}</div>'
        for t in (verdict.get("caveat"),) if t
    )
    extra = "".join(
        f'<div class="hero-limit">{html_mod.escape(t)}</div>'
        for t in (verdict.get("followed"), verdict.get("context")) if t
    )

    st.markdown(
        f"""\
<div class="hero-card {html_mod.escape(verdict["signal_class"])}">
  <div class="hero-top">
    <div class="hero-signal-block">
      <div class="hero-eyebrow">Valuation read &bull; graded over {verdict["horizon_days"]} sessions</div>
      <div class="hero-signal">{html_mod.escape(verdict["signal"])}</div>
    </div>
    <div class="hero-conviction-block">
      <span class="hero-chip" style="background:{chip_style[1]};color:{chip_style[0]};">\
{html_mod.escape(trust["chip"])} &bull; {rec_text}</span>
      <div class="hero-conviction" style="color:{tier_color};">{html_mod.escape(action["label"])}</div>
      <div class="hero-conviction-sub">{_glue(html_mod.escape(action["prose"]))}</div>
    </div>
  </div>
  <div class="hero-headline">{html_mod.escape(verdict["headline"])}</div>
  {extra}
  <div class="hero-limit">{html_mod.escape(verdict["limit"])}</div>
  <div class="hero-gates">{rows}</div>
  {flags}
  <div class="hero-foot">The read is where price sits against fair value, not a forecast. A bar \
is green or red only where its record is {_EVIDENCE_T:.0f} standard errors from making no difference, amber \
otherwise; mispricing is a size, not a record, and stays grey.</div>
</div>
""",
        unsafe_allow_html=True,
    )


# ═══════════════════════════════════════════════════════════════════════
#  EDGE — one grading, used by every engine
# ═══════════════════════════════════════════════════════════════════════
#
# Each engine page leads with the same question asked the same way: when this
# engine leaned one way, did the instrument move that way over the horizon?
# The number is the rank IC of the engine's bullish-positive lean against the
# h-day forward return, sampled every h sessions so no two scored windows
# overlap (convergence.intelligence.series_edge). One function computes it and
# one component draws it, so "edge" cannot mean four things on four pages.

def edge_summary_text(edge: dict | None, what: str) -> str:
    """One sentence for an edge read — the footer under its chart."""
    if not edge or edge.get("ic") is None or not np.isfinite(edge.get("ic", np.nan)):
        return f"Not enough scored history to grade {what} yet."
    se = edge.get("se")
    pos, nb = edge_periods(edge)
    return (f"{what[0].upper() + what[1:]}: IC "
            f"{edge['ic']:+.3f}" + (f" ± {se:.3f}" if se is not None and np.isfinite(se) else "")
            + f" over {int(edge.get('n', 0) or 0)} windows of {edge.get('horizon', '?')} sessions"
            + (f"; {pos} of {nb} periods positive." if nb else "."))


def _period_span(start, end, *, two_lines: bool = False) -> str:
    """A graded period in month names: "Mar 2021 → Dec 2022"; within one year "Jan–Dec 2021"; as it came if not dates."""
    try:
        a, b = pd.Timestamp(start), pd.Timestamp(end)
    except (TypeError, ValueError):
        a = b = pd.NaT
    if pd.isna(a) or pd.isna(b):
        return f"{str(start)[:7]} → {str(end)[:7]}"
    if a.year == b.year:
        return f"{a:%b %Y}" if a.month == b.month else f"{a:%b}–{b:%b %Y}"
    return f"{a:%b %Y}{'<br>' if two_lines else ' '}→ {b:%b %Y}"


def render_edge_panel(edge: dict | None, key: str, *, what: str, show_chart: bool = True) -> None:
    """Edge cards (+ per-period bars) for one engine's lean.

    ``what`` names the thing graded ("Mūla's call", "Swayam's net breadth").
    Renders an explicit empty state rather than nothing when the series is
    too short to grade — "not measured" is information too.
    """
    from ui.theme import chart_layout, style_axes, chart_color, grid_rgba
    ic = (edge or {}).get("ic")
    if ic is None or not np.isfinite(ic):
        render_empty_state(
            "Not yet graded",
            f"{what[0].upper() + what[1:]} needs more finished {(edge or {}).get('horizon', 10)}-session windows "
            "before it can be graded.",
            eyebrow="Walk-forward edge",
        )
        return
    se = edge.get("se")
    tier, chip = edge_tier(ic, se)
    # Only scored periods are drawn: an unscored one has no IC, and drawing it
    # as an empty bar in the negative colour read as a bad period.
    blocks = [b for b in (edge.get("blocks") or [])
              if b.get("ic") is not None and np.isfinite(b.get("ic"))]
    pos, n_scored = edge_periods(edge)
    tone = EDGE_TONE.get(tier, "neutral")
    render_kpi_strip([
        {"label": "Walk-Forward IC", "value": f"{ic:+.3f}",
         "subtext": f"{chip.capitalize()} · ± {se:.3f}" if se is not None and np.isfinite(se) else chip.capitalize(),
         "color_class": tone,
         "tooltip": IC_HELP},
        {"label": "Positive Periods", "value": f"{pos}/{n_scored}" if n_scored else "—",
         "subtext": "stretches of history with an IC above zero",
         # A handful of periods is a description, not a test: no colour of its own.
         "color_class": "neutral"},
        {"label": "Windows Scored", "value": f"{int(edge.get('n', 0) or 0)}",
         "subtext": f"{edge.get('horizon', '?')} sessions each, none overlapping",
         "color_class": "neutral"},
    ], max_cols=3, key=f"edge-{key}")
    if show_chart and blocks:
        import plotly.graph_objects as go
        fig = go.Figure(go.Bar(
            x=[_period_span(b.get("start"), b.get("end"), two_lines=True) for b in blocks],
            y=[b.get("ic") for b in blocks],
            marker=dict(color=[chart_color("emerald") if (b.get("ic") or 0) > 0
                               else chart_color("rose") for b in blocks]),
            customdata=[_period_span(b.get("start"), b.get("end")) for b in blocks],   # one line; the axis takes two
            hovertemplate="%{customdata}<br>IC %{y:+.3f}<extra></extra>",
        ))
        fig.add_hline(y=0, line_color=grid_rgba(0.10), line_width=0.6)
        fig.update_layout(**chart_layout(height=240, show_legend=False))
        fig.update_layout(hovermode="closest")       # unified, its heading said the period a second time
        style_axes(fig, y_title="IC")
        # a bar is named by the month its period starts, and the hover gives the whole of it: both ends were turned
        # on their side on a phone
        starts = [pd.to_datetime(b.get("start"), errors="coerce") for b in blocks]
        named = all(pd.notna(d) for d in starts)
        if named:
            fig.update_xaxes(type="category", tickmode="array", tickvals=list(fig.data[0].x), ticktext=[f"{d:%b}<br>{d:%Y}" for d in starts])
        render_chart_panel(fig, f"edge-{key}", units="IC per period" + (", named by its first month" if named else ""), windowed=False,
                           footer=html_mod.escape(edge_summary_text(edge, what)))


def _fmt_cell(value, precision: int) -> str:
    """Format one cell value for display (NaN → em dash; floats to `precision`).

    Dates render date-only: Tattva is a DAILY system, so a Timestamp's
    ``00:00:00`` time component is noise — never shown.
    """
    if value is None or (isinstance(value, str) and not value.strip()):    # an empty cell says so
        return "—"
    # Date-only for any datetime-like (pd.Timestamp subclasses datetime.date).
    if isinstance(value, (pd.Timestamp, _dt.date)):
        try:
            if pd.isna(value):
                return "—"
        except (TypeError, ValueError):
            pass
        return value.strftime("%Y-%m-%d")
    # Signed figures carry the typographic minus (U+2212), as every family table writes them;
    # a hyphen between digits (a date, a range) is not a sign and stays.
    if isinstance(value, float):
        if value != value:            # NaN
            return "—"
        s = f"{value:,.{precision}f}"
        if not _NONZERO.search(s):                 # rounds to zero: no sign, as it takes no colour
            s = s.lstrip("-")
        return s.replace("-", "\u2212")
    if isinstance(value, (int,)) and not isinstance(value, bool):
        return f"{value:,}".replace("-", "\u2212")
    try:
        if pd.isna(value):
            return "—"
    except (TypeError, ValueError):
        pass
    return _SIGNED.sub("\u2212", html_mod.escape(str(value)))


_SIGNED = _re.compile(r"(?<![\w.])-(?=[₹$€£]?\d)")     # a hyphen-minus that signs a number
_NONZERO = _re.compile(r"[1-9]")                  # a figure with no other digit reads as zero


# A number written as text: optional sign or ≈/±, optional currency, digits with
# separators and decimals, an optional unit (%, ×, σ, pts, pp, L, Cr …), optionally a
# range to a second such number, optionally a parenthetical ("1,625.48 (−14.5%)").
import re as _nre
_NUM = r"[+\-−±≈~]?\s*[₹$]?\s*\d[\d,]*(?:\.\d+)?\s*(?:%|×|x|σ|pts|pp|bps|u|L|Cr|K|M|B)?"
_NUM_TEXT = _nre.compile(rf"^{_NUM}(?:\s*–\s*{_NUM})?(?:\s*\([^)]*\))?$")
_EMPTY_TEXT = {"", "—", "–", "-"}


def _is_numeric_text(s: "pd.Series") -> bool:
    """Is this object column a column of numbers written as text?

    Every non-empty value must read as a number (dashes for missing are allowed),
    and at least one must be present: a column of dashes is not evidence either way.
    """
    if s.dtype != object:
        return False
    seen = False
    for v in s:
        if v is None or (isinstance(v, float) and v != v):
            continue
        if not isinstance(v, str):
            return False
        t = v.strip()
        if t in _EMPTY_TEXT:
            continue
        if not _NUM_TEXT.match(t):
            return False
        seen = True
    return seen


# Column-name tokens that must stay UPPER-CASE when a raw column name is
# prettified into a professional header ("MSF_Osc" → "MSF Osc", not "Msf Osc").
# (Deliberately NOT including "OSC" — an oscillator column reads more
# professionally as "Osc" than "OSC", matching the source design.)
_HEADER_ACRONYMS = {
    "RSI", "MA", "MSF", "MMR", "VAP", "IC", "HR", "HMM", "GARCH", "CUSUM",
    "ADF", "KPSS", "DDM", "OU", "PCA", "US", "FX", "ID", "N", "T", "Z", "R2",
    "OHLC", "OHLCV", "ATR", "MACD", "EMA", "SMA",
}


def _prettify_header(name: str) -> str:
    """Turn a raw column/field name into a professional table header.

    ``divergence_type`` → ``Divergence Type``; ``MSF_Osc`` → ``MSF Osc``;
    ``Change_Point`` → ``Change Point``; ``val_ic`` → ``Val IC``. Already-clean
    headers ("Buy Avg Δ", "Period") pass through with only per-word acronym
    casing applied.
    """
    raw = str(name).replace("_", " ").strip()
    if not raw:
        return ""
    out = []
    for word in raw.split():
        up = word.upper()
        if up in _HEADER_ACRONYMS:
            out.append(up)
        elif word.isupper() and len(word) <= 4:   # keep short all-caps as-is
            out.append(word)
        elif any(ch.isdigit() for ch in word) and word.isupper():
            out.append(word)
        else:
            out.append(word[:1].upper() + word[1:])
        # Preserve non-alphanumeric tokens verbatim (Δ, %, etc.)
        if not word[:1].isalnum() or "α" <= word[:1] <= "ω":
            out[-1] = word
    return " ".join(out)


def _sort_key(val) -> str:
    """The unrounded value of a cell, for the headings to sort on (`_table_extras`)."""
    return f' data-v="{html_mod.escape(str(val), quote=True)}"'


def _table_extras(t: dict) -> str:
    """What every table can do, added to its frame: headings sort their column in the browser, on the unrounded
    values, and a name in the first column stays in view when the table scrolls sideways.

    A number starts from its largest and a name from A; a second press turns it round and a third gives the table's
    own order back. A dash is always last. A table of fewer than four rows, or one with a rule across it (history
    above today), keeps its order. A first column wider than half the frame does not stay: it would hide the rest.

    Where the table is wider than its frame, on a tablet and a computer, the column that names the row stays in view
    wherever it stands (``data-pin``); a long name or explanation is wrapped, where it had run on one line for up to
    eight screens, and the explanations share the room the figures leave, so that a row is seen whole where it can be;
    and the frame grows with the rows (to ``data-most``). A phone is as before."""
    css = f"""
    th button {{ all:unset; cursor:pointer; }}
    th button:hover, th[aria-sort] button {{ color:{t['ink_primary']}; }}
    th button:focus-visible {{ outline:2px solid {t['accent']}; outline-offset:3px; border-radius:2px; }}
    th[aria-sort=ascending] button::after {{ content:" \u2191"; }}
    th[aria-sort=descending] button::after {{ content:" \u2193"; }}
    @media (pointer:coarse) {{ th button {{ padding:8px 0; margin:-8px 0; }} }}
    .stay td.lbl:first-child {{ position:sticky; left:0; z-index:1; background:{t['surface_a']}; }}
    .stay th.lbl:first-child {{ left:0; z-index:3; }}
    .stay tbody tr:hover td.lbl:first-child {{ background:linear-gradient({t['accent_hover']},{t['accent_hover']}),{t['surface_a']}; }}
    .stay tr.past td.lbl:first-child, .tab tr.past td.pin {{ opacity:1; color:{t['ink_tertiary']}; }}   /* see-through, it had let the row slide under its text */
    .tab td.pin {{ position:sticky; left:0; z-index:1; background:{t['surface_a']}; box-shadow:1px 0 0 {t['border_subtle']}; }}
    .tab th.pin {{ left:0; z-index:3; box-shadow:1px 0 0 {t['border_subtle']}; }}
    .tab tbody tr:hover td.pin {{ background:linear-gradient({t['accent_hover']},{t['accent_hover']}),{t['surface_a']}; }}
    .tab td.wrap {{ white-space:normal; overflow-wrap:anywhere; }}
    .tab.tall td {{ vertical-align:top; }}"""
    js = """(function () {
      const box = document.querySelector('.tt-scroll'), body = document.querySelector('tbody'), heads = [...document.querySelectorAll('thead th')];
      if (!box || !body) return;
      const fit = () => { const c = body.querySelector('td.lbl:first-child'); box.classList.toggle('stay', !!c && c.offsetWidth < box.clientWidth / 2); };
      // the frame, and the box around it that the page sizes for it
      const held = (frame, h) => { if (!frame) return; frame.style.height = h;
        const own = frame.closest('[data-testid=stElementContainer]'); if (own) own.style.height = h && 'auto'; };
      const tablet = () => {
        const cells = i => [heads[i], ...[...body.rows].filter(r => r.cells.length === heads.length).map(r => r.cells[i])];
        let screen = window.innerWidth, frame = null;
        try { screen = window.parent.innerWidth; frame = window.frameElement; } catch (e) { /* on its own: the frame is the screen */ }
        box.classList.remove('tab', 'tall'); box.style.maxHeight = ''; held(frame, '');
        box.querySelectorAll('.pin, .wrap').forEach(c => { c.classList.remove('pin', 'wrap'); c.style.minWidth = ''; });
        const wide = box.clientWidth, pin = Number(box.dataset.pin);
        if (screen < 761 || box.scrollWidth <= wide + 1 || !heads[pin]) return false;
        const long = heads.map(h => h.offsetWidth), wrap = (i, w) => cells(i).forEach((c, n) => { if (n) c.classList.add('wrap'); c.style.minWidth = w + 'px'; });
        box.classList.remove('stay'); box.classList.add('tab'); cells(pin).forEach(c => c.classList.add('pin'));
        const name = Math.min(long[pin], Math.max(170, Math.round(wide * 0.32)));
        if (long[pin] > name) wrap(pin, name);
        const text = heads.map((h, i) => i).filter(i => i !== pin && !heads[i].classList.contains('num') && long[i] > 340);
        // on a desk the sentences share the room the figures leave, so that the row is seen whole where it can be
        const rest = wide - long.reduce((n, w, i) => n + (i === pin ? name : text.includes(i) ? 0 : w), 0) - 2;
        const share = Math.floor(rest / (text.length || 1)), desk = screen > 1359;
        // a column that starts at or past the frame's edge runs wide too: wrapped, it made a row tall for a sentence nobody could see
        const off = i => long.slice(0, i).reduce((a, b) => a + b, 0) > wide - 260;
        // where they do not all fit, the first is kept narrow beside the row and the others, off the frame, run wide: narrow, they made every row in sight tall
        text.forEach((i, n) => { wrap(i, Math.min(long[i], desk && share >= 220 ? share : off(i) ? 640 : !desk ? Math.max(260, Math.min(440, wide - name - 16)) : n ? 640 : 260)); box.classList.add('tall'); });
        const tall = document.querySelector('table').offsetHeight, most = Number(box.dataset.most), h = tall <= most + 66 ? tall : most;
        if (h > box.clientHeight + 1) { box.style.maxHeight = h + 'px'; held(frame, h + 'px'); }
        return true;
      };
      let was = 0;
      const lay = again => { if (again !== true && was === window.innerWidth) return; was = window.innerWidth; if (!tablet()) fit(); };
      lay(true); window.addEventListener('resize', lay); if (document.fonts && document.fonts.ready) document.fonts.ready.then(() => lay(true));
      const own = [...body.rows];
      if (own.length < 4 || own.some(r => r.cells.length !== heads.length)) return;
      const raw = (r, i) => { const c = r.cells[i], v = c.dataset.v; return v === undefined ? c.textContent.trim() : v; };
      const gone = v => /^(|\u2014|nan|none|nat|<na>)$/i.test(v.trim());
      const unit = { k: 1e3, l: 1e5, lakh: 1e5, m: 1e6, cr: 1e7, crore: 1e7, b: 1e9 };
      const number = v => { const x = Number(v); if (!Number.isNaN(x)) return x;
        const m = v.replace(/\u2212/g, '-').replace(/[\u20b9$,+\\s]/g, '').match(/^-?\\d*\\.?\\d+/); if (!m) return NaN;
        const u = v.trim().match(/\\d\\s*([a-z]+)$/i); return parseFloat(m[0]) * (u && unit[u[1].toLowerCase()] || 1); };
      const date = v => /^\\d{1,2} [A-Z][a-z]{2} \\d{4}|^\\d{4}-\\d\\d-\\d\\d/.test(v) ? Date.parse(v) : NaN;
      heads.forEach((th, i) => {
        if (!th.textContent.trim()) return;
        const b = document.createElement('button'); b.type = 'button'; b.append(...th.childNodes); th.append(b);
        b.onclick = () => {
          const vals = own.map(r => raw(r, i)), some = vals.filter(v => !gone(v)), isNum = th.classList.contains('num');
          const read = some.length && some.every(v => !Number.isNaN(date(v))) ? date : isNum && some.every(v => !Number.isNaN(number(v))) ? number : null;
          const first = read === number ? 'descending' : 'ascending', now = th.getAttribute('aria-sort');
          const next = !now ? first : now === first ? (first === 'ascending' ? 'descending' : 'ascending') : null;
          heads.forEach(h => h.removeAttribute('aria-sort'));
          if (!next) { own.forEach(r => body.append(r)); return; }
          th.setAttribute('aria-sort', next); const up = next === 'ascending' ? 1 : -1;
          [...own].sort((x, y) => { const a = raw(x, i), c = raw(y, i); if (gone(a) || gone(c)) return gone(a) - gone(c);
            return (read ? read(a) - read(c) : a.localeCompare(c, undefined, { numeric: true })) * up; }).forEach(r => body.append(r));
        };
      });
    })();"""
    return f"<style>{css}</style><script>{js}</script>"


def render_data_table(
    df: "pd.DataFrame",
    *,
    index_label: str | None = None,
    show_index: bool | None = None,
    max_rows: int | None = None,
    precision: int = 2,
    col_precision: dict[str, int] | None = None,
    sign_color_cols: "set[str] | None" = None,
    label_col: str | None = None,
    col_labels: dict[str, str] | None = None,
    max_height: int = 520,
    row_height: int = 33,
) -> None:
    """Render a DataFrame as the app's one institutional table.

    The only table primitive in Tattva — there is no bare ``st.dataframe``
    anywhere, because Streamlit's grid brings its own typeface, row height,
    header treatment and hover, none of which can be reached from the app's
    stylesheet. Sticky muted header, hairline row rules, right-aligned tabular
    numerics, a bolder "label" column, and horizontal/vertical scroll under a
    fixed ``max_height`` — safe on both the 10-row divergence table and the
    full dataset viewer.

    Rows are 27px (was 42): the old height came from 0.6rem cell padding at a
    0.75rem font, which is a comfortable READING density, not a scanning one.
    A table a trader scans should fit twice as many rows in the same panel.

    Wrap it in ``render_table_panel`` rather than calling it directly, so the
    table gets the same header anatomy as every chart.

    Parameters
    ----------
    index_label : shown as the first column header when the index is rendered;
        also forces the index to render.
    show_index : override index rendering (default: auto — shown when the index
        is not a plain 0..N RangeIndex, i.e. it carries dates/labels).
    max_rows : cap to the LAST ``max_rows`` rows (tables are newest-relevant).
    precision / col_precision : default and per-column float precision.
    sign_color_cols : numeric columns whose values are tinted emerald/rose by
        sign (the "signal" colouring from Pragyam's per-signal columns).
    label_col : the column to style as the bold Space-Grotesk label (default:
        the index if shown, else the first column).
    col_labels : explicit header overrides ``{raw_name: display}``; any column
        not listed is auto-prettified (``MSF_Osc`` → ``MSF Osc``).
    """
    if df is None or getattr(df, "empty", True):
        st.markdown('<div class="panel-state">No rows to display.</div>',
                    unsafe_allow_html=True)
        return

    view = df.tail(max_rows).copy() if max_rows else df.copy()
    if isinstance(view.columns, pd.MultiIndex):
        view.columns = [" · ".join(str(x) for x in c) for c in view.columns]

    if show_index is None:
        show_index = index_label is not None or not isinstance(view.index, pd.RangeIndex)
    idx_header = (index_label or _prettify_header(view.index.name or "")) if show_index else ""
    col_labels = col_labels or {}

    def _header(c: str) -> str:
        return col_labels.get(c) or _prettify_header(c)

    cols = list(view.columns)
    numeric_cols = {c for c in cols if pd.api.types.is_numeric_dtype(view[c])}
    # A column of numbers already formatted as text ("1,901.70", "+₹25,575", "+3.4%",
    # "1,625.48 (−14.5%)", "325 (1 lot)") is still a column of numbers: right-aligned in
    # the primary ink. Read by dtype alone it was text — left-aligned and tertiary, so a
    # table of prices and P&L read as prose. The label column is never a numeric column.
    _lbl = label_col if label_col is not None else ("__index__" if show_index else (cols[0] if cols else None))
    text_numeric = {c for c in cols if c not in numeric_cols and c != _lbl and _is_numeric_text(view[c])}
    numeric_cols |= text_numeric
    sign_cols = (sign_color_cols or set()) & numeric_cols
    col_precision = col_precision or {}
    # The label column: explicit, else the index (when shown), else first column.
    if label_col is None:
        label_col = "__index__" if show_index else (cols[0] if cols else None)

    t = _table_tokens()

    def _header_cells() -> str:
        cells = []
        if show_index:
            cells.append(f'<th class="lbl">{html_mod.escape(str(idx_header))}</th>')
        for c in cols:
            cls = "num" if c in numeric_cols and c != label_col else "lbl" if c == label_col else "txt"
            cells.append(f'<th class="{cls}">{_own_case(html_mod.escape(_header(c)))}</th>')
        return "".join(cells)

    def _value_html(c: str, val) -> str:
        p = col_precision.get(c, precision)
        text = _fmt_cell(val, p)
        if c in sign_cols and text != "—" and not _NONZERO.search(text):
            # Zero on screen is zero: no sign and no colour, whatever the unrounded value was
            # (+0.004 shown as 0.00 took the gain colour, a row of "zeros" read as a split).
            shown = text[1:] if text[:1] in "+-\u2212" else text
            return f'<span style="color:{t["ink_tertiary"]};font-weight:600;">{shown}</span>'
        if c in sign_cols and c in text_numeric and text != "—":
            # A formatted number carries its sign as its first character.
            s = str(val).strip()[:1]
            sgn = 1 if s == "+" else -1 if s in ("−", "-") else 0
            color = t["emerald"] if sgn > 0 else t["rose"] if sgn < 0 else t["ink_tertiary"]
            return f'<span style="color:{color};font-weight:600;">{text}</span>'
        if c in sign_cols and text != "—":
            try:
                fv = float(val)
                color = (t["emerald"] if fv > 1e-12 else t["rose"] if fv < -1e-12
                         else t["ink_tertiary"])
                return f'<span style="color:{color};font-weight:600;">{text}</span>'
            except (TypeError, ValueError):
                pass
        return text

    body_rows = []
    for idx, row in view.iterrows():
        tds = []
        if show_index:
            tds.append(f'<td class="lbl">{_fmt_cell(idx, precision)}</td>')
        for c in cols:
            cls = "num" if c in numeric_cols and c != label_col else "lbl" if c == label_col else "txt"
            tds.append(f'<td class="{cls}"{_sort_key(row[c])}>{_value_html(c, row[c])}</td>')
        body_rows.append(f"<tr>{''.join(tds)}</tr>")

    n_rows = len(view)
    _HEADER_H = 33                      # sticky header row, matches the CSS above
    _pad_v = max(0.0, (row_height - 21) / 2)   # 20px line box + 1px row rule
    content_h = _HEADER_H + n_rows * row_height + 4
    # A longer table stops half-way down a row, so it is plain there are more; one or two rows over, it is shown whole.
    iframe_h = content_h if content_h <= max_height + 2 * row_height else int(_HEADER_H + (max(1, round((max_height - _HEADER_H) / row_height)) - 0.5) * row_height)
    _pin = (["__index__"] * bool(show_index) + cols).index(label_col) if label_col in cols or label_col == "__index__" else 0     # the column that names the row
    _pad_x = "0.5rem" if len(cols) + bool(show_index) > 10 else "0.75rem"     # many columns: a desk shows them all

    # The iframe cannot see the app's stylesheet, so the design tokens it needs
    # are restated here as literals (see _TABLE_TOKENS_*). Values below mirror
    # theme.css exactly: --fs-2xs header, --fs-xs body, s2/s3 cell padding,
    # hairline rules. Nothing here is a one-off number.
    table_html = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
    @import url('{_TABLE_FONTS}');
    {_TABLE_SIGNS}
    * {{ margin:0; padding:0; box-sizing:border-box; }}
    html {{ -webkit-text-size-adjust:100%; text-size-adjust:100%; }}   /* iOS keeps the type scale as written (theme.css: "Text keeps its size on a phone") */
    /* JetBrains Mono — the app's data face, and the one _TABLE_FONTS actually
       imports. This said 'IBM Plex Mono' while importing JetBrains, so the
       declared family was never loaded and every table in the app fell through
       to the system default (Menlo/Courier). Tables were the one surface
       rendering in a typeface the rest of the UI does not use. */
    body {{ font-family:'JetBrains Mono',Inter,ui-monospace,SFMono-Regular,Menlo,monospace;
            background:transparent; color:{t['ink_primary']};
            font-variant-numeric:tabular-nums; font-feature-settings:"tnum" 1,"zero" 1; }}
    /* No top padding: the panel's header band above this iframe ends in its
       own rule, so the sticky header sits flush under it. The 2px that once
       kept the two apart showed the panel's surface as a white strip between
       two grey header rows (Vyāpti's Daily Breadth, on a phone). */
    .tt-scroll {{ padding-top:0; max-height:{iframe_h}px; overflow:auto;
                  scrollbar-width:thin; scrollbar-color:{t['ink_tertiary']} transparent; }}
    .tt-scroll::-webkit-scrollbar {{ width:9px; height:9px; }}
    .tt-scroll::-webkit-scrollbar-track {{ background:transparent; }}
    .tt-scroll::-webkit-scrollbar-thumb {{ background:{t['border']}; border-radius:100px; }}
    .tt-scroll::-webkit-scrollbar-thumb:hover {{ background:{t['ink_tertiary']}; }}
    .tt-scroll::-webkit-scrollbar-corner {{ background:transparent; }}
    table {{ width:100%; border-collapse:collapse; }}
    /* Header: muted, uppercase, hairline rule. It was a 2px accent-coloured
       rule with an accent-coloured first cell — the heaviest horizontal line
       in the app, sitting under its quietest content. A header is a label for
       a column, not a claim about it. */
    thead th {{ position:sticky; top:0; z-index:2;
        background:{t['header_a']};
        color:{t['ink_tertiary']}; font-size:0.75rem; font-weight:600;
        text-transform:uppercase; letter-spacing:0.06em; padding:0.5rem {_pad_x}; line-height:16px;
        border-bottom:1px solid {t['border']}; text-align:left; white-space:nowrap; }}
    thead th.num {{ text-align:right; }}
    /* Row separation is a hairline OR a tint, never both — the two together
       are what made this read as a spreadsheet export. */
    tbody tr {{ border-bottom:1px solid {t['border_subtle']};
                transition:background 120ms cubic-bezier(0.2,0,0,1); }}
    tbody tr:last-child {{ border-bottom:none; }}
    tbody tr:hover {{ background:{t['accent_hover']}; }}
    /* Vertical padding is derived from row_height so a row really is
       row_height tall (20px line + 1px rule + 2 x pad) — a fixed 0.4rem
       pad rendered ~30px rows against a 27px budget and clipped the last row
       of every short table. */
    tbody td {{ padding:{_pad_v}px {_pad_x}; color:{t['ink_primary']}; font-size:0.875rem;
                line-height:20px; vertical-align:middle; white-space:nowrap; }}
    tbody td.num {{ text-align:right; }}
    tbody td.lbl {{ font-weight:600; color:{t['ink_primary']}; }}
    tbody td.txt {{ color:{t['ink_tertiary']}; }}
    </style></head><body>
    <div class="tt-scroll" data-pin="{_pin}" data-most="{iframe_h if iframe_h < content_h else max(iframe_h, max_height)}"><table>
    <thead><tr>{_header_cells()}</tr></thead>
    <tbody>{''.join(body_rows)}</tbody>
    </table></div>{_table_extras(t)}</body></html>"""

    # Exactly the table's height: the 8px once added for an inset under the panel's header went with the inset.
    _components_html(table_html, height=iframe_h, scrolling=False)


def render_warning_box(title: str, content: str) -> None:
    """Render a themed alert/warning box."""
    st.markdown(
        f"""
        <div class="warning-box">
            <div class="icon"></div>
            <div>
                <div class="title">{html_mod.escape(title)}</div>
                <div class="content">{_glue(html_mod.escape(content))}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def provisional_note(fvo_ts) -> str:
    """One sentence naming the newest session as unsettled, or "" when it is not.

    The engine separates `publish` (the value is emitted) from `Valid` (the value
    may be trusted), and marks the difference `Provisional`. That distinction was
    introduced for the convergence cards and initially surfaced only there — so
    the valuation chart drew today's forming fair value as an ordinary point and the
    Data tab listed it unlabelled, which is the same misreading the cards were
    fixed to prevent. This is the shared accessor, so every surface that shows a
    number can say whether it has settled.

    Empty string when the newest session is settled, so callers can treat it as
    falsy and render nothing.
    """
    try:
        import pandas as _pd
        import numpy as _np
        if fvo_ts is None:
            return ""
        cols = set(getattr(fvo_ts, "columns", ()))
        if "Provisional" in cols:
            unsettled = bool(fvo_ts["Provisional"].iloc[-1])
        elif "Valid" in cols:
            unsettled = not bool(fvo_ts["Valid"].iloc[-1])
        else:
            return ""
        if not unsettled:
            return ""
        if {"NAvailable", "NScheduled"} <= cols:
            av = float(_pd.to_numeric(fvo_ts["NAvailable"], errors="coerce").iloc[-1])
            sc = float(_pd.to_numeric(fvo_ts["NScheduled"], errors="coerce").iloc[-1])
            if _np.isfinite(av) and _np.isfinite(sc) and sc > 0:
                return (f"Latest session is still forming — {int(av)} of {int(sc)} "
                        f"instruments due have a price. Its reading will move until "
                        f"the session settles; earlier sessions have settled.")
        return ("Latest session is still forming. Its reading will move until the "
                "session settles; earlier sessions have settled.")
    except (IndexError, KeyError, TypeError, ValueError):
        return ""


# ── The landing's segments ───────────────────────────────────────────────────────
# Every member's cold start reads as Arthagati's: Engines (three panels), Inputs & Scope
# (render_kpi_strip), Run Outputs (four cards). Panels and cards are static text, so each
# set is ONE grid of plain divs, styled in the fidelity block of ui/theme.css: equal
# heights and one baseline for the spec rows by construction.
def render_system_grid(panels) -> None:
    """Engines: one ``(name, kicker, body, ((label, value), ...))`` per panel, three of them."""
    esc = html_mod.escape
    st.markdown(
        '<div class="system-grid">' + "".join(
            '<div class="system-panel"><div class="panel-hdr"><div class="ph-left">'
            f'<span class="ph-title">{esc(name)}</span><span class="ph-context">{_phrases(kicker)}</span>'
            f'</div></div><div class="panel-copy">{esc(body)}</div><div class="panel-specs">'
            + "".join(f'<div class="lookback-row"><span class="lbl">{esc(k)}</span>'
                      f'<span class="val">{_phrases(v)}</span></div>' for k, v in specs)
            + "</div></div>" for name, kicker, body, specs in panels) + "</div>",
        unsafe_allow_html=True)


def render_outcome_grid(cards) -> None:
    """Run Outputs: one ``(title, description)`` per card; four, laid out 4-up, 2-up or 1-up."""
    esc = html_mod.escape
    st.markdown('<div class="outcome-grid">' + "".join(
        f'<div class="outcome"><div class="o-t">{esc(t)}</div><div class="o-d">{esc(d)}</div></div>'
        for t, d in cards) + "</div>", unsafe_allow_html=True)

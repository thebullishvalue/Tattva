"""
Tattva — the desk board and the ledger's table, drawn.

``render_desk``       every target's Read at the last close, on Universe; each
                      name opens its target.
``render_as_issued``  one target's own Reads as they were kept, on Overview.

Both only repeat the ledger (``pipeline.desk``, ``pipeline.ledger``). Without a
data repository there is no ledger, and neither draws anything.
"""

from __future__ import annotations

import html
from urllib.parse import quote

import numpy as np
import pandas as pd
import streamlit as st

from data import store as data_store
from pipeline import desk, ledger
from ui import usage
from ui.components import (_own_case, panel, render_kpi_strip, render_section_header,
                           render_table_panel)

CLASS_NAMES = {"commodity": "Commodity", "fx": "Currency", "crypto": "Crypto",
               "india_index": "India", "us_index": "US"}

#: σ in a heading set in capitals, kept from turning into Σ.
_S = _own_case("σ")

#: The gap at which the board's bar is full: beyond about one day in fifty.
BAR_FULL = 3.0


def target_link(target: str, theme: str = "Paper") -> str:
    """The address that opens ``target`` on Overview, keeping the appearance."""
    return f"./?target={quote(target, safe='')}" + ("&theme=slate" if theme == "Slate" else "")


def home_link(theme: str = "Paper") -> str:
    """The start page's address, keeping the appearance."""
    return "./" + ("?theme=slate" if theme == "Slate" else "")


def universe_link(theme: str = "Paper") -> str:
    """The board's address, keeping the appearance. It opens without a run."""
    return "./universe" + ("?theme=slate" if theme == "Slate" else "")


def _num(v, spec: str) -> str:
    return format(v, spec) if v is not None and np.isfinite(v) else "—"


def _signed(v, spec: str, tint: bool = False) -> str:
    """A signed figure; one that prints as zero has no sign and no colour."""
    if v is None or not np.isfinite(v):
        return "—"
    text = format(v, spec)
    if not any(c in "123456789" for c in text):
        return text.lstrip("+-")
    return f'<span class="{"up" if v > 0 else "down"}">{text}</span>' if tint else text


def _change(r, day) -> str:
    said = _change_word(r)
    return said if r["date"] == day else f'{said} · {r["date"]:%d %b}'


def _change_word(r) -> str:
    if r["prev_state"] is None and r["prev_date"] is None:
        return "first Read"
    if r["no_price"]:
        return "no new price"
    if not r["comparable"]:
        return "engine updated"
    if r["changed"]:
        return f'<strong>was {html.escape(str(r["prev_state"] or "—").lower())}</strong>'
    return "same"


def _bar(fvo) -> str:
    if fvo is None or not np.isfinite(fvo):
        return ""
    w = min(abs(fvo) / BAR_FULL, 1.0) * 50.0
    side = f"right:50%;width:{w:.1f}%" if fvo < 0 else f"left:50%;width:{w:.1f}%"
    return f'<span class="gap-bar" aria-hidden="true"><i style="{side}"></i></span>'


def board_html(b: pd.DataFrame, theme: str = "Paper") -> str:
    """The board as one table of links. Pure."""
    head = ("<tr><th>Target</th><th class='opt'>Class</th><th>Read</th><th>Since prior</th>"
            f"<th class='opt'>Cheap · rich</th><th class='num'>Gap {_S}</th><th class='num opt'>Change {_S}</th>"
            "<th class='num'>Gap %</th><th class='num opt'>Price</th><th class='num opt'>Price change %</th></tr>")
    rows = []
    day = desk.summary(b).get("date")
    for _, r in b.iterrows():
        t = html.escape(r["target"])
        rows.append(
            f'<tr><td class="lbl"><a href="{html.escape(target_link(r["target"], theme))}" target="_self">{t}</a></td>'
            f'<td class="opt">{CLASS_NAMES.get(r["class"], "—")}</td>'
            f'<td class="st">{html.escape(str(r["state"] or "—").capitalize())}</td>'
            f'<td>{_change(r, day)}</td><td class="opt">{_bar(r["fvo"])}</td>'
            f'<td class="num">{_signed(r["fvo"], "+.2f")}</td>'
            f'<td class="num opt">{_signed(r["d_fvo"], "+.2f")}</td>'
            f'<td class="num">{_signed(r["pct"], "+.1f")}</td>'
            f'<td class="num opt">{_num(r["price"], ",.2f")}</td>'
            f'<td class="num opt">{_signed(r["price_chg"], "+.2f", True)}</td></tr>')
    return (f'<div class="desk-board"><table><thead>{head}</thead><tbody>{"".join(rows)}</tbody></table></div>')


def _names(ts: list[str], cap: int = 5) -> str:
    return ", ".join(ts[:cap]) + (f" +{len(ts) - cap} more" if len(ts) > cap else "")


def render_desk(theme: str = "Paper", key: str = "desk") -> bool:
    """Draw the board from the ledger; False when there is none to draw."""
    try:
        if data_store.store() is None:
            return False
        b = desk.board(data_store.archived("reads"))
    except Exception as e:  # noqa: BLE001 - the page stands without its board
        usage.event("source", "failed", "ledger", once=True, why=f"{type(e).__name__}: {e}", instead="no board")
        return False
    if b.empty:
        return False
    s = desk.summary(b)
    prev = f"{s['prev_date']:%d %b %Y}" if s["prev_date"] is not None else None
    render_section_header(
        "The Last Close",
        f"Every target's Read at the close of {s['date']:%d %b %Y}, as the nightly run issued it, "
        "cheapest first. Choose a name to open it on today's prices.",
        icon="globe", accent="accent")
    moved = list(b.loc[b["changed"], "target"])
    counted = (f"of {s['n']} targets" if s["priced"] == s["n"]
               else f"of {s['priced']} targets with a new price")
    render_kpi_strip([
        {"label": "Cheap", "value": str(s["cheap"]), "subtext": counted, "color_class": "neutral"},
        {"label": "Rich", "value": str(s["rich"]), "subtext": counted, "color_class": "neutral"},
        {"label": "Word Changed", "value": str(s["changed"]) if s["compared"] else "—",
         "subtext": (_names(moved) if moved else f"none since {prev}" if s["compared"]
                     else "engine updated since the prior close"), "color_class": "accent"},
        {"label": "Calls Issued", "value": str(s["calls"]),
         "subtext": "no side's record supports one" if not s["calls"] else "where the record supports one",
         "color_class": "neutral"},
    ], max_cols=4, key=f"{key}-kpis")
    note = ("Gap % is price against fair value; Gap σ is the same gap in units of how far price typically lands "
            "from fair value in one session. Negative is cheap. Cheap and rich are states, not calls.")
    if s["priced"] < s["n"]:
        note += (" No new price: the source had not posted that session when the Read was made, so it "
                 "repeats the price before.")
    if s["outdated"]:
        note += (f" These Reads were issued by version {', '.join(s['versions'])}, before the valuation was "
                 "last corrected: opening a target can show a different word.")
    with panel(f"{key}-board", "", context=f"{s['n']} targets"
               + (f" · changes since {prev}" if prev else ""), footer=html.escape(note)):
        st.markdown(board_html(b, theme), unsafe_allow_html=True)
    return True


def render_as_issued(target: str, signal: dict, rows_shown: int = 10) -> None:
    """The Reads kept for ``target``, each beside what followed it."""
    if data_store.store() is None:
        return
    kept = ledger.history(target)
    if kept.empty:
        return
    shown = ledger.graded(kept.tail(rows_shown)).iloc[::-1]
    now_px = (signal or {}).get("actual")
    h = shown.iloc[0].get("horizon")
    after = f"After {int(h)} sessions %" if h is not None and np.isfinite(h) else "After %"
    rows = []
    prints = data_store.archived("panel")
    carried = ledger.on_carried_price(shown, prints)
    for i, r in shown.iterrows():
        px, fin = r.get("price"), r.get("final")
        base = fin if (fin is not None and np.isfinite(fin)) else px
        since = (float(now_px) / float(base) - 1.0) * 100.0 if (now_px and base and np.isfinite(base)) else np.nan
        issued = pd.Timestamp(r["issued_at"]).tz_convert("Asia/Kolkata")
        hit = r.get("hit")
        rows.append({"Session": pd.Timestamp(r["date"]).strftime("%Y-%m-%d"),
                     "Read": str(r.get("state") or "—").capitalize() + (" (prior price)" if carried.at[i] else ""),
                     "Call": str(r.get("signal")).title() if bool(r.get("licensed")) else "none",
                     "Gap σ": r.get("fvo"), "Price": px, "Final price": fin, "Since %": since,
                     after: r.get("after_pct"),
                     "Right": "—" if hit is None else ("yes" if hit else "no"),
                     "By": "closing run" if r.get("issued_by") == "close" else "app",
                     "Version": r.get("version") or "—", "Issued": f"{issued:%d %b %H:%M} IST"})
    render_section_header(
        "As Issued",
        f"What Tattva said about {target} at each close, beside what the price did "
        "next. The Read of the nightly closing run is never rewritten.",
        icon="layers", accent="accent")
    notes = []
    if carried.any():
        notes.append("Prior price: the source had not posted that session's price when the Read was made, so it "
                     "was made on the price of the session before. It is kept as issued and not graded.")
    if kept["version"].nunique() > 1:
        notes.append("A Read can also change because the engine did: compare the versions before reading a "
                     "change as the market's.")
    render_table_panel(pd.DataFrame(rows), "as-issued", context=f"{len(shown)} of {len(kept)} kept Reads · newest first",
                       label_col="Session", max_height=360,
                       col_precision={"Gap σ": 2, "Price": 2, "Final price": 2, "Since %": 1,
                                      after: 1},
                       sign_color_cols={"Since %", after}, footer=html.escape(" ".join(notes)))

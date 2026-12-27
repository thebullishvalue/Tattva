"""
Tattva — Universe: every catalogue target's Read at the last close, side by side.

The board only repeats the ledger (``ui.desk``), so it needs no run and no
fetch: the page opens the same before a run and after one. A name opens that
target on today's prices.
"""

from __future__ import annotations

from data import store as data_store
from ui.components import render_empty_state
from ui.desk import render_desk


def render_universe_tab(theme: str = "Paper") -> None:
    if render_desk(theme=theme, key="universe-desk"):
        return
    if data_store.store() is None:
        body = ("The board shows the Reads the nightly closing run keeps in a data repository, and "
                "this server has none connected. Any target can still be opened from the rail.")
    elif data_store.status().get("error"):
        body = ("The kept Reads could not be read just now. Try again in a few minutes; any target "
                "can still be opened from the rail.")
    else:
        body = ("The closing run has not kept a Read yet; the first arrives after its next night. "
                "Any target can be opened from the rail.")
    render_empty_state("No board to show", body, eyebrow="Universe")

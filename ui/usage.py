"""
What a reader did, said in the terminal: one ``console.event`` line per thing done (``core.logger_config``).

Streamlit runs the whole script on every click, so a line written where the page is drawn would repeat all
day. The calls here know the browser session: a page is said when it is opened, a view when it is changed.
The session is four random characters, new for each browser tab: it ties one visit's lines together and
says nothing of who it is.
"""
from __future__ import annotations

import secrets
import time
from typing import Any

import streamlit as st

from core.logger_config import console


def begin() -> None:
    """Call on every run, after the banner. Says the session once."""
    if "_usage_id" not in st.session_state:
        st.session_state["_usage_id"] = secrets.token_hex(2)
        try:
            agent = str(st.context.headers.get("User-Agent") or "")
        except Exception:  # noqa: BLE001 - no browser (a test, a bare script)
            agent = ""
        # A tablet mostly asks for the computer's page, and is counted as one.
        event("session", "start", browser=("mobile" if "Mobi" in agent else "desktop") if agent else None)


def event(name: str, result: str = "ok", what: str = "", *, since: float | None = None, once: bool = False,
          **facts: Any) -> None:
    """An event of this session, on the page it has open. ``since`` is a ``time.perf_counter()`` reading."""
    sid = st.session_state.get("_usage_id", "")
    console.event(name, result, what, session=sid, page=st.session_state.get("_usage_page", ""),
                  took=None if since is None else time.perf_counter() - since,
                  once=f"{sid}|{name}|{what}" if once else "", **facts)


def page(title: str, since: float, *, failed: str = "", **facts: Any) -> None:
    """The page just drawn: said when it, or what it shows, is not what this session saw last."""
    st.session_state["_usage_page"] = title
    sid = st.session_state.get("_usage_id", "")
    console.event("page", "failed" if failed else "ok", session=sid, page=title,
                  took=time.perf_counter() - since, once=f"{sid}|page", **facts, why=failed)


def view(**settings: Any) -> None:
    """The settings the page is drawn with: each is said when the reader changes it, not when first set."""
    before = st.session_state.get("_usage_view", {})
    settings = {k: v for k, v in settings.items() if v is not None}      # not set yet: nothing the reader changed
    for k, v in settings.items():
        if k in before and before[k] != v:
            event("view", "ok", **{k: v})
    st.session_state["_usage_view"] = {**before, **settings}

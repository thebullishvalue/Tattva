"""
Tattva — a target's address: the ``target`` in the page's URL, both ways.

A catalogue target is its name (``Gold``); a listed stock is its symbol with
its market (``RELIANCE.NS``, ``TCS.BO``, ``US:AAPL``), so a stock can never be
mistaken for a catalogue name. Text from a URL is outside text: anything that
is not one of these forms is refused, never guessed at.
"""

from __future__ import annotations

import re

from core.config import CATALOGUE_TARGETS

_SYMBOL = re.compile(r"[A-Z0-9][A-Z0-9.&\-]{0,18}")
_BY_LOWER = {t.lower(): t for t in CATALOGUE_TARGETS}


def parse(text: str | None) -> tuple[str, str] | None:
    """``("catalogue", name)``, ``("india", symbol)``, ``("us", symbol)`` or None."""
    s = (text or "").strip()
    if s.lower() in _BY_LOWER:
        return "catalogue", _BY_LOWER[s.lower()]
    s = s.upper()
    if s.startswith("US:"):
        return ("us", s[3:]) if _SYMBOL.fullmatch(s[3:]) else None
    if s.endswith((".NS", ".BO")) and _SYMBOL.fullmatch(s):
        return "india", s
    return None


def of(target: str, ticker: str | None = None, market: str | None = None) -> str:
    """The address of ``target``; a stock's needs its resolved ticker and market."""
    if market == "us" and ticker:
        return f"US:{ticker}"
    return str(ticker) if market and ticker else target

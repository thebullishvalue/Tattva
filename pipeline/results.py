"""
Tattva — finished runs, shared by every session of this server.

A run is a pure function of its inputs, so a second visitor, a reload or a
second tab asking for the same target on the same prints is handed the first
one's result. The key covers everything a run reads: the target's prepared
panel, the panel's settled content, its NEWEST row (which the fingerprint
leaves out because it ticks), the target's own bars, the UTC day and the
version. Different prints are a different key, so nothing stale is ever served.

Results are read-only by contract: pages copy a frame before changing it.
"""

from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict
from contextlib import contextmanager

import pandas as pd

from core.config import VERSION

#: A finished run is about 12 MB; the hosted app has under 3 GB for everything.
MAX_RESULTS = 16

_held: "OrderedDict[str, dict]" = OrderedDict()
_locks: dict[str, threading.Lock] = {}
_guard = threading.Lock()


def _digest(frame: pd.DataFrame | None) -> str:
    if frame is None or frame.empty:
        return "none"
    h = hashlib.sha256("|".join(map(str, frame.columns)).encode())
    h.update(pd.util.hash_pandas_object(frame, index=True).to_numpy().tobytes())
    return h.hexdigest()[:16]


def key(cache_key: str, panel: pd.DataFrame, ohlcv: pd.DataFrame | None, today=None) -> str:
    """Everything a run reads, as one string."""
    day = pd.Timestamp(today if today is not None else pd.Timestamp.now(tz="UTC")).date()
    fp = (panel.attrs or {}).get("panel_fingerprint", "")
    mask = (panel.attrs or {}).get("printed")
    mask_id = hashlib.sha256(repr(mask).encode()).hexdigest()[:12]
    return "|".join([VERSION, str(day), cache_key, str(fp), _digest(panel.tail(1)), mask_id, _digest(ohlcv)])


def get(k: str) -> dict | None:
    with _guard:
        if k not in _held:
            return None
        _held.move_to_end(k)
        return _held[k]


def put(k: str, bundle: dict) -> None:
    with _guard:
        _held[k] = bundle
        _held.move_to_end(k)
        while len(_held) > MAX_RESULTS:
            _held.popitem(last=False)


_small: "OrderedDict[str, object]" = OrderedDict()
MAX_SMALL = 64


def memo(k: str, make):
    """A small figure derived from a finished run, made once per server."""
    with _guard:
        if k in _small:
            _small.move_to_end(k)
            return _small[k]
    value = make()
    with _guard:
        _small[k] = value
        while len(_small) > MAX_SMALL:
            _small.popitem(last=False)
    return value


@contextmanager
def computing(k: str):
    """One session computes a key at a time; the others wait, then find it held."""
    with _guard:
        lock = _locks.setdefault(k, threading.Lock())
    try:
        with lock:
            yield
    finally:
        with _guard:
            if not lock.locked():
                _locks.pop(k, None)

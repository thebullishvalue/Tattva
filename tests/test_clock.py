"""No date from the machine's own clock: the hosted server keeps UTC, a computer in India IST."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAIVE = re.compile(r"\b(?:date|datetime|Timestamp)\.today\(\)|\b(?:datetime|Timestamp)\.now\(\)|\butcnow\(\)")
APART = {".claude", "tests", "studies", "research", "venv", ".venv"}      # not the app
LOGGERS = {"logger_config.py"}                                             # the log's own times of day


def test_nothing_takes_the_date_from_the_machines_clock():
    seen = [f for f in ROOT.rglob("*.py") if not APART & set(f.relative_to(ROOT).parts) and f.name not in LOGGERS]
    assert len(seen) > 10
    assert [f"{f.relative_to(ROOT)}: {m}" for f in seen for m in NAIVE.findall(f.read_text(encoding="utf-8"))] == []


def test_the_panels_day_is_utc(monkeypatch):
    """02:00 in India on 24 December is 20:30 UTC on the 23rd: New York still trades the 23rd."""
    import pandas as pd

    from core import config
    real = pd.Timestamp.now
    monkeypatch.setattr(pd.Timestamp, "now", staticmethod(lambda tz=None: pd.Timestamp("2026-12-23 20:30", tz="UTC").tz_convert(tz) if tz else real()))
    assert config.fetch_window()[1].date().isoformat() == "2026-12-23"
    assert config.utc_now().tzinfo is None

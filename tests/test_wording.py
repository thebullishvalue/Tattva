"""3.22.0: every line stands in a box, and the page says what the code does.

The checks read the code. Each is also shown a planted fault, so a check that
stopped seeing anything fails here instead of passing for ever.
"""
import ast
import re
from pathlib import Path

import pytest

from ui.components import IC_HELP, build_hero_verdict

ROOT = Path(__file__).resolve().parents[1]
PAGES = sorted((ROOT / "ui" / "tabs").glob("*.py")) + [ROOT / "ui" / "desk.py", ROOT / "app.py"]


def _calls(tree, *names):
    return [n for n in ast.walk(tree) if isinstance(n, ast.Call)
            and (getattr(n.func, "id", "") in names or getattr(n.func, "attr", "") in names)]


def _strings(tree):
    """Every string a reader could see: not the docstrings, not the comments."""
    docs = {id(n.body[0].value) for n in ast.walk(tree)
            if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef)) and n.body
            and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant)}
    return [(n.lineno, n.value) for n in ast.walk(tree)
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docs]


def test_no_page_draws_a_line_outside_a_box():
    for f in PAGES:
        tree = ast.parse(f.read_text(encoding="utf-8"))
        assert not [c.lineno for c in _calls(tree, "render_note")], f"{f.name}: a note belongs in a panel's footer"
        # The rail's hints stand under the control they explain; no page has one.
        if f.name != "app.py":
            assert not [c.lineno for c in _calls(tree, "render_control_hint", "caption")], f.name


def test_the_check_above_sees_a_loose_line():
    assert _calls(ast.parse("def p():\n    render_note('out')\n"), "render_note")


#: A word of the program, and what the page says in its place.
OLD_WORDS = re.compile(
    r"yfinance|OHLCV|\buniverse\b|\bECM\b|circuit-breaker|\bTTL\b|HALF-OPEN|stale-snapshot|\blive pull\b|\bSE\b"
    r"|panel fingerprint|\bspine\b|\bp75\b|\bp90\b|analog base rate")
#: Not wording: a dictionary key, an address, a log line, a source's own value.
_NOT_SAID = {"yfinance", "universe", "/universe", "./universe", "universe-desk", "ohlcv", "stale-snapshot", "No OHLCV for ", "Target OHLCV"}


def _faults(tree):
    return [(n, s) for n, s in _strings(tree) if OLD_WORDS.search(s) and s.strip() not in {x.strip() for x in _NOT_SAID}]


def test_the_pages_say_no_word_of_the_program():
    said = {f.name: _faults(ast.parse(f.read_text(encoding="utf-8")))
            for f in PAGES + [ROOT / "pipeline" / "freshness.py"]}
    assert not {k: v for k, v in said.items() if v}


def test_the_check_above_sees_a_word_of_the_program():
    assert _faults(ast.parse("st.write('Fetch the live universe now')"))
    assert not _faults(ast.parse("def f():\n    'the universe, in a docstring'\n"))


def test_every_input_explains_itself_in_sentences():
    n = 0
    for f in PAGES:
        for c in _calls(ast.parse(f.read_text(encoding="utf-8")), "selectbox", "text_input", "segmented_control"):
            n += 1
            assert any(k.arg == "help" for k in c.keywords), f"{f.name}:{c.lineno} has no help"
    assert n >= 5
    from ui.tabs.tab_mula import TOOLTIPS as M
    from ui.tabs.tab_swayam import TOOLTIPS as S
    from ui.tabs.tab_convergence import TOOLTIPS as C
    for name, said in [*M.items(), *S.items(), *C.items(), ("IC", IC_HELP)]:
        assert said.rstrip().endswith("."), name


@pytest.mark.parametrize("t, tone", [(None, "neutral"), (0.0, "neutral"), (1.5, "neutral"), (-1.5, "neutral"),
                                     (2.2, "supports"), (-2.2, "against")])
def test_the_record_is_coloured_by_the_rule_the_card_states(t, tone):
    """It was green from 1.3 standard errors, and red with no record at all."""
    side = None if t is None else {"n_claims": 900, "hit": 55.0, "base": 52.0, "excess_bps": 10.0, "t": t, "t_dates": t}
    record = None if t is None else {"asset_class": "commodity", **side, "long": side, "short": side}
    v = build_hero_verdict(mula={"fvo": -1.4, "pct_mispricing": -0.03, "valuation_state": "CHEAP"},
                           swayam_breadth=None, call=None, class_record=record, precedent=None,
                           precedent_skill=None, horizon_days=10)
    assert next(g for g in v["evidence"] if g["name"] == "edge")["tone"] == tone


def test_readings_are_not_painted_as_gains():
    """Positive is stretched up, in both tables; green there said the opposite of the charts."""
    for name in ("tab_data.py", "tab_swayam.py"):
        assert "sign_color_cols" not in (ROOT / "ui" / "tabs" / name).read_text(encoding="utf-8")


def test_a_failure_never_shows_the_programs_own_words():
    tree = ast.parse((ROOT / "app.py").read_text(encoding="utf-8"))
    for c in _calls(tree, "render_warning_box"):
        assert not [n for n in ast.walk(c) if isinstance(n, ast.Name) and n.id in ("e", "reason", "_run_exc")]


def test_each_engines_grade_is_read_not_assumed():
    from ui.tabs.tab_convergence import _grading_line
    line = _grading_line({"mula": {"ic": 0.3, "se": 0.05}, "swayam": {"ic": 0.01, "se": 0.05}})
    assert "Mūla's lean has a measured edge" in line and "Swayam's lean has no measured edge" in line
    assert "not graded yet" in _grading_line({})


def test_the_horizons_of_a_note_are_joined_in_words():
    from ui.tabs.tab_precedent import _and
    assert [_and([1]), _and([1, 3]), _and([1, 3, 5])] == ["1", "1 and 3", "1, 3 and 5"]


def test_what_a_store_is_kept_for_is_said_in_words():
    from ui.tabs.tab_diagnostics import _CACHE_NAMES, _span
    from data.cache import all_caches
    assert [_span(s) for s in (3600, 7 * 86400, 60, 45)] == ["1 hour", "7 days", "1 minute", "45 seconds"]
    assert {c.stats()["namespace"] for c in all_caches()} <= set(_CACHE_NAMES)


def test_the_files_columns_are_the_pages_words():
    from ui.tabs import tab_data
    src = Path(tab_data.__file__).read_text(encoding="utf-8")
    assert "Modelled move %" in src and "ECM" not in src and "avg signal" not in src


def test_views_run_from_the_shortest_look_back():
    from ui.tabs.tab_swayam import _view_order
    assert _view_order(["L14·FULL", "L52·FLOW", "L8·PRICE", "L8·FULL"]) == ["L8·FULL", "L8·PRICE", "L14·FULL", "L52·FLOW"]


def test_horizons_stand_side_by_side():
    """Bars named "1" and "60" are numbers to Plotly, which drew them on a scale of days."""
    assert 'update_xaxes(type="category")' in (ROOT / "ui" / "tabs" / "tab_precedent.py").read_text(encoding="utf-8")

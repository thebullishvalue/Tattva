"""The pipeline runs headless, end to end, and refuses data it cannot use."""
import numpy as np
import pandas as pd
import pytest

from core import config
from core.config import InstrumentConfig
from pipeline.prep import PrepError, prepare
from pipeline.run import run_target

from test_causality import _panel

TARGET = "Synthetic Target"


@pytest.fixture()
def registered(monkeypatch):
    monkeypatch.setitem(config.ALL_TARGETS, TARGET, None)
    monkeypatch.setitem(config.INSTRUMENT_CONFIGS, TARGET, InstrumentConfig())


def _frame(T=1700, **kw):
    tgt, expl = _panel(T=T, **kw)
    df = expl.copy()
    df[TARGET] = tgt
    df.insert(0, "DATE", df.index)
    return df.reset_index(drop=True)


def test_run_target_end_to_end(registered):
    res = run_target(_frame(), TARGET, today=pd.Timestamp("2030-01-01"))
    assert np.isfinite(res.signal["fvo"])
    assert res.fvo_ts["FVO"].notna().sum() > 1000
    assert res.edges["mula"]["n"] > 50
    assert res.swayam_daily.empty            # no OHLCV was supplied


def test_prepare_refuses_short_history(registered):
    with pytest.raises(PrepError):
        prepare(_frame(T=900), TARGET)


def test_prepare_refuses_non_positive_target(registered):
    df = _frame()
    df.loc[df.index[-5], TARGET] = -1.0
    with pytest.raises(PrepError):
        prepare(df, TARGET)


def test_prepare_refuses_missing_target(registered):
    with pytest.raises(PrepError):
        prepare(_frame().drop(columns=[TARGET]), TARGET)


def test_total_return_is_built_forward_and_never_rewrites_the_past():
    from data.fetcher import total_return_index
    idx = pd.bdate_range("2024-01-01", periods=6)
    close = pd.Series([100.0, 101.0, 99.0, 100.0, 102.0, 101.0], index=idx)
    div = pd.Series([0.0, 0.0, 2.0, 0.0, 0.0, 0.0], index=idx)       # ex-dividend on day 3
    tr = total_return_index(pd.DataFrame({"Close": close, "Dividends": div}))
    assert tr.iloc[0] == 100.0 and tr.iloc[1] == 101.0               # the traded close until a dividend
    assert np.isclose(tr.iloc[2], 101.0 * (99.0 + 2.0) / 101.0)      # the drop is not a loss
    assert np.isclose(tr.iloc[-1] / tr.iloc[2], 101.0 / 99.0)        # afterwards it moves with price
    later = div.copy()
    later.iloc[-1] = 1.5                                             # a new dividend on the last row
    tr2 = total_return_index(pd.DataFrame({"Close": close, "Dividends": later}))
    assert np.array_equal(tr.iloc[:-1].to_numpy(), tr2.iloc[:-1].to_numpy())
    assert total_return_index(pd.DataFrame({"Close": close})) is None            # no dividend data
    assert total_return_index(pd.DataFrame({"Close": close, "Dividends": div * 0})) is None


def test_the_record_measures_dependence_across_targets():
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "studies"))
    import numpy as np
    import pandas as pd
    from pooled_record import pool
    ix = pd.bdate_range("2018-01-01", periods=1500)
    rng = np.random.default_rng(3)
    common = rng.normal(0, 1, len(ix))
    def frame(noise):        # every target's outcome is mostly the same shock: no independence across them
        ex = 0.9 * common + noise * rng.normal(0, 1, len(ix))
        return pd.DataFrame({"direction": 1.0, "fwd": ex, "y": ex, "ex": ex, "base": 0.5, "sd": 1.0}, index=ix)
    together = pool({f"T{i}": frame(0.1) for i in range(8)}, 10)
    assert together["discount"] > 4 and abs(together["t_dates"]) < abs(together["t"])
    apart = pool({f"T{i}": pd.DataFrame({"direction": 1.0, "fwd": (e := rng.normal(0, 1, len(ix))), "y": e,
                                          "ex": e, "base": 0.5, "sd": 1.0}, index=ix) for i in range(8)}, 10)
    assert apart["discount"] == 2.0                  # never below the declared discount


def test_the_readme_shows_the_record_the_verdict_reads():
    from core.trust import LICENCE_T, load_record
    from studies.render_record import ROOT, render
    with open(f"{ROOT}/README.md", encoding="utf-8") as f:
        text = f.read()
    assert render(load_record()) in text                  # else: python studies/render_record.py --write
    assert f"t ≥ {LICENCE_T:g} and hit above base" in text


def test_a_refresh_clears_everything_a_page_shows_from_the_old_prices():
    import ast
    from studies.render_record import ROOT
    with open(f"{ROOT}/app.py", encoding="utf-8") as f:
        tree = ast.parse(f.read())
    keys = next(n.value for n in tree.body if isinstance(n, ast.Assign)
                and getattr(n.targets[0], "id", "") == "_SESSION_RESULT_KEYS")
    named = {n.value for n in ast.walk(keys) if isinstance(n, ast.Constant)}
    assert {"engine_cache", "results_cache"} <= named


def test_a_typed_fund_that_tracks_an_input_is_not_valued_against_it(monkeypatch):
    from core import config
    from pipeline import prep as P
    for d in ("ALL_TARGETS", "STOCK_TARGET_MARKETS", "TARGET_EXCLUDED_PREDICTORS", "INSTRUMENT_CONFIGS"):
        kept = dict(getattr(config, d))
        monkeypatch.setattr(config, d, kept)
        if hasattr(P, d):
            monkeypatch.setattr(P, d, kept)
    rng = np.random.default_rng(0)
    n = 1900
    walk = lambda sd=0.01: np.cumsum(rng.normal(0, sd, n))            # noqa: E731
    gold, spx = walk(), walk()
    df = pd.DataFrame({"DATE": pd.bdate_range("2019-01-01", periods=n), "Gold": np.exp(gold) * 100,
                       "S&P 500": np.exp(spx) * 100, "US Energy Sector": np.exp(0.7 * spx + 0.7 * walk()) * 50,
                       "Oil": np.exp(walk()) * 60})
    noise = 0.001 * rng.normal(size=n)
    df["GLD (t)"] = np.exp(gold + noise) * 10
    df["VOO (t)"] = np.exp(spx + noise) * 10
    df["XOM (t)"] = np.exp(0.7 * spx + 0.7 * walk()) * 10
    for name, tk in (("GLD (t)", "GLD"), ("VOO (t)", "VOO"), ("XOM (t)", "XOM")):
        config.register_stock_target(name, tk, "us")
    gld, voo, xom = (P.prepare(df, k) for k in ("GLD (t)", "VOO (t)", "XOM (t)"))
    assert "Gold" not in gld.features and "Oil" in gld.features
    assert "US Energy Sector" in gld.features
    assert "US Energy Sector" not in voo.features                      # a piece of what VOO is
    assert xom.report["copies"] == [] and "US Energy Sector" in xom.features
    assert P.prepare(df, "Gold").report["copies"] == []                # the catalogue is untouched
    # Judged on its first rows: later sessions cannot change the answer.
    assert P.prepare(df.iloc[:1700], "GLD (t)").report["copies"] == gld.report["copies"]

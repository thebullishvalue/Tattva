"""Closed-form checks on the estimators (audit, 28 Dec 2026). Each failed on 3.20.1."""
import math

import numpy as np
import pandas as pd

from analytics.adaptive import OnlineSkillWeights
from analytics.analogs import _match, analog_prediction_series, analog_skill_by_horizon
from analytics.ou_process import ornstein_uhlenbeck_estimate
from core import config
from engines.mula.factors import _CorrMemory
from engines.mula.regime import _HMM


def test_effective_sample_size_is_kish():
    m = _CorrMemory(2, 126.0)
    one = np.ones((2, 2))
    for n in range(1, 1500):
        m.absorb(one, one, 1.0)
        if n in (5, 100, 1499):
            w = m.lam ** np.arange(n)
            assert math.isclose(m.t_eff, w.sum() ** 2 / (w ** 2).sum(), rel_tol=1e-6)


def test_ou_equilibrium_uses_the_corrected_slope():
    rng = np.random.default_rng(0)
    est = []
    for _ in range(60):
        x = np.empty(1200)
        x[0] = 0.05
        for t in range(1, len(x)):
            x[t] = 0.05 + 0.98 * (x[t - 1] - 0.05) + 0.01 * rng.standard_normal()
        r = ornstein_uhlenbeck_estimate(x)
        est.append(r[1])
    assert abs(np.mean(est) - 0.05) < 0.003


def test_catch_up_before_the_entry_is_not_reversion():
    # Price closes before its drivers: half of each session's news is in the
    # gap at t and in the target at t+1. Nothing is left after the entry.
    from engines.mula.ecm import ecm_read
    rng = np.random.default_rng(1)
    n = 3000
    news = 0.01 * rng.standard_normal(n)
    y = np.cumsum(0.5 * news + 0.5 * np.r_[0.0, news[:-1]])
    z = y - np.cumsum(news)                  # = -half of today's news
    phi = np.zeros(n)
    late = ecm_read(y, z, phi, lag=0)["MulaKappa"].median()
    traded = ecm_read(y, z, phi)
    assert late > 0.5                        # what 3.20.1 published as reversion
    assert abs(traded["MulaKappa"].median()) < 0.1
    assert 0.2 < traded["MulaRevProb"].mean() < 0.8


def test_matches_do_not_depend_on_a_features_units():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(800, 6)) * np.array([48.0, 1.0, 1.0, 0.02, 0.005, 0.002])
    pos = np.arange(800)
    a = _match(X[:-1], X[-1], pos[:-1], gap=20, top_n=40)
    b = _match(X[:-1] / X.std(0), X[-1] / X.std(0), pos[:-1], gap=20, top_n=40)
    for k in ("accepted", "weights"):
        assert np.allclose(np.asarray(a[k], float), np.asarray(b[k], float)), k
    assert math.isclose(a["nearest"], b["nearest"], rel_tol=1e-9)


def test_the_graded_matcher_draws_on_the_live_pool():
    rng = np.random.default_rng(5)
    n = 700
    ts = pd.DataFrame({"Date": pd.bdate_range("2018-01-01", periods=n),
                       "Price": 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n))),
                       "FVO": rng.normal(0, 1, n), "Valid": True})
    graded = analog_skill_by_horizon(ts, "T", (10, 60), mom_window=20, only=(10,))[10]["df"]
    live = analog_prediction_series(ts, "T", 10, mom_window=20, gap=61, purge=61)
    m = graded.merge(live, on="Date", suffixes=("", "_live"))
    assert len(m) > 50 and np.allclose(m["Predicted"], m["Predicted_live"])


def test_overlapping_outcomes_are_not_separate_evidence():
    a, b = OnlineSkillWeights(["x", "y"]), OnlineSkillWeights(["x", "y"], overlap=10)
    for _ in range(200):
        a.observe(np.array([1.0, -1.0]), 1.0)
        b.observe(np.array([1.0, -1.0]), 1.0)
    assert math.isclose(a.effective_obs, 10 * b.effective_obs)
    assert 0.5 < b.weights()[0] < a.weights()[0]


def test_a_regime_model_that_missed_the_session_scores_below_one_that_did_not():
    rng = np.random.default_rng(3)
    h = _HMM(2, 2)
    for _ in range(600):
        h.step(rng.normal(0, 1, 2))
    ok = h.step(rng.normal(0, 1, 2))["loglik"]
    h.alpha = np.array([1.0, 0.0])
    h.A = np.eye(2)
    h.mu = np.array([[1e4, 1e4], [0.0, 0.0]])
    h.var = np.full((2, 2), 1e-2)
    assert h.step(np.zeros(2))["loglik"] < ok


def test_a_typed_fund_is_not_valued_against_itself(monkeypatch):
    for d in ("ALL_TARGETS", "STOCK_TARGET_MARKETS", "TARGET_EXCLUDED_PREDICTORS", "INSTRUMENT_CONFIGS"):
        monkeypatch.setattr(config, d, dict(getattr(config, d)))
    panel = {**config.GLOBAL_MACRO_MAP, **config.MACRO_SYMBOLS_YF}
    own = next(n for n, t in panel.items() if t == "TLT")
    config.register_stock_target("TLT (test)", "TLT", "us")
    config.register_stock_target("XLK (test)", "XLK", "us")
    assert own in config.TARGET_EXCLUDED_PREDICTORS["TLT (test)"]
    assert own in config.INSTRUMENT_CONFIGS["TLT (test)"].excluded_predictors
    assert set(config._US_EQUITY_COMPLEX) <= set(config.TARGET_EXCLUDED_PREDICTORS["XLK (test)"])

"""The verdict (ui.components.build_hero_verdict) — pure data in/out."""
from ui.components import build_hero_verdict

MULA = dict(fvo=-1.4, pct_mispricing=-0.031, xs_consistency=0.82, mr_prob=0.9,
            w_valuation=0.5, w_full=0.2, mula_kappa=0.012, mula_half_life=58,
            expected_drift_pct=0.9, drift_sd_pct=3.1, valuation_state="CHEAP")
GOOD = dict(n_claims=4000, hit=56.0, base=52.0, excess_bps=40.0, t=3.1, t_dates=2.8)
LIVE = dict(status="in line", n_independent=24.0, n_effective=12.0, needed=10, t_live=1.4,
            needed_t=1.0, confirms=True)
BAD = dict(n_claims=4000, hit=47.0, base=52.0, excess_bps=-30.0, t=-1.1)
RECORD = dict(asset_class="commodity", n_claims=8000, hit=51.0, base=50.0, t=0.6,
              long=GOOD, short=BAD)
CALL = dict(n_claims=300, hit=55.0, base=52.0, excess_bps=20.0, t=0.5, long=GOOD, short=BAD)
PREC = dict(n_eff=14.2, positive_pct=68, base_positive_pct=55, horizon=10, median=1.2, usable=True)
SKILL = dict(edge=4.0, edge_t=2.4, n=60, hit=58.0, base=54.0)


def _v(**kw):
    args = dict(mula=MULA, swayam_breadth={"oversold_pct": 60, "overbought_pct": 10},
                call=CALL, class_record=RECORD, precedent=PREC,
                precedent_skill=SKILL, horizon_days=10)
    args.update(kw)
    return build_hero_verdict(**args)


def test_six_evidence_rows_in_order_and_no_score():
    v = _v()
    assert [g["name"] for g in v["evidence"]] == [
        "mispricing", "reversion", "cross_section", "convergence", "edge", "precedent"]
    assert "conviction" not in v and "gates" not in v and "binding" not in v
    assert all(g["tone"] in ("supports", "neutral", "against", "info") for g in v["evidence"])


def test_a_licensed_side_is_called():
    v = _v(live=LIVE)                             # cheap, the long backtest clears, the live record confirms
    assert v["licensed"] and v["signal"] == "BUY" and v["signal_class"] == "buy"
    assert v["action"]["label"] == "GRADED CALL"


def test_an_unlicensed_side_is_a_state_not_a_call():
    rich = _v(mula=dict(MULA, fvo=1.4, pct_mispricing=0.031, valuation_state="RICH"))
    assert not rich["licensed"]
    assert rich["signal"] == "RICH" and rich["signal_class"] == "hold"
    assert rich["action"]["label"] == "NO GRADED CALL"
    assert "47.0%" in rich["limit"] and "52.0%" in rich["limit"]     # the record is printed
    assert "No sell call is issued" in rich["headline"]


def test_the_licence_needs_both_the_t_and_the_hit_rate():
    lucky = dict(RECORD, long=dict(GOOD, hit=51.0))                  # t fine, hit below base
    assert _v(class_record=lucky, live=LIVE)["signal"] == "CHEAP"
    thin = dict(RECORD, long=dict(GOOD, t=0.6))                      # hit fine, t too small
    assert _v(class_record=thin, live=LIVE)["signal"] == "CHEAP"
    # Ten sides are tested at once: the bar is family-wise, 2.6, not 2.
    two = dict(RECORD, long=dict(GOOD, t=2.4, t_dates=2.4))
    assert _v(class_record=two, live=LIVE)["signal"] == "CHEAP"
    assert _v(class_record=dict(RECORD, long=dict(GOOD, t=2.6, t_dates=2.6)), live=LIVE)["signal"] == "BUY"


def test_the_gate_reads_the_smaller_t():
    # Pooled t clears, but measured across dates the class's targets move together.
    together = dict(RECORD, long=dict(GOOD, t=3.4, t_dates=1.9))
    assert _v(class_record=together, live=LIVE)["signal"] == "CHEAP"
    # A record written before the date-clustered t existed clears nothing.
    old = dict(RECORD, long={k: v for k, v in GOOD.items() if k != "t_dates"})
    assert _v(class_record=old, live=LIVE)["signal"] == "CHEAP"


def test_a_backtest_that_clears_waits_on_the_live_record():
    few = dict(status="too few", n_independent=7.0, n_effective=3.5, needed=10, t_live=0.4, needed_t=1.0,
               confirms=False)
    for live in (None, few, dict(LIVE, status="below", confirms=False),
                 dict(LIVE, status="in line", t_live=0.3, confirms=False)):
        v = _v(live=live)
        assert not v["licensed"] and v["signal"] == "CHEAP"
        assert v["trust"]["chip"] == "LIVE PENDING"
        assert "the live record confirms it" in v["limit"]
    assert "7.0 independent closing calls of 10 needed; live t +0.40 of +1.0 needed" in _v(live=few)["limit"]
    assert "below the backtest" in _v(live=dict(LIVE, status="below", confirms=False))["limit"]
    # "in line" is not confirmation: the live record must show the edge itself.
    assert _v(live=dict(LIVE, confirms=True))["signal"] == "BUY"


def test_an_edge_is_graded_against_its_own_noise():
    from ui.components import edge_tier
    assert edge_tier(0.07, 0.06)[0] == "noise"                       # was "MODEST EDGE"
    assert edge_tier(0.13, 0.06)[0] == "measured"
    assert edge_tier(-0.17, 0.06)[0] == "negative"
    assert edge_tier(0.30, None)[0] == "unproven"                    # a size without its noise
    assert edge_tier(None, 0.06)[0] == "uncalibrated"


def test_no_record_means_no_call():
    v = _v(class_record=None)
    assert not v["licensed"] and v["signal"] == "CHEAP"
    assert v["trust"]["chip"] == "NO RECORD"
    assert _v(class_record=None, call=None)["signal_class"] == "hold"


def test_one_targets_own_record_cannot_license_a_call():
    v = _v(class_record=dict(RECORD, long=BAD), call=dict(CALL, long=dict(GOOD, t=5.0)))
    assert v["signal"] == "CHEAP" and not v["licensed"]


def test_no_claim_inside_the_noise():
    v = _v(mula=dict(MULA, fvo=0.1, pct_mispricing=0.002, valuation_state="FAIR"))
    assert v["signal"] == "FAIR" and v["action"]["label"] == "NO CALL"
    assert not v["licensed"] and v["signal_class"] == "hold"


def test_missing_valuation_is_said():
    v = _v(mula={})
    assert v["signal"] == "NO VALUATION" and v["signal_class"] == "hold"


def test_missing_evidence_reads_neutral():
    v = _v(swayam_breadth=None, precedent=None)
    rows = {g["name"]: g for g in v["evidence"]}
    assert rows["convergence"]["tone"] == "neutral" and rows["precedent"]["tone"] == "neutral"


def test_precedent_counts_only_when_the_matcher_has_skill():
    rows = {g["name"]: g for g in _v()["evidence"]}
    assert rows["precedent"]["label"] == "precedent agrees"
    unproven = {g["name"]: g for g in _v(precedent_skill=dict(edge=-3.0, n=60))["evidence"]}
    assert unproven["precedent"]["label"] == "matcher unproven"
    assert unproven["precedent"]["tone"] == "neutral"
    assert {g["name"]: g for g in _v(precedent_skill=None)["evidence"]}["precedent"]["label"] == "matcher unproven"


def test_precedent_is_read_against_drift_and_needs_two_standard_errors():
    # A positive edge inside its noise is not skill (it used to be: edge > 0 sufficed).
    lucky = {g["name"]: g for g in _v(precedent_skill=dict(SKILL, edge=3.0, edge_t=1.1))["evidence"]}
    assert lucky["precedent"]["label"] == "matcher unproven"
    assert "assuming the target's own drift" in lucky["precedent"]["detail"]
    # "68% rose" where every window rose 65% is drift, not agreement.
    drift = {g["name"]: g for g in _v(precedent=dict(PREC, base_positive_pct=65))["evidence"]}
    assert drift["precedent"]["label"] == "precedent split"
    assert "against 65% of every 10-session window" in drift["precedent"]["detail"]


def test_withheld_session_is_flagged_and_divergence_counts_are_not_a_risk():
    v = _v(mula=dict(MULA, asof_row_withheld=True, withheld_reason="market closed"))
    assert "market closed" in v["caveat"] and "risk" not in v


# ── What followed the read: tones come from measured records, not from values ──

def _split(t_with, t_against, n=400):
    side = lambda t: dict(n_claims=n, excess_bps=30.0 * t, se_bps=30.0, t=t)   # noqa: E731
    return {"with": side(t_with), "against": side(t_against), "t_diff": t_with - t_against}


READ = {"convergence": _split(-2.3, 2.1), "cross_section": _split(0.2, -0.1),
        "reversion": _split(2.5, 0.0),
        "closure": {"long": dict(n=500, narrowed_pct=60.0, closure_pct=20.0, price_share=8.0)},
        "history": dict(state="CHEAP", run=4, typical=2.0, cheap_pct=30.0, rich_pct=45.0,
                        mean_fvo=0.2, n=3000, spells=200)}


def test_a_reading_has_no_tone_until_it_is_graded():
    rows = {g["name"]: g for g in _v()["evidence"]}         # no read record at all
    for k in ("reversion", "cross_section", "convergence"):
        assert rows[k]["tone"] == "neutral"
    assert rows["mispricing"]["tone"] == "info"                # a size, never a forecast


def test_a_reading_that_has_hurt_shows_as_against_even_when_it_agrees():
    rows = {g["name"]: g for g in _v(read=READ)["evidence"]}
    # Swayam leans the same way as the claim, but claims made with it have lost.
    assert rows["convergence"]["label"] == "Swayam aligned"
    assert rows["convergence"]["tone"] == "against"
    assert rows["cross_section"]["tone"] == "neutral"          # |t| < 2: not measured either way
    assert rows["reversion"]["tone"] == "supports"             # P ≥ 0.8 and that bucket has paid
    assert "price did 8%" in rows["reversion"]["detail"]


def test_a_bucket_that_only_restates_the_call_record_has_no_tone():
    # Claims lose in both buckets alike (each t ≈ −2.5): the reading changes
    # nothing, so it must not show as hurting — the Record row carries that.
    same = dict(READ, cross_section=_split(-2.6, -2.4))
    rows = {g["name"]: g for g in _v(read=same, mula=dict(MULA, xs_consistency=0.9))["evidence"]}
    assert rows["cross_section"]["label"] == "blocks agree"
    assert rows["cross_section"]["tone"] == "neutral"


def test_the_read_says_what_followed_and_how_long_it_has_held():
    v = _v(read=READ, class_record=dict(RECORD, long=BAD))
    assert v["followed"].startswith("After the 4,000 past cheap sessions on this target")
    assert "price did 8%" in v["followed"]
    assert "Cheap for 4 sessions" in v["context"] and "typically last 2" in v["context"]
    assert "leans rich" in v["context"]
    assert "expected" not in v["followed"].lower()             # no model drift as a forecast
    fair = _v(mula=dict(MULA, fvo=0.1, pct_mispricing=0.002, valuation_state="FAIR"), read=READ)
    assert "no claim" in fair["followed"]


def test_no_expected_move_in_the_read():
    v = _v(read=READ)
    text = " ".join([v["headline"], v["limit"], v["followed"] or ""]
                    + [g["detail"] for g in v["evidence"]])
    assert "expected 10-d move" not in text and "0.90%" not in text


def test_inferred_print_mask_is_a_caveat():
    assert _v()["caveat"] is None
    assert "inferred" in _v(mask_inferred=True)["caveat"]


def test_swayam_reading_names_its_session():
    import pandas as pd
    v = _v(swayam_breadth={"oversold_pct": 60, "overbought_pct": 10,
                           "asof": pd.Timestamp("2026-11-30")})
    assert "30 Nov 2026" in {g["name"]: g for g in v["evidence"]}["convergence"]["detail"]


def test_an_edge_period_is_written_in_month_names():
    """The IC bars name their periods as the family writes a month, not "2016-01 → 2017-10"."""
    import pandas as pd
    from ui.components import _period_span
    assert _period_span(pd.Timestamp("2016-01-04"), pd.Timestamp("2017-10-31")) == "Jan 2016 → Oct 2017"
    assert _period_span("2021-01-04", "2021-12-31") == "Jan–Dec 2021"
    assert _period_span("2021-03-01", "2021-03-31") == "Mar 2021"
    assert _period_span("2021-03-01", "2022-02-28", two_lines=True) == "Mar 2021<br>→ Feb 2022"
    assert _period_span("", None) == " → None"          # not dates: as they came, never an error


def test_the_shown_t_is_the_one_the_gate_reads():
    # A pooled t above the bar beside "NOT LICENSED" would contradict itself.
    rec = dict(RECORD, long=dict(GOOD, t=3.4, t_dates=1.9))
    v = _v(class_record=rec, live=LIVE)
    edge = next(g for g in v["evidence"] if g["name"] == "edge")
    assert v["trust"]["t"] == 1.9 and "t +1.90" in v["limit"] and "t +1.90" in edge["detail"]
    assert "3.40" not in v["limit"] + edge["detail"] and edge["value"] < 1.0


def test_a_carried_swayam_reading_keeps_its_own_date():
    import pandas as pd
    from pipeline.verdict import breadth_at
    sw = pd.DataFrame({"Oversold_Pct": [30.0, 30.0], "Overbought_Pct": [5.0, 5.0]},
                      index=pd.to_datetime(["2026-12-23", "2026-12-24"]))
    day = pd.Timestamp("2026-12-24")
    assert breadth_at(sw, day, pd.Timestamp("2026-12-23"))["asof"] == pd.Timestamp("2026-12-23")
    assert breadth_at(sw, day, day)["asof"] == day and breadth_at(sw, day)["asof"] == day

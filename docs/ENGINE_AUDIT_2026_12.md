# Engine audit — Mūla and Swayam on real data (December 2026)

Both engines were run on every catalogue target (28 targets, panel through
2026-12-08, about 72,000 published sessions) and walked session by session:
what each engine published, what its parts were doing, and what happened next.
Every number below is measured on that run; the scripts are listed at the end.
Horizons are in sessions; a call is entered at the next close (lag 1).

## Mūla — the valuation

**How it works.** Log price is regressed, recursively and with slowly varying
coefficients, on the integrated factors of ~200 instruments and on named
asset-class blocks. Fair value at *t* is the one-step forecast of price from
the factors at *t* and the coefficients learned through *t−1*; the gap is
price minus that; FVO is the gap over GapScale, the one-step predictive spread.

| # | Finding | Measured | Resolution |
|---|---|---|---|
| M1 | **Fair value chases price.** After a gap opens, fair value closes ~4.4% of it per session; price closes ~0.2%. | slope of next-session ΔFV on the gap 0.044 (median), price 0.002; gap half-life 14 sessions | Disclosed (3.2.0 shows the per-target split). Not changed: freezing the coefficients 21/63 sessions halves the chase but leaves predictive content unchanged (below). It is what a level regression that learns from price does. |
| M2 | **No short-horizon forecast in the gap.** Neither FVO nor any variant tested predicts the next 5–63 sessions. | pooled rank IC +0.004 / +0.012 / +0.014 / +0.004 at 5 / 10 / 21 / 63; net of momentum, pooled t −0.41; per-target t symmetric around 0 | The Read says what followed on this target (3.2.0) and colours nothing it has not earned. |
| M3 | **Long-horizon content is long-term reversal, not valuation.** A slow gap (EMA, half-life 126) is contrarian at 63–252 sessions, but adds nothing once the trailing one-year return is in the regression. | slow gap alone t −2.1 at 63; with the 1-year return, t −1.5 (63), −0.3 (252); the 1-year return alone t −5.2 at 252 | Reported, not turned into a call: it is a reversal effect any price series shows, and it would be graded at a horizon the system does not trade. |
| M4 | **Rich lean was a filter artifact.** Rising assets read rich on most sessions because the regression had no drift term: fair value lagged a steady outperformance by drift ÷ catch-up rate. | mean FVO across targets matched drift ÷ (catch-up × GapScale) with slope 0.98, r 0.84; 27 of 28 targets had a positive mean | **Fixed (3.3.0):** a deterministic trend in the cointegrating regression (`VALUATION_TREND`). Mean FVO 0.23 → 0.00; positive-mean targets 27 → 14; rich/cheap 40%/25% → 32%/32%; band coverage 95.0% → 95.1%; 10/63-session IC unchanged. |
| M5 | **The gap is ~40% recent momentum.** | corr(gap, 21-session return) 0.41 (0.51 with the trend term) | Disclosed. Contrarian on the gap is partly anti-momentum; the Read grades it as issued. |
| M6 | **FVO is not "in units of the gap's typical size".** GapScale is a one-step forecast error; the persistent gap spreads wider, and wider later in the history as the regression's own errors tighten. | FVO SD 1.04 in the first published year, 1.25 after; |FVO| < 0.5 on ~⅓ of sessions | Copy corrected everywhere: "the gap in units of its one-session spread"; "within ±0.5" is no longer called "normal noise". |
| M7 | Band calibration | 95% band covers 95.0% (median), 94% in the first year | Sound; no change. |
| M8 | Replica predictors | closest panel instrument: Gold–Silver 0.78, Bitcoin–Ethereum 0.79, S&P 500–developed ex-US equity 0.84; no exact replicas | Sound; no change. |
| M10 | **Indian indices valued partly against themselves.** The Nifty 50 P/E series (index price ÷ slowly moving earnings) was in every Indian index's panel — the sibling indices were excluded, the P/E was registered later and was not. | daily r with the target 0.87 (Nifty 50), 0.71–0.86 (broad indices) — the closest predictor of all | **Fixed (3.3.0):** excluded from Indian index panels and Swayam's macro drivers. Gap size and band unchanged (median absolute gap 3.60% → 3.62%); the small momentum-signed 10-session IC it carried went (median +0.044 → +0.004). |
| M9 | ECM drift and P(price-side reversion) | drift rank IC −0.001 (3.2.0 audit); P ≥ 0.8 on 10% of sessions | Demoted and labelled in 3.2.0. |

## Swayam — the instrument's own read

**How it works.** Fifteen views of the target's own price (five lookbacks ×
price-only / macro-anchored, plus single-mechanism views) each produce an
oscillator in ±10; a view votes oversold below −5 and overbought above +5. Each
view is weighted by its causal, contrarian-scored hit rate, and net breadth is
the weighted share oversold minus overbought.

| # | Finding | Measured | Resolution |
|---|---|---|---|
| S1 | **Two views could never vote.** A single-mechanism view squashes one bounded part, so its oscillator topped out below the ±5 line (momentum alone ≤ 4.6). | L8·MOM and L52·FLOW crossed ±5 on 0.0% and 0.1% of sessions across all 26 targets | **Fixed (3.3.0):** a one-mechanism view is put on the full view's scale by the causal (expanding, previous-session) ratio of their standard deviations. Every view now votes on 22–37% of sessions. |
| S2 | **Net breadth is an inverted short-term return.** | corr(net breadth, 5-session return) −0.56 to −0.76 (median −0.71) on all 26 targets with OHLCV | Disclosed on the Swayam page (per-target correlation in the Net Breadth subtext); the breadth KPIs are no longer coloured as buy/sell. |
| S3 | **No 10-session information.** | net breadth rank IC +0.004 (median of 26; positive on 58%); per-view contrarian IC −0.04 to +0.01 | Shown as measured (Walk-Forward IC); the Read colours its row only on a measured record. |
| S4 | **Fifteen views are about three.** | effective number of views 3.1–3.6 | Already disclosed (Effective Views). |
| S5 | Skill weights barely move. | effective weight count 14.0 of 15; weight vs view IC r 0.41 | Working as designed (shrinkage and floor); no change. |

## What did not change, and why

* **The grading horizon (10 sessions).** The only horizon with any content is
  ≥ 63 sessions, and that content is long-term reversal (M3). Moving the call
  there would relabel a reversal effect as valuation.
* **The licence rule** — in 3.3.0. It is raised to two standard errors in
  3.4.0 (C5 below); the record itself is regenerated on the 3.3.0 engine
  (`data/priors/call_record.json`) and is unchanged by 3.4.0.

## Second pass (3.4.0): the information flow, end to end

The first pass asked whether each engine works. The second asks whether the
system, taken as one flow — Mūla → Swayam → convergence → grades → the Read
and every page — says only what the data supports. Re-run on the 3.3.0
engine, all 28 catalogue targets (25 with both engines). The purpose the flow
serves: say where an instrument sits against the macro cross-section, and
whether acting on that has ever paid.

### What every displayed reading is worth

Forward 10-session rank IC (offset-averaged, non-overlapping), median across
targets, and its correlation with what it may be restating:

| Reading | Where shown | IC (median) | Restates |
|---|---|---|---|
| FVO (the gap) | everywhere | +0.000 | 21-session return r 0.52 |
| Window z (21/63/252) | Mūla · Window Agreement | −0.003 … −0.010 | FVO r 0.81 / 0.91 / 0.98 |
| Window agreement (DDM) | Mūla | −0.011 | FVO r 0.64 |
| Gap percentile | Mūla, Overview | −0.001 | FVO r 0.91 |
| P(price-side reversion) | Read, Mūla, Universe | +0.015 | — |
| ECM drift | Mūla | +0.021 | — |
| Cross-section consistency | Read, Mūla, Universe | +0.000 | — |
| Swayam net breadth | Read, Swayam, Overview | +0.004 | 5-session return r −0.73 |
| Swayam average signal / MSF / MMR | Swayam, Convergence | −0.003 / −0.015 / +0.028 | 5-session return r 0.77 / 0.80 / 0.56 |
| Swayam HMM bull probability | Swayam · Regime | −0.001 | 21-session return r 0.39 |
| Swayam buy−sell signals, bull−bear divergences | Swayam | −0.001 / −0.000 | 5-session return r −0.64 / −0.47 |
| Consensus (50/50) | Convergence, Data | +0.004 | — |
| Stress | Precedent | +0.068 (82% positive) | one market-wide series: not 28 independent reads; not used for a call |

Nothing displayed carries 10-session direction. That is consistent with the
licence (no side licensed), and it sets the rule for the display: a reading
may be shown, but no colour, word or "risk" may imply a forward effect unless
a measured split earns it.

### Findings and resolutions

| # | Finding | Measured | Resolution |
|---|---|---|---|
| C1 | **Engine agreement is the trailing return.** Both engines read recent price: Swayam's lean equals −sign(5-session return) on 87% of sessions. | Agreement 66% (median of 25) vs 65% for a stand-in that replaces Swayam with −sign(5-session return) | Agreement is counted on observed Swayam rows only and shown beside the stand-in (`proxy_agree`, Convergence page). The Overview's "Engine Agreement" KPI is replaced by the measured **Price's Share of Closing**. |
| C2 | **Divergence events were an ungraded "risk".** The Read printed "N Mūla/Swayam divergence events" as a standing risk. | 8,871 events on 25 targets; one fell in the recent window of 70% of claims; claims after one: −15 ± 16 bps vs −57 ± 29 without | The risk line is gone. Events stay on the Convergence page, described, not counted against the call. |
| C3 | **The consensus has no content.** | IC +0.004 (consensus), +0.007 (its Mūla half), −0.020 (its Swayam half) | Shown, uncoloured; the page says what it is worth. |
| C4 | **Three Read rows echoed the call record.** A row's tone came from its own bucket's t, which mostly restates whether this target's claims lose overall (Bitcoin "blocks agree" t −2.86 while the split t_diff was −0.16). | 5 of ~170 bucket t's crossed ±2, all on targets whose call itself loses; no t_diff crossed ±2 | Tone comes from `t_diff` — whether claims with and against the reading differ — signed by the current bucket. |
| C5 | **A licence at one standard error is a coin toss across ten sides.** Five classes × long/short are tested at once. | P(some side ≥ 1 SE by chance) ≈ 82%; at 2 SE ≈ 21% | `LICENCE_T` 1.0 → 2.0, the same bar as every measured reading (`EVIDENCE_T`). No side is near either bar today (max t 0.51). |
| C6 | **Edge chips ignored their noise.** "MODEST EDGE" at IC ≥ 0.05 and "SOLID" at ≥ 0.10, with SE 0.06–0.09. | — | `edge_tier(ic, se)`: MEASURED EDGE / MEASURED NEGATIVE at ±2 SE, else WITHIN NOISE; colour only when measured. Positive-period counts are no longer coloured. |
| C7 | **Two Mūla quality cards pass by construction.** | ADF p ≤ 0.0002 on all 28; "R² vs Trailing Mean" 0.64–0.93 on all 28 (a one-step forecast that tracks price beats a 252-day mean) | Removed from the Mūla page and the System page (ADF / KPSS). In their place, **how the gap has closed**: narrowed on 60% of claims (median), but price did −4% of the closing (median; range −52% to +35%; above 50% on no target) — fair value moves to price. |
| C8 | **Sign colours without a record.** Window-agreement verdict cards, the ECM κ̂ and valuation-led-weight cards, the Convergence KPIs, the Universe cheap/rich counts and the Precedent median returns were green/red by the sign or size of a reading. | (IC table above) | Uncoloured. Only a licensed call (Overview) and a measured edge or split carry colour. |
| C9 | Stale or wrong text. | — | System and Convergence docstrings named sections that no longer exist; the System page graded "the valuation call (oscillator lean)" — it grades the linear lean; the Universe said "half a typical gap" for half a session's spread; Swayam's regime chart now says it describes the recent trend. |

### What the flow now says, on one target

Gold, 8 Dec 2026: CHEAP · NO GRADED CALL. After 601 past cheap claims the gap
narrowed 57% of the time and price did −4% of the closing; the commodity buy
side is t −0.14 against a bar of 2. Every row of the Read is neutral, because
no reading has changed how Gold's claims went. The page that used to say
"Engine Agreement 59%" now shows that a 5-session-return stand-in agrees 63%.

## Precedent (3.5.0): the analog base rate, walked forward

**How it works.** Each session's state (momentum, realised volatility, Mūla's
window breadth, FVO, stress, confidence, the ECM weights and κ̂) is matched by
Mahalanobis distance against settled history; up to 40 distinct episodes
(Theiler window 60 sessions) are kernel-weighted, and the share that rose
over each horizon is the base rate. The Read used it when the matcher's
walk-forward hit rate beat "the majority direction of the same windows" by
any margin.

Walked forward on all 28 targets with the live estimator, at every horizon,
with the target's own drift computed over the same settled pool at each date:

| Horizon | Matcher hit | Drift hit | Beat drift (t ≥ 2) | Lost to drift (t ≤ −2) | Rank IC |
|---|---|---|---|---|---|
| 1 | 50.7% | 52.0% | 2 | 9 | −0.00 |
| 3 | 50.3% | 53.1% | 0 | 10 | −0.02 |
| 5 | 51.3% | 54.4% | 0 | 8 | −0.00 |
| 10 | 52.4% | 54.5% | 0 | 6 | −0.02 |
| 20 | 54.2% | 56.4% | 0 | 4 | −0.00 |
| 60 | 54.2% | 59.0% | 1 | 2 | −0.09 |

(Hit = the analogs' majority direction; drift = the direction the target's
past windows mostly took, known at the time; windows where price did not
move are not scored.)

| # | Finding | Measured | Resolution |
|---|---|---|---|
| P1 | **The share that rose is uncalibrated.** It moves; outcomes do not. | 10 sessions, 7,058 pooled forecasts: said 25% → 57.7% rose; 43% → 56.8%; 61% → 55.7%; 88% → 53.5%. Outcomes sit at drift (~56%) | Every base rate is printed against the target's drift over the same pool (`pool_drift`; `base_positive_pct`, `excess_positive`). |
| P2 | **The matcher loses to drift.** Of 168 target × horizon cells it beats drift by 2 SE in 3 (chance) and loses in 39, concentrated on equity indices, whose secular rise the state-matched episodes ignore. | Table above | Skill is graded against the causal drift rule, paired, with SE and t (`edge`, `edge_se`, `edge_t`). |
| P3 | **"Skilled" was any positive edge, against a hindsight null.** The comparator was the majority direction of the same realised windows — not knowable when forecasting — and edge > 0 by any margin let precedent tone the Read. | — | The Read uses precedent only at `edge_t` ≥ 2 against drift, and then reads agreement as the share that rose *minus* drift. No target qualifies today. |
| P4 | **The "agrees" split was backwards in practice.** | Cheap claims, analogs agree: −0.03% vs drift; disagree: +0.78% (10 sessions) | Superseded by P3. |
| P5 | **No feature set rescues it.** | 10-session IC: live −0.024, market-only (momentum, vol, stress) −0.010, without Mūla −0.001, Mūla-only −0.012 | Features unchanged; nothing to tune toward. |
| P6 | **Stress, the one reading with a positive median IC in the second pass (+0.068 on 82% of targets), is one series counted 28 times.** | Cross-target correlation 0.95. Date-clustered by class at 10 sessions: US +0.098 ± 0.061, India +0.071 ± 0.063, commodities +0.069 ± 0.060, crypto +0.002, FX −0.014; later-half ICs ≈ 0; carried by the 2016, 2020 and 2022 episodes | Not adopted. Recorded here so it is not re-discovered as an edge. |
| P7 | **The page headline picked the "strongest" of six horizons** (by edge, without its noise), and coloured bars by the sign of the edge; analog cards coloured the valuation state. | — | Bars are the edge against drift with ±2 SE whiskers, coloured only at \|t\| ≥ 2; the headline counts horizons that beat or lose to drift; the target's own calibration is printed; state chips are uncoloured. |
| P8 | **A flat window decided hit rates on stale-print series.** A zero median never scores, which first made the matcher look skilled on Cotton and Copper at 1 day (an artefact of this audit's own first comparator). | Cotton 1d "t +33" before the fix | Both sides call direction as their majority (share rose ≥ 50%); windows where price did not move are not scored. |

## Scripts

`harness2.py` (all targets, views, OHLCV), `mula_probe.py`, `mula_pred.py`,
`mula_horizon.py`, `mula_slow.py`, `mula_partial.py`, `structural.py`,
`trend_ab.py`, `swayam_probe.py`, `swayam_after.py`; second pass: `conv.py`
(convergence, divergences, agreement vs stand-in), `sec.py` (every displayed
reading's IC and what it restates); precedent: `prec.py` (walk-forward, four
feature sets), `an.py`, `live.py`, `stress.py`, `skill_new.py` — run against a pickled
panel; kept with the session's audit outputs, not in the repository.

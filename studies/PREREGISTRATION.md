# Pre-registration — can any reading of Mūla's gap earn a call?

Written and committed **before** `studies/run_study.py` was first run.
Registered 2026-11-11.

## Question

The shipped call (claim when |FVO| ≥ 0.5, contrarian) has no pooled edge
(`data/priors/call_record.json`). Does any of a fixed, short list of
alternative readings of the same valuation have one?

## Sample

- Targets: every catalogue target that is a price (sheet-sourced valuation
  ratios excluded) and passes the liveness check in `pipeline/prep.py`.
- History: from each target's first published valuation.
- **Holdout: the final 252 published sessions of every target.** No study
  script reads them, except `run_study.py --final <candidate>`, which may be
  run **once** per candidate, only for a candidate that cleared the
  development bar, and whose output is committed with the run.

## Grading

Exactly the production grader (`convergence.intelligence`): a claim dated *t*
is entered at the close of *t + EXECUTION_LAG* and held for the candidate's
horizon; each claim is scored in excess of always holding its direction on that
target; outcomes are divided by the target's forward-return SD and pooled
across all targets with `studies/pooled_record.pool` (one independent
observation per *h* claims per target, count halved for cross-target
dependence).

## Promotion bar

Development sample, pooled over all targets:

1. `t ≥ 2.0`, **and**
2. hit rate above the any-day base, **and**
3. positive mean excess in at least 4 of 6 consecutive calendar blocks.

Then, on the holdout (`--final`): mean excess > 0 and hit rate above base.

A candidate that clears both replaces the claim rule in `core/semantics.py`;
`studies/pooled_record.py` is then re-run and the licence in `core/trust.py`
decides, per asset class and side, whether it is printed as a call.

## Candidates (fixed)

| ID | Reading | Claim rule |
|---|---|---|
| C0 | the shipped call | contrarian, \|FVO\| ≥ 0.5, h = 10 |
| C1 | causally centred | FVO minus its own EW mean (half-life 126 sessions, lagged one row); contrarian, \|x\| ≥ 0.5, h = 10 |
| C2 | causal rank | FVO's expanding percentile among its own past (`GapPercentile`); buy below 0.20, sell above 0.80, h = 10 |
| C3 | cheap only | C0 restricted to buy claims |
| C4 | shorter hold | C0 at h = 5 |
| C5 | cross-sectional | each day, within an asset class with ≥ 3 valued targets, buy the cheapest third by FVO and sell the richest third, h = 10 |
| C6 | fast memory | C0 on an FVO refit with coefficient discounts (0.995, 0.998, 0.999) |

Seven candidates, one bar. Adding a candidate requires a new dated section in
this file **before** it is run, and raises the development bar for every
candidate added after this registration to `t ≥ 2.0 + 0.25 × (number added)`.

## What is not allowed

- Changing a candidate's rule, threshold or horizon after seeing its result.
- Reading the holdout for any purpose other than the one `--final` run.
- Reporting a per-class or per-target result as a promotion. Per-class
  figures are printed for information; the bar is the pooled one.

---

## Second registration — 2026-12-24: can the price's own trend earn a call?

Written and committed **before** `studies/trend_study.py` exists or any of its
numbers have been computed. The first registration's candidates (C0–C6) all
failed its development bar; every reading the system displays was measured at
10 sessions in December 2026 with no directional content
(`docs/ENGINE_AUDIT_2026_12.md`). This registration asks a different question:
whether the documented time-series trend effect (Moskowitz, Ooi and Pedersen
2012; Hurst, Ooi and Pedersen 2017) is present in this universe strongly
enough to license a call under this system's own grader.

### Candidates (fixed)

| ID | Reading | Claim rule |
|---|---|---|
| T1 | twelve-month trend, skipping the last month | every session: buy if log P(t−21) − log P(t−252) > 0, sell if < 0; h = 21 |
| T2 | three-month trend | every session: buy if log P(t) − log P(t−63) > 0, sell if < 0; h = 21 |

Two candidates are added, so the development bar is **t ≥ 2.0 + 0.25 × 2 = 2.5**.

### Sample

- Targets: `studies.pooled_record.graded_targets()` (the 27 prices of the call record).
- Prices: each target's `pipeline.prep.prepare(df, target).price` on the kept panel
  (`tattva-data`, through 2026-12-23).
- Published: every session on which the rule is defined (252 or 63 prior sessions).
- **Holdout: every session dated 2025-11-12 or later** (a fixed date, not a count,
  so it cannot move as the panel grows). The development run truncates each price
  series at the day before it, so no development claim's forward window reads it.

### Grading and bar

Exactly `convergence.intelligence.claim_outcomes` (entered at the close of
t + EXECUTION_LAG, excess over always holding the claimed direction on that
target) pooled by `studies.pooled_record.pool`, as in the first registration, and
the same three conditions: pooled t ≥ 2.5, hit rate above base, positive mean
excess in at least 4 of 6 consecutive blocks.

One condition is **added** (it can only make passing harder): the cross-target
dependence the pool's fixed discount of 2 approximates is measured directly.
Each session's claims are averaged across all targets (one number per date),
those daily means are taken every h sessions (non-overlapping), and the t of
their mean must also be ≥ 2.5.

A candidate that clears development is read once on the holdout
(`--final T?`); it passes if the holdout's mean excess is positive and its hit
rate is above base. Only then may it be proposed as a call, and it would enter
the call record and the licence per asset class and side like any other.

### Reported for information only (not a promotion)

Per class and side; horizons 5, 10, 21 and 63 sessions; and, for sizing rather
than direction, each class's Sharpe ratio of holding long with exposure scaled
by the inverse of the trailing 21-session variance (capped at 2×) against
holding long unscaled.

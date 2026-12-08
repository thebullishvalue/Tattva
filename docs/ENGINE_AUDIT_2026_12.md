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
* **The licence rule.** It already refuses to call a side whose pooled record is
  not at least one standard error above holding; the record is regenerated on
  the 3.3.0 engine (`data/priors/call_record.json`).

## Scripts

`harness2.py` (all targets, views, OHLCV), `mula_probe.py`, `mula_pred.py`,
`mula_horizon.py`, `mula_slow.py`, `mula_partial.py`, `structural.py`,
`trend_ab.py`, `swayam_probe.py`, `swayam_after.py` — run against a pickled
panel; kept with the session's audit outputs, not in the repository.

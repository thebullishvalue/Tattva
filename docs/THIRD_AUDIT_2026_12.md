# Third audit — the mathematics (28 Dec 2026)

Every estimator was compared with a closed form, a simulation whose answer is
known, or both. Fixes were chosen because the old formula was wrong, not because
of what they do to call performance, which is reported at the end as it came out.
Real-data figures use the panel through 24 Dec 2026.

## What was wrong

**1. The noise edge of the factor model.** The number of factors is the count of
correlation eigenvalues above the Marchenko–Pastur edge, which needs the
effective sample size of exponential weights. That is `(1+λ)/(1−λ)`; the code
used `1/(1−λ)`, half of it.

| Memory (sessions) | Largest eigenvalue, 186 shuffled return series | Edge before | Edge now |
|---|---|---|---|
| 126 | 2.92 | 4.04 | 2.94 |
| 252 | 2.30 | 2.94 | 2.27 |
| 504 | 1.92 | 2.27 | 1.84 |

The typical number of factors goes from 12 to 14. The band still covers 95.0%
of sessions. The formula reads closed markets as a slightly shorter history; on the
panel's real closures that puts the edge under 1% high, nearer to simulated noise
than the exact value, so it stands. Where the asset-class blocks carry all the weight today, today's
valuation does not change.

**2. Reversion that happened before the entry.** The error-correction layer
regressed each session's price change on the previous session's gap. The panel
row of a session holds closes from markets that shut after the target did, so
part of that gap is news the target catches up with at its next close, which is
the price a call is entered at. The gap is now dated one entry lag further back.
Ordinary least squares t of the reversion coefficient:

| | Gap one session back | Gap a call could have used |
|---|---|---|
| USD/INR | 4.98 | 0.52 |
| S&P 500 | 2.99 | 0.50 |
| Nasdaq 100 | 2.63 | 0.48 |
| Dow Jones | 2.54 | −0.03 |
| Nifty 50 | 2.25 | −0.42 |

P(reversion) averages 0.53, from 0.60, and is 80% or more on 5% of sessions,
from 10%. On these targets there is little evidence that price closes the gap.

**3. Precedent's distance depended on units.** The covariance was shrunk toward
one common variance while features ran from ±100 (breadth) to 0.005 (realised
volatility). Volatility's variance was inflated 800 to 86,000 times, so it could
not affect a match. Features are now divided by their own spread first. For the
last session, 6 of Gold's 40 nearest states and 12 of the Nifty 50's are the
same as before.

**4. Precedent graded a different matcher.** The walk-forward could draw on
states 11 sessions old; the live matcher leaves out the last 61. Both now leave
out 61. The matcher still does not beat the target's own drift: over 26 targets
it is right 52.2% of the time against 55.0% for drift, from 51.7% against 54.9%.

**5. A typed fund valued against itself.** 131 US funds that can be typed as a
stock are also panel inputs. A fund's own column is now excluded, and a US equity
fund takes the index targets' exclusions. A second pass (3.21.1) found the same
fault in funds that are not inputs: GLD against gold futures, VOO against the S&P
500's sectors. Any series whose five-session moves rank-correlate 0.95 or more
with a typed symbol, over their first 504 sessions together, is now left out of
its valuation. Of 42 symbols tried, 38 had the history to be valued; the
tracking funds were caught and none of the 14 single stocks was (the closest, ExxonMobil with its sector,
reads 0.92). Two trackers fall short of the line and keep their metal: CPER
(copper) and GOLDBEES (gold in rupees).

**6. Smaller.** Swayam's view weights counted overlapping ten-session outcomes as
independent (net breadth moves 2.5 points on average, correlation 0.995 with
before). The regime filter gave a model that assigned a session no probability a
log likelihood of 0, above models that explained it. The Ornstein–Uhlenbeck mean
kept the intercept of the uncorrected slope. A closing-run poll could save when it
was told not to.

## What was checked and is right

- The valuation regression equals the conjugate closed form to 1e-14 without
  discounting, and weighted regression with it.
- EWMA moments, the online AR(1), the half-life bias correction, the robust
  z-score and the shrinkage formula match their definitions.
- Cutting 150 or 300 sessions off the end changes no earlier value in any of the
  45 output columns (Gold, Nifty 50, USD/INR).
- The grader is not biased. On prices resampled in 20-session blocks, with
  nothing to find, the engine refitted 42 times gives a mean t of 0.08. The
  pooled gate gave no false licence in 240 draws. Its t has a standard deviation
  of 0.5 to 0.7 rather than 1, so it is conservative.

## What the fixes do to the record

| Smaller of the pooled and date-clustered t | Buy before | Buy now | Sell before | Sell now |
|---|---|---|---|---|
| Commodities | +0.09 | +0.12 | +0.79 | +0.55 |
| Currencies | −0.06 | +0.38 | −0.29 | +0.29 |
| Crypto | −1.09 | −0.79 | −0.84 | −1.09 |
| Indian equities | −0.73 | −0.60 | −0.65 | −1.43 |
| US equities | +0.17 | +0.40 | +0.60 | +0.60 |

No side reaches the licence (2.6). None of these changes is evidence either way.

## What stays open

- **The word is fragile.** Correcting the edge moved it on about a quarter of past
  sessions, as changing any two inputs does. Gold went from fair (+0.12) to cheap
  (−0.99) on the last session. Averaging over model versions would steady it; that
  would be a new candidate and has to be registered first.
- The predictive spread is an expanding average, so it adapts slowly to a change
  in volatility.
- The "unprecedented" test compares the nearest state's distance with the law for
  a distance to the mean, so it fires rarely.

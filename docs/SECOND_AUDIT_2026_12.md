# Second full audit — December 2026

This audit covers the system as of 3.11.0, including the first full audit
(`docs/FULL_AUDIT_2026_12.md`) and its fixes. It started with what that one
skipped or took on trust. Data: the archive through 24 Dec 2026, 3,126 sessions,
210 series. Fixes ship in 3.12.0.

## Verdict

Two defects were in the numbers themselves, and the first audit had passed
both. One was a real look-ahead in Mūla's factor model. The other was a data
screen that deleted genuine prices from March 2020. Both are fixed, and past
and current readings move because of it (below). The conclusion does not move:
no side of any class clears the bar, and no call is printed.

## Findings

| # | Area | Finding | State |
|---|------|---------|-------|
| T1 | Mūla | **Look-ahead.** The test of whether the correlation matrix had moved enough to rebuild the factor basis counted instruments not yet admitted, each a 1 on the diagonal. A series that began printing in April 2021 (India 5Y G-Sec) changed Gold's valuations from November 2017 on, by up to 0.20 (0.32 on the Nifty 50) | fixed |
| T2 | Data | **The glitch screen deleted real prices.** Of 92 prints set aside, 8 were on market-wide sessions in March 2020, among them US utilities −11% on the 16th and the 30-year yield's record low on the 9th. On those sessions 35–62% of the panel had moved beyond five times its usual day; at most 9% had on any other session with a print set aside. A print is no longer set aside when a fifth of the panel has. The cost: one of the eight, India 8-13Y G-Sec on the 16th (20.86, 24.91, 20.87), is probably a source error and is now kept | fixed |
| T3 | Universe | Refresh kept the old scan on the page when only the newest prices had changed, which is the usual refresh, so Universe and Overview could disagree | fixed |
| T4 | Overview | The t shown beside NOT LICENSED was the pooled one, while the gate reads the smaller of two; the evidence bar was scaled to 2.0, not 2.6 | fixed |
| T5 | Overview | "Class Record" was the called side's; "This Target" beside it was both sides' | fixed |
| T6 | Overview | Swayam's breadth was dated to the valuation's session when it had been carried from an earlier one | fixed |
| T7 | README | The record table was six weeks old, and the text gave the licence bar as t ≥ 1.0 (it is 2.6). The study now writes the table and a test holds it to the record | fixed |
| T8 | Pages | Four statements were wrong: Mūla said "1m, 1q and 1y alike" beside "33% of windows"; Swayam said price "looks depressed" on 12% of its views; the Data page misstated the sign of the two leans; Convergence coloured agreement green and disagreement red though it says neither is good or bad | fixed |
| T9 | Ledger | "The first closing Read stands" held when a run saves, but not when two overlapping saves merge | fixed |
| T10 | Docs | 3.11.0 said the backtests show an edge of about 0.15 SD a call. They show none: 0.15 is roughly what would just clear the bar. The −1.09 it gave to crypto long is crypto short's | fixed |

## What the two data fixes change

Measured on the 27 targets with a stored 3.11.0 history, T1 and T2 together:

* The valuation word changes on **16% of past sessions** (30% at most, on Nifty
  IT). Cheap turns to rich or the reverse on 1.0%.
* Against the kept 24 Dec Reads, 7 of 28 change word and none crosses from cheap
  to rich. This comparison also includes prices Yahoo revised since. The largest
  move is Cotton, +2.34 to +1.41.
* The gate's t runs from −1.10 (crypto long) to +0.52 (US long); it ran from
  −1.09 to +0.47.
* Kept Reads are never edited. Replay compares only Reads of its own version, so
  the first 3.12.0 closing run reports it as skipped.

**The word is fragile.** Eight prints and one rebuild rule, out of some 600,000
prints, were enough to move one past word in six. The recursion carries a small
change forward for years. A word near ±0.5 is a soft statement, and only the
pooled record should carry weight.

## Checked and found sound

* **Causality, harder than before.** The whole pipeline (every engine, every
  Swayam view, convergence, the consensus; 203–221 columns) was run with the last
  1,000 or 1,300 sessions removed, and with the last 250 replaced by random
  prices. Earlier values are identical: Gold, Nifty 50 and Bitcoin before the
  fixes at 1,000 and 250; USD/INR after them at 1,300 and 250. Mūla alone agrees
  for Gold after cuts of 1,150, 1,300 and 1,450 sessions.
* **The glitch screen is not hindsight that matters.** It can only confirm a bad
  print a session later. On 14 such days, a Gold Read made that day differs from
  today's record by at most 0.08, with the same word.
* **Displayed numbers.** Fair on 37% of sessions, deep on 9%, and the 95% band
  covers price on 95.05%.
* **Every page rendered** in a browser on the archive's data, for Gold, Nifty
  Pharma and Bitcoin, plus a full catalogue scan: 28 of 28 valued, no errors.
* **The closing run** end to end on a copy of the store: 28 Reads computed, none
  failed, kept Reads left as they were.
* **Secrets.** No GitHub token appears anywhere in the public repository's history.

## Open

* **Bitcoin.** The contrarian read has lost there: IC −0.19, 3.2 standard errors
  below zero. It is the largest of 27 targets, so partly selected. Trading its
  reverse would be a new hypothesis, to be registered in
  `studies/PREREGISTRATION.md` before it is tested.
* **One doubtful print still set aside:** US Senior Loan on 31 Mar 2020 (+2.4% and back),
  on a session when only 3% of the panel moved that far.
* B1 (a second glitch test) and B2 (futures rolls) from the first audit.
* No closing run on 3.11.0 or later had happened when this was written.
* Not re-examined line by line: the ECM and regime modules, Swayam's internals
  and the stock-symbol resolver. The causality tests cover the outputs of the
  first three, not their design. Free-typed stock targets were not run.

# Full system audit — December 2026

> **Corrected by the second audit (`docs/SECOND_AUDIT_2026_12.md`, 3.12.0).** "Everything was on
> the list" overstated this one: the pages were read in code and never rendered, and its
> causality test cut only 20 sessions, which could not see the look-ahead found since.

Everything was on the list: the nightly operation, the data layer, the
causality of every engine output, the grader and the gate, the ledger and the
live record, the displayed claims and the docs. Each item was checked against
the real archive (`tattva-data`, panel through 23 Dec 2026, 210 series, 3,125
sessions; 224 closing Reads, sessions 14–24 Dec), not only against the tests.
Fixed findings ship in 3.11.0; the rest are stated with their measurement and a
recommendation.

## Verdict

The engines are causal and deterministic on real data, the grader is exact,
and the nightly run does what it says. Three findings concerned **the live
record**, the part of the system that will in time decide whether a call is
printed. Each would have let that record count calls more favourably than
they could have been traded. None had touched a displayed call yet, because
no class side clears the backtest bar and no live call has matured. All three
are fixed before the live record counts its first call.

## Findings

| # | Area | Finding | Severity | State |
|---|------|---------|----------|-------|
| A1 | Ledger | A later closing run replaced a timely closing Read. On 23 Dec the 02:50 UTC Read was replaced by the 12:42 UTC backup run's, read from revised prints | important | fixed |
| A1b | Live record | Live calls were entered `lag` sessions after the Read **whatever time it was issued**. 110 of the first 224 closing Reads were issued after that close (the 14, 16, 17, 22 and 23 Dec sessions; e.g. the 23 Dec Indian Reads at 18:12 IST on the 24th, after the Nifty had closed) | important | fixed |
| D1 | Gate | The 3.10.0 live confirmation was "≥ 10 independent calls and not below the backtest's hit rate". At that count, with the halving, a side right 20% of the time live against a 55% backtest is still "in line", so it confirmed almost anything | important | fixed |
| D2 | Live record | The live test compared raw hit rates. In a trending live window, a side's raw hit rate tracks the drift, not the call | moderate | fixed (confirmation uses excess) |
| A2 | Security | The public repository's Actions cache held `~/.cache/tattva`: the private archive's mirror and the fetch cache's panels. A pull request's workflow can restore its default branch's caches | moderate | fixed (cache holds only Numba's kernels); **old caches still to delete** |
| A3 | Security | `TATTVA_STORE_TOKEN` was in the job's environment, so `pip install` and every action could read it | hardening | fixed (one step only) |
| A4 | Ledger | Crypto's note said "read about 22.5 hours into the UTC day's bar" on every Read. Runs start one to five hours late, when the bar is complete | minor | fixed (the note states the real time) |
| A5 | UI | The pending-licence text showed the *discounted* count against a threshold applied to the *undiscounted* count | minor | fixed |
| B1 | Data | The glitch screen misses a bad print when the real price moves across it: USD/NOK 20 Mar 2020 reads 10.78, **7.74**, 11.76 | moderate | recommendation |
| B2 | Data | Continuous futures record roll gaps as price moves: Cotton (a target) −11% on 10 Jul 2017 and −27% on 24 Jun 2022, Corn every mid-July, Cocoa 2024 | moderate | recommendation |
| B3 | Data | No committed snapshot for the two sheet targets (Jeera, Nifty 50 PE). A cold start with the sheet down has no series. The module says so | minor | as documented |

### A1 — the first closing Read of a session stands

`ledger.record_closing` replaced an earlier closing Read whenever a later run
came to a different one. The backup run at 05:31 UTC, and any manual run, reads
the same session hours later from prints the source has since revised. So it
re-issued the session, and the timely Read was gone from the store (it survives
only in `tattva-data`'s git history, commit `24ab08c`). The store now keeps the
23 Dec closing Reads issued at 12:42 UTC.

Fix: a session's first closing Read stands. A later run fills only the targets
and sessions no closing run has written. That makes the workflow's "after a
good night it writes nothing new" true. Test:
`test_the_first_closing_read_of_a_session_stands`.

### A1b — a live call is never entered at a close before its Read

The backtest enters a call at the close one session after the Read
(`EXECUTION_LAG = 1`), and that assumes the Read exists by then. Live, it often
did not. Reads issued late (slow GitHub starts, waits for the source, the
backup run) are graded from an entry that had already printed when they were
issued.

| Session | Issued (UTC) | Reads whose lag-1 entry close was before issue |
|---|---|---|
| 14 Dec | 16 Dec 09:56 | all 28 |
| 16 Dec | 18 Dec 01:41 | all 28 |
| 17 Dec | 19 Dec 01:30 | all 28 |
| 22 Dec | 23 Dec 22:10 | the futures, the US indices, the Dollar Index and USD/INR |
| 23 Dec | 24 Dec 12:42 | the ten Indian targets |

Fix: `livecheck.entry_position` enters a call at the first close after both
`lag` sessions and the Read's `issued_at`. Each venue's close comes from its
exchange calendar: NSE 10:00 UTC, CME 22:00 UTC, NYSE 21:00 UTC. A crypto
day's bar closes at midnight UTC, and a currency with no calendar is taken to
close at 21:00 UTC (early, so a doubtful entry moves a session later). Test:
`test_a_read_issued_after_the_next_close_is_entered_at_the_close_after_it`.

The kept Reads are not edited: they are what was issued, when it was issued.
Only how they are graded changes.

### D1, D2 — the live record must show the edge, not merely fail to refute it

The hit-rate test (`z = (live − p) / sqrt(p(1 − p) / n_eff)`, below at −2) is a
watch for a break. It has almost no power at the counts the live record will
have for years. With the minimum ten independent calls and the halving
(`n_eff = 5`), "below" needs a live hit rate under about 10% against a 55%
backtest. With 50 independent calls it needs under about 29%. Using "not
below" as the licence's confirmation therefore confirmed almost anything once
ten independent calls existed.

Fix (`livecheck.confirmation`, `core.trust.licence`): a side is confirmed only
when all three hold:

* it has ten independent calls;
* its **live excess t** is at least `CONFIRM_T = 1.0`. That is each call's
  move in excess of holding its direction through the live window (the mean
  move over every matured closing Read of the target, CHEAP, RICH or FAIR),
  over the target's horizon-move standard deviation. It is pooled with the
  side's discount, the backtest's own units (`studies/pooled_record.py`);
* its hit rate is not below the backtest's.

Measuring against the live window's own drift removes D2.

What this means in practice: an edge just large enough to clear the backtest
bar (about 0.15 of a move's standard deviation per call, for a class with some 300
effective calls; the backtests show none today) needs some 45 effective calls before a
live t of 1 is even expected, which is years of closing Reads. That is the
honest answer to "when could a call be printed?", and the Read's pending text
now shows both numbers: independent calls of the ten needed, and live t of the
1.0 needed. The hit-rate watch still raises its notice when a side is clearly
below. Tests: `test_at_the_minimum_count_not_below_says_almost_nothing`,
`test_confirmation_needs_live_evidence_in_favour`, `test_the_gate`,
`test_a_backtest_that_clears_waits_on_the_live_record`.

### A2, A3 — the workflow

* The repository is public. `actions/cache` saved all of `~/.cache/tattva`,
  which holds the store's local mirror (`archive/`: the private repository's
  panel, bars and Reads) and the fetch cache's pickled panels. A workflow run
  for a pull request can restore caches created on the default branch, and
  could then upload them. The cache now holds `~/.cache/tattva/numba` only
  (key `tattva-numba-`). Every run downloads the archive afresh, about 16 MB
  through the token.
* **To do by hand:** in the repository's Actions → Caches page, delete the
  caches whose key starts `tattva-cache-`. They still hold the mirror. This
  session cannot reach that API.
* The token was a job-level variable, readable by the dependency install and
  by every action. It is now given to the closing step alone.

### B1 — glitches the screen misses

The screen (`data/fetcher.screen_glitches`) sets aside a print that jumps
10σ and comes back. "Comes back" means the next session undoes at least 90% of
the jump. When the true price moves across the bad print, the reversal is
partial and the print stays. USD/NOK reads 10.78, 7.74, 11.76 on 19–23 Mar 2020.

A midpoint test measured on the archive catches it: the print's distance from
the mean of its neighbours is over 10σ, the neighbours are closer to each
other than half the jump, and σ is the larger of the 250- and 20-session
robust scales. With the crowd rule it flags **18 prints** across the archive.
About fifteen are classic Yahoo currency glitches (USD/VND ×5, USD/TWD ×4,
USD/IDR ×2, USD/THB, USD/NOK, a bond ETF and a USD ETF). Two or three are real
one-day spikes: Mid-Term VIX Futures on 5 Aug 2024, and USD/TRY on 24 Nov 2021.

Recommendation: adopt it as a second test, with the two real spikes as
regression cases. It changes stored history's screened view, so it should ship
with a regenerated call record. No catalogue target is affected; all 18 are
inputs to the cross-section, so the effect on any Read is small.

### B2 — futures rolls

`=F` series are Yahoo's continuous front month, so a roll to a contract at a
different price is recorded as a move. On a target this distorts its own
return history: Cotton fell 27% on 24 Jun 2022 when the July contract rolled
off. Excluding the roll needs contract-level data, which Yahoo does not
provide. Recommendation: flag known roll dates for the six futures targets
from the exchange calendars' expiry rules, and leave those sessions out of the
grader's forward returns. That is a pre-registered change to the record, not
a silent one.

## What was checked and held

* **The nightly run.** Runs 51587107936 (backup, 24 Dec) and 51711256041
  (night of 24 Dec) both succeeded, wrote 28 Reads each, replayed identical,
  and grew the store by 68–71 KB (repository 15.9 MB).
* **The panel.** The index is unique and monotonic, with no weekend rows and
  no non-finite values. The only values ≤ 0 are the 13-week T-bill yield
  (a raw yield, left out of valuation by `prepare`) and crude oil's −37.63 on
  20 Apr 2020 (a missing cell to the valuation, which models log prices). The
  print mask covers all 3,125 × 210 cells.
* **Causality on real data.** Each target was run end to end on the real panel
  and again on the panel cut 20 sessions short: Gold, Nifty 50, Bitcoin,
  USD/INR and S&P 500, every engine and every column of the valuation series,
  Swayam's daily frame, the convergence frame and the hero series. They
  agree exactly on every shared session for all five targets.
* **The grader.** `call_outcomes` was re-implemented independently, as an
  explicit loop over sessions, and compared on all 27 graded targets: the
  difference is exactly zero. The pooling and its date-clustered t are as
  documented, and the holdout cut removes forward returns as well as signals.
* **The gate.** No side clears 2.6: the smaller t runs from −1.09 (crypto
  short, date-clustered) to +0.47 (US short). So no call is printed today,
  before or after these fixes.
* **The live record.** The real ledger was graded with the new code. 110
  entries move a session or more later, nothing has matured, and every side is
  "too few".
* **Replay.** It replays only Reads kept by the same version, so a change in
  the code is never read as a mismatch.

## Not changed, on purpose

* The kept Reads, including the 23 Dec ones issued at 12:42 UTC. The ledger is
  never edited; grading now accounts for when each Read was issued.
* The glitch screen and the futures series (B1, B2): each changes history and
  belongs with a regenerated, documented record.

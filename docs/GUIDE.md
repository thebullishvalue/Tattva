# Tattva · Guide

How Tattva works, how to read each page, and the data it runs on. The [README](../README.md)
is the overview; this is the detail.

## How It Works

**Valuation, in levels.** Mūla regresses log price on the integrated common
factors of the macro cross-section with time-varying coefficients:

```
p_t = alpha_t + sum_j beta_{j,t} F_{j,t} + e_t ,   F_{j,t} = sum_{s<=t} f_{j,s}
```

`e` is the gap. Two views — latent principal factors and named asset-class
blocks — are averaged by their own out-of-sample predictive evidence.
Leave-one-block-out refits give driver importance and the cross-section read.

**The gap is not a z-score.** It is divided by its own predictive SD, but its
tails are fat: |gap| ≥ 2 occurs about one day in ten. The pages print the gap's
percentile of its own history beside it.

**A stationary gap is not yet a trade.** A gap closes when either side moves,
and most of the closing is fair value moving to price. The reversion reading is
therefore the price-side error-correction coefficient: each session's price
change regressed on the gap as it stood when a position covering that session
would have been called. Regressed on the previous session's gap, as it was until
3.21.0, it also counted a market catching up overnight with news from markets
that close after it, which no call entered at the next close can capture.

**The panel is ragged on purpose.** A predictor that lists later keeps its
leading gaps and joins the cross-section when its own print count allows. No
predictor's listing date shortens the target's history, and a new predictor
does not change any row before its first print.

**A typed fund is not valued against what it tracks.** Type GLD and gold futures
leave its panel; type VOO and the US equity funds do. A fund that tracks loosely
can still be explained by its own underlying, and its gap is then tracking error.

**The call is graded as it is issued.** A claim is a session where the gap is
at least half its one-session spread. It is entered at the **next** close — the panel
row for a date holds closes from markets that shut after the target did — and
held ten sessions. Each claim is scored **in excess of always holding its
direction on that target**: on an asset that drifts up, a buy claim wins more
than half the time whatever it is conditioned on, so a raw hit rate grades the
drift. Dividend-paying targets are graded on a total-return level built forward
from the close.

**One target cannot license a call.** A single target has a few hundred
independent claims at most, which cannot tell an edge from noise. Claims are
pooled within the asset class (`studies/pooled_record.py` →
`data/priors/call_record.json`). A side's backtest **clears** when its excess
is at least 2.6 standard errors above zero **and** its hit rate beats the
any-day base (`core/trust.py`). Two things make that bar honest:

- *It is family-wise.* Ten sides (five classes × long / short) are tested at
  once, and only a positive excess licenses, so 2.6 (one-sided 0.5% per side)
  keeps the chance that any side clears on noise near 5%. At 2 it was about 21%
  each time the record was regenerated.
- *Dependence is measured, not assumed.* The record states two t's per side:
  `t` counts one independent claim per horizon per target and halves the count
  because a class's targets move together; `t_dates` averages each date's
  claims into one number first. The gate reads the smaller. On the Indian
  indices and crypto the halving understated the dependence (the record's
  `discount`: up to 3.3 on the Indian short side), by up to 1.4× in t for a
  rule that claims the same way across a class.

A side that clears is a **licence** only once the live record confirms it:
the closing run's own Reads of that class and side, graded the backtest's way,
must have ten independent calls, must show the edge itself (a live excess t of
at least 1.0: each call's move in excess of holding its direction through the
live window, over the target's move spread, pooled with the side's discount),
and must not be below the backtest's hit rate (`pipeline/livecheck.confirmation`,
counting only calls matured ten days before the Read, so a replay counts the
same). Until then the Read says the backtest clears and the live record is
pending, and prints no BUY or SELL. The backtest proposes; the live record
confirms. "Not below" alone is no confirmation: with ten independent calls a
side right 20% of the time live against a backtest's 55% is still in line. The
backtests show no edge today. One just large enough to clear the bar (about 0.15
of a move's spread a call, for a class with some 300 effective calls) would need
some 45 effective live calls to expect a live t of 1, which is years of Reads.

**Nothing looks ahead, and it is asserted.** Every published value is a
function of data available at its own date. `tests/test_causality.py` and
`tests/test_panel.py` fit Mūla on `data[:T]` and `data[:T-200]` and require
exact agreement on every shared date, on rectangular and ragged panels;
`tests/test_swayam.py` requires the same of Swayam's views, skill weights and
aggregate.

**What can still move a past reading.** The newest bar is still forming until
its session closes; it is published flagged `Provisional` and excluded from
everything that learns. And the panel's composition can differ between fetches
(a rate-limited ticker): the panel fingerprint in the run console says when it
has, and a predictor refilled from a cached snapshot is named in a warning.
The fetch always starts on the same date (`core.config.EPOCH`), so the
estimators' origin does not move from day to day.

## Reading the Pages

- **Overview** — the read, the class record and this target's own, how much
  of past gaps' closing price did, the six readings, then this target's past
  Reads as they were issued.
- **Universe** — every catalogue target's Read at the last close, as the nightly
  run issued it, cheapest first, with what changed since the close before. Each
  name opens that target on today's prices. A change is stated only between
  versions that value a target the same way (`core.config.VALUATION_SINCE`);
  otherwise the row says the engine was updated. It opens without a run, from
  the link on the start page or at `/universe`, and needs the data repository.
- **Mūla** — price against fair value with the oscillator and its no-claim
  band; the error-correction read; model quality; drivers; how broad the
  mispricing is across 1-month / 1-quarter / 1-year windows.
- **Swayam** — net breadth (each view counted by its weight), the effective
  number of independent views, which views carry weight, the regime underneath.
  A view's name is the sessions it looks back over and what it reads (`L22·PRICE`).
- **Convergence** — sign agreement beside its 5-session-return stand-in, the
  consensus, lean against lean, the divergences table (descriptive).
- **Precedent** — the base rate against the target's own drift, with how many
  equally close matches it is worth; the matcher's hit rate against drift's at every
  horizon (±2 SE) and its calibration on this target; the closest analogs.
- **System** — each engine's lean IC, the call's record by side for this target
  and its class, how the gap has closed (price vs fair value, by side),
  whether the data source is answering, and where the data is kept. Every IC is read against its own standard error.
  **Data** — the joined record, exportable.

**Addresses.** Every page and target has one: `/?target=Gold`,
`/mula?target=Nifty%2050`, `/?target=RELIANCE.NS`, `/?target=US:AAPL`. It can be
linked, bookmarked and reloaded, and Back returns to the target before.

**Sessions share finished runs.** A run on the same prints, day and version is
computed once per server (`pipeline/results.py`, at most 16 held).

## Data

- **Predictors:** `GLOBAL_MACRO_MAP` (bond, rates, credit, equity, sector,
  style, volatility, real-asset ETFs and indices) and `MACRO_SYMBOLS_YF`
  (commodities, FX) in `core/config.py`. Reciprocals and re-denominations of an
  instrument already present are not listed. Each target excludes its own
  near-replicas.
- **Swayam input:** the target's own OHLCV; its macro driver pool is the same
  panel, minus the target and its near-replicas.

Every external call goes through a two-tier cache, a consecutive-failure
circuit breaker, retry with backoff and a stale-snapshot fallback. A target
whose own price changed on fewer than half of its last 252 sessions is refused
as not live, and so is one whose source has posted nothing for more than ten
sessions (no live target has missed more than two in a row in three years).

**A target is valued through its own last print.** A session its source has not
posted yet is not valued, so a Read is never yesterday's price under today's
date. The closing run rebuilds a missing target's close from hourly bars where
it can. Fourteen crypto Reads kept before 3.13.0 (21 and 24 Dec 2026) were made
on the session before's price; they stay as issued, marked, and are not graded.

**The word depends on the inputs.** Dropping any two of the ~203 predictors changes
the cheap, fair or rich word on 15 to 30% of past sessions (three random pairs, four
targets, Dec 2026), and can move today's: Gold went from +0.12 to between -2.22 and
+0.84. A single word near ±0.5 is weak evidence. The pooled record is steadier: no
side came near the licence with either set of inputs.

**Limits worth knowing.**

- Prices are the traded close, not dividend-adjusted: an adjusted history is
  rewritten backwards on every distribution, which would repaint. Only the
  *grading* of dividend-paying targets uses total return.
- Continuous futures (`=F`) carry contract rolls as returns.
- Crypto is read on a five-day week, by both engines.
- The disk cache (`~/.cache/tattva`) is unpickled as found. Use it on a host
  you control.
- The record covers one decade that was a bull market for most of the
  catalogue — the regime in which a contrarian call does worst.

## Keeping the data

Streamlit Community Cloud keeps no files: every redeploy and every wake from
sleep starts on a fresh disk. Two things were lost each time. The panel's
history was rebuilt from one yfinance batch, and when that batch came back with
a few instruments rate-limited there was no snapshot on the new disk to refill
them from, so they fell out of the cross-section and every published fair value
moved (one instrument lost moved past fair values by a median 0.31%, up to 8%;
three, up to 24%). And nothing kept what the Read said: the record "as issued"
is rebuilt each run by today's code, so after any engine change it is what the
new code would have said.

As Vyāpti keeps NSE's archive, Tattva can keep both in a **private GitHub
repository** (`data/store.py`):

- **The panel's settled prints**, one file per month
  (`archive/panel/YYYY-MM.parquet`, about 25 KB each; about 4 MB from 2015). A
  cell is a value the source printed that session; a fill is never stored as a
  print. Every session but the newest is saved after a run, in the background.
  **Every version is kept**: when the source revises a print, the new value is
  added beside the old one, each stamped with when it was first seen (a month
  from before 3.8.0 holds one value per cell, counted as known from the start).
  The newest value is what every run uses; the values seen by any past moment
  can be read back exactly.
- **Each target's own bars** (`archive/ohlcv/YYYY-MM.parquet`, about 5 KB a
  month), as the closing run read them, versioned the same way: Swayam's input,
  kept so that a closing Read can be replayed.
- **A ledger of the Read** (`archive/reads/YYYY-MM.parquet`): one row per
  session and catalogue target, the Read the Overview showed (valuation state
  and oscillator, the signal, whether it was licensed, Swayam's breadth, the
  precedent base rate, the price, the version and the panel fingerprint). It is
  the last Read shown while that session was the newest, written when it was
  shown, from a live or cached pull only, and never rebuilt. Universe
  shows every target's newest closing Read ("The Last Close");
  Overview lists this target's own ("As Issued").

How a run uses it:

- **On a fresh server** the month files are listed and read once (about ten
  seconds for the whole archive; a server whose disk still holds them, from the
  mirror under `~/.cache/tattva/archive`, reads none). The live pull then starts
  120 days before the archive's last session rather than in 2015, and the two
  are merged.
- **The newest print is used.** Yahoo keeps rewriting a futures session's bar
  for a day or more after the close (Gold's 16 Dec 2026 print read 3700.3 the
  next morning and 3638.8 later). Wherever the live pull has a print it wins,
  and the archive keeps the earlier value beside it; a stored print fills every
  cell the pull has none for. A revision more than five sessions after the
  close is unusual, and a notice counts it.
- **The history stays small.** Every write of a month file adds the whole file
  to `tattva-data`'s git history, which cannot be trimmed through the API. A
  month is about 25 KB and a normal night writes three of them (~70 KB), so the
  repository grows by tens of MB a year. Two rules keep a bug from changing
  that: a write that would drop or alter a stored version or a kept Read is
  refused, and one process rewrites at most 8 MB of existing months a UTC day
  (enough to restate the whole panel once, as a rescaled series does; creating
  a new month does not count). A refusal shows on the System page as the
  archive's error, and the closing run then keeps no Read. The closing run
  saves the panel once while it waits for the source's bars, just before its
  Reads, not at every poll, and ends with one line on what it wrote and the
  repository's size, as a warning annotation past 2 MB a night or 500 MB in all.
- **A series the source rescaled** (an ETF's split, a unit change: the source
  restates the whole history) would arrive on the new scale over the live pull's
  120 days while the stored history stays on the old one, a false jump in every
  output that reads it. When the oldest prints of the overlap all differ from
  the stored ones by one common factor, the whole window is read again once, so
  the series runs on one scale; a notice names it. If that pull fails, the
  series is carried from the archive on its old scale until the next run.
- **Source errors are set aside.** Yahoo serves the odd bad print (USD/ZAR at
  -18% on 15 Nov 2024, back the next session). A print that moves more than ten
  times the series' usual daily move (and at least 1%), is undone to within a
  tenth the next session, and does so alone is treated as no print, the previous
  one carried. Alone means fewer than four series do the same that session, and
  fewer than a fifth of the panel moved beyond five times its usual day: in a
  market-wide session, as in March 2020, a real move can come straight back.
  About seven a year since 2015, nearly all thin currency pairs. The
  store keeps the source's value; the screen runs on every panel built from it,
  the closing run's and a replay's included. A large move on the newest print
  cannot be confirmed yet: it is used, and a notice names it.
- **An instrument the pull missed** is carried from the archive (its own stored
  prints, carried forward only over the sessions it missed, for at most ten
  trading days) and named in a notice, rather than dropped from the panel. A
  snapshot backfill rebuilds a column; this one is the same series.
- **If the live pull fails outright**, the archive's settled sessions are
  served and a notice says the newest session is missing.
- **Two servers saving the same month** both keep their work: each upload names
  the version it last saw, and when GitHub refuses it the two are merged by the
  rules above and the merge is uploaded.
- **If the repository cannot be reached**, the run is the live build and nothing
  is saved until it answers again; the System page says so.

**The closing run.** Left to the app, the ledger would hold only the Reads
someone opened, at whatever moment they opened them: rows chosen by attention
and timed by chance cannot be graded. So a scheduled job
(`.github/workflows/closing.yml`, running `python -m pipeline.closing`) reads
every catalogue target once a session at 04:01 IST (22:31 UTC), Monday to
Friday, after the US futures settle and before Asia opens. It builds the panel,
runs each target through the same engines and the same verdict the Overview
uses (`pipeline/verdict.py`), keeps the 26 Reads in one commit as the
session's closing Reads (`issued_by = "close"`), and saves the panel's settled
sessions. A closing Read is the session's record: it replaces the app's Read of
that session, and no later app Read replaces it. The first closing Read of a
session stands: a later run (the backup, a re-run, a manual run) only fills
targets and sessions no closing run has written, since a Read re-issued hours
later reads prints the source has since revised. A session the closing run has
not reached keeps the last Read the app showed (`issued_by = "app"`). Crypto
never closes; on schedule its closing Read is taken 22.5 hours into the UTC
day's bar, after a late start the bar is complete, and the row's `note` says
which. A run takes about twelve minutes (about 22 seconds a target).

GitHub starts scheduled jobs late at busy times (one to five hours in
December 2026), and for some hours after a session Yahoo takes its ETF, crypto
and non-US index bars away before posting the final ones: on 21-22 Dec 196 of
201 inputs carried Monday's bar mid-session, 51 at 01:45 UTC and 188 again by
04:15. A run landing in that gap would read a session Mūla withholds as an
incomplete fetch and date every Read one session early. So before reading, the
run measures the closed session as Mūla's gate does (of the instruments whose
venue was open, at least 60% printed; a market holiday, with few venues open,
counts as settled) and, while it falls short, pulls again every 15 minutes for
up to three hours (`pipeline.closing.wait_for_source`). Measured on every
session since 2018, the check would have waited on none.

Sometimes the daily bar never comes: on 22 Dec 2026 SPY's daily series went
from 21 Dec to 23 Dec, and so did most ETFs and the non-US indices, more than
a day after the close, while the source's hourly series held the whole
session. When the wait is spent, the run rebuilds each missing close from the
hourly bars (`data/hourly.py`): the last hourly close of the session the
venue's calendar gives, taken only if the bars reach the session's end.
Currencies, futures (whose close is a settlement), Treasury yields and the
volatility indices are never rebuilt; their daily bars arrive on time. Measured
against the source's own daily closes over a month (3,068 sessions, every
input), a rebuilt close is a median 0.02% away, 0.39% at the 99th percentile,
1.2% at most (an NSE index, whose close is a 30-minute average); crypto a
median 0.03%. The rebuilt closes are kept apart in the store (`hourly`) and
fill only cells the source has no print for, in the closing record, its replay
and the app alike, so a daily bar posted later wins. The Read's `note` says how
many inputs were rebuilt, and the app's notice rail names the sessions. If even
that leaves the session short, the run keeps the prints and no Read, rather
than re-issue the session before. A backup run at 11:01 IST (05:31 UTC),
Tuesday to Saturday, covers a night GitHub skipped; it measures the session
with the closes already rebuilt, so it does not wait again, and after a good
night it writes nothing new. On 22 Dec, rebuilt: 135 closes, 205 of 210 open
inputs, 28 Reads, the replay identical.

**The live record against the backtest.** The call record that licenses a
BUY or SELL (`data/priors/call_record.json`) is a backtest. The closing run's
Reads are the live record, kept as issued, and `pipeline/livecheck.py` grades
them the backtest's way: a CHEAP Read is a long call and a RICH one a short
call, the move is taken over the record's horizon entered a session after the
Read, on the target's final prints, and never at a close the Read was issued
after (`pipeline.livecheck.entry_position`, on each venue's own close time). The
23 Dec Reads were issued on 24 Dec at 18:12 IST, after the Nifty's 24 Dec
close, so an Indian target's 23 Dec Read is entered at its next close instead;
of the first 224 closing Reads, 110 were issued after the close a one-session
lag would have entered them at. Each class and side counts one
independent call per horizon per target, divided by the record's breadth
discount. It then asks whether the live hit rate is clearly below the
backtest's: two standard errors, once a side has ten independent calls. That
watch has little power for years, and does not confirm a licence (above). Graded
this way, every target's own Mūla calls since 2016 come back within about a
point of the record on all ten sides, so a gap is the live record's, not the
grading's. The System page shows the table ("Live Calls Against The
Backtest"), the closing run's log prints it nightly, and when a side is below,
the notice rail of every target in that class says so. Nothing else changes:
no engine reads it, so every kept Read still replays exactly; it is there so a
person looks.

**Replaying a Read.** The closing run first keeps what it is about to read (the
panel's prints through the closed session and each target's bars), then
computes every Read from the store's view at that moment, never from the live
frames. So any closing Read can be rebuilt later, exactly, from the values seen
by its `issued_at`, however the source has revised them since
(`python -m pipeline.replay Gold 2026-12-16`). Each night the run replays one
Read kept by an earlier run of the same version, a different target each night,
and fails the workflow (exit status 3; the Reads are still kept) if it does not
come back identical: the stored record and the Read disagree, or an engine is
not deterministic, and either is worth knowing the next morning.

**Grading a Read.** A Read is judged on what was known when it was issued and
on what then happened. It is kept as shown, draft prices and all; its outcome
is measured on the source's final values. Under As Issued on Overview, Price is
what the Read saw, Final price the session's final print, Since % and After % (the move over
the Read's horizon, blank until it has passed) run from Final, and Right says
whether a bullish or bearish Read pointed the right way.

It needs one repository secret in Tattva, `TATTVA_STORE_TOKEN`, holding the same
token as the app's `[storage] github_token` (Settings → Secrets and variables →
Actions). The Actions tab shows each night's run and lets you start one by hand
(Run workflow). A run keeps Reads only for the last session every market has
closed (the newest UTC day at least 22.5 hours old): on schedule that is the day
just ending; by hand at another hour it is the day before, never a session Asia,
or US futures after their evening reopen, is still trading.

**Keeping it running.** The nightly run can go quiet three ways, and nothing in
the app drives it, so two things guard it. GitHub disables a public
repository's schedules after 60 days without activity, and the run's commits
land in `tattva-data`, not here: each run ends by re-enabling its own workflow
through the API, pass or fail (the job's own token, `actions: write`), so no
commit is needed. That cannot revive a workflow already disabled, and it does
nothing for an expired token or runs that keep failing; so the app checks the
ledger itself and, when the newest closing Read is three business days old,
says on every page that the closing run has stopped, from which session, and
what to check (the workflow's state in the Actions tab; a token that expired or
lost access, to be replaced in both the secret and the app's `[storage]`). One
missed night is not reported. Missed sessions are not back-filled: a Read is
kept when it is issued, or not at all.

On today's data the merged panel is the live build exactly: the same columns in
the same order, the same values on every settled session, the same panel
fingerprint. The one difference is four print-mask cells: two India bond series
traded at the weekend Diwali sessions of 27 Oct 2019 and 14 Nov 2020, a row the
build drops, and the archive keeps that weekend's value as Monday's print where
the live build marks Monday as carried.

To set it up:

1. Create an **empty private repository**, e.g. `tattva-data`.
2. Create a **fine-grained personal access token** with access to that
   repository only and the permission *Contents: Read and write*.
3. In the app's settings on Streamlit Community Cloud (*Secrets*), add:

   ```toml
   [storage]
   github_repo  = "owner/tattva-data"
   github_token = "github_pat_…"
   # path   = "archive"   # folder in the repository (default)
   # branch = "main"      # default: the repository's default branch
   ```

Locally, `.streamlit/secrets.toml` (ignored by git) takes the same block, or set
`TATTVA_STORE_REPO` and `TATTVA_STORE_TOKEN` (optionally `TATTVA_STORE_PATH`,
`TATTVA_STORE_BRANCH`). The first run on an empty repository uploads the whole
panel once, a month per commit, in the background. Without these settings
nothing is kept and every fetch is the live build, as before.

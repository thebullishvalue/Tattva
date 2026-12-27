# The experience — December 2026

How Tattva should feel to use, what using it was actually like, and what changed.
Written before the work, then completed with the measurements after it.

## The vision

Tattva is a desk's morning instrument. Someone opens it to learn four things, in this order:

1. **Where does everything stand?** Answered on arrival, before any choice or wait.
2. **What changed since the last close?** Said by the system, not worked out by the reader.
3. **What is this one instrument, and why?** One click from the first answer.
4. **Has it been right?** Its own past Reads, as they were issued, beside today's.

Six rules follow.

| # | Rule | The bar it is held to |
|---|------|----------------------|
| R1 | Never make the reader wait for something already known | The last close shows on arrival; a finished run is never computed twice |
| R2 | An address is a place | A page and target can be linked, reloaded and bookmarked; Back goes back |
| R3 | One act, one click | Picking a target opens it |
| R4 | A failure explains itself and leaves a way on | No blank page and no raw error trace |
| R5 | Say a thing once, and say only what is true now | No repeated tile; no "0.00%" for a market that did not trade |
| R6 | Honest first | No call without a licence; a change made by our own code is never shown as the market's |

R6 outranks the rest: nothing here may make a reading look stronger than its record.

## How it was tested

The real app, driven by a browser as a person would use it, on live prices and an in-memory
copy of the data repository: arriving, opening a target, switching, reloading, Back and
Forward, a shared link, a second visitor, a phone (390 px), a laptop (900 px high), Paper and
Slate, a source that is down, an engine that fails, a dead feed, and no data repository.

## What using it was like, and what it is now

Seconds are single runs on one machine; the hosted app will differ.

| What a person does | 3.12.0 | 3.13.0 |
|---|---|---|
| Arrives and learns where all 28 targets stand | not possible without a scan of several minutes | 1–2.5 s |
| First Read after arriving | 46 s after the click | about 20–22 s |
| Switches target | 24 s, two acts | about 20 s, one act |
| Opens a target somebody on the server has already run today | 29 s | 3.5 s |
| Reloads the page | everything lost | same page and target, 3.5 s |
| Shares or bookmarks a target | the address named none | `/?target=Gold`, on any page |
| Presses Back | left the page showing another target | returns to the target before |
| The price source is down | blank page | the landing page, with the reason |
| An engine fails | raw error trace | which target, why, and Try Again |
| Reads the tape on a holiday | every price 0.00% | each market's last two prints |
| Uses a 900 px laptop | Refresh Data and Start Over hidden under the appearance switch | all of the rail visible |
| Runs from a phone's rail | the rail stays over the result | it closes |

## What the board exposed

Putting every target's last Read side by side showed two faults in the numbers that no
single page had.

**Fourteen crypto Reads were made on the day before's price.** The source had not posted the
coins' bars for 21 and 24 Dec when the closing run read them. Nine instruments in ten had
printed, so the session counted as settled, and yesterday's price was valued under today's
date (Bitcoin, 24 Dec: 46,998.79 used, 49,187.50 final). Now a target is valued only through
its own last print, the closing run rebuilds a missing target's close from hourly bars, and
those fourteen Reads are marked, kept as issued, and graded nowhere.

**Jeera had been dead since 5 Aug 2026.** Its sheet stopped, its last price was carried for 96
sessions, and it was read Cheap every night. The liveness rule looks at 252 sessions, so it
would have taken months more to notice. A target with no print for more than ten sessions is
now refused, with the date of its last one. In three years no live target has missed more
than two in a row.

## Not done, and why

* **A first run still takes about 20 seconds.** Most of it is Mūla fitting its history. The
  known ways to shorten it change how the valuation is computed; that needs its own study.
  Two different targets run at the same moment slow each other (41 and 48 s, on a machine
  that was also running the tests).
* **Back sometimes needs one extra press** after a page change. Streamlit 1.52 adds an entry
  of its own to the browser's history.
* **Crypto and Jeera show "no new price"** on the board until their next closing Read. For
  Jeera that is until its sheet is updated.
* **The landing page now shows the kept Reads to anyone who can open the app.** Before, one
  had to run a target to see its own.

## Afterwards (3.16.0)

The board stood on the start page and on Universe. It now stands on Universe alone, which
opens from one link on the start page and needs no run. The scan beside it was removed: it
took minutes to repeat, on newer prices, what opening a name says about one target.

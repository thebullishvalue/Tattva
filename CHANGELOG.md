# Changelog

All notable changes to **Tattva** (formerly **Nishkarsh**) are documented in this file.

The format is based on [Keep a Changelog 1.1.0](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning 2.0.0](https://semver.org/spec/v2.0.0.html).

Sections used: **Added · Changed · Deprecated · Removed · Fixed · Security · Performance · Docs**.

---

## [3.25.1] — 2026-12-31
### Fixed
- **The calendar's empty squares are empty again.** The days before the 1st and after the month's last were each drawn in a
  blue box, from 29 December. Only the highlighted day has a ring now.

## [3.25.0] — 2026-12-30
### Changed
- **The app opens in Slate.** It is the default in every app of the family, first on the switch, and what the browser draws before the page.
  Paper is one press away and stays chosen in the browser that chose it.
- **The look an earlier version kept is not used.** The old default was written down for everyone, chosen or not, and
  would have hidden the new one. Whoever wants Paper chooses it once more.

### Fixed
- **A number box's − and + are seen in both looks when they are off,** at the end of the box's range. They took their
  colour from the browser's own theme and were lost on the look that theme is not. A heatmap's ticks and
  the loading ring took theirs there too.

## [3.24.0] — 2026-12-29
### Changed
- **A page changes in one cut.** Each change went through an empty screen, with the footer thrown up it and the parts of the new page
  arriving one by one; the appearance changed in as many stages. Now the old picture stays until the new one is drawn,
  then gives way to it. Nothing fades or slides.
- **The menu marks a page at the press,** not when the server answers.
- **Nothing is washed out while it works.** A slow press faded the page to a third and back. It stays as it is; work past half a second
  is said by one still line at the top edge.
- **The first picture is light.** The app opened white, then black, then light.
- **A chart costs the browser far less to draw.** Some of the stylesheet's rules made it re-read the whole page for every label.
  They are written another way and look the same: all of Precedent
  is ready in about 1.2 seconds, not 1.6 to 2.3.
- **The appearance is changed by one drawing of the page.** Each press drew it twice, first in the old colours.
- **Less is sent.** The stylesheet goes without its notes, near half of it, and what the server sends is compressed.
### Fixed
- **A number being typed is not covered** by "Press Enter to submit form".

## [3.23.1] — 2026-12-29
### Changed
- **The band at the top shows more than one thing.** Beside the price it now gives the read.
  On a phone they stand on two short lines; a warning about the data takes the second.
### Fixed
- **The footer stays in one place.** It stood wherever the page ended, so on a short page it was part way up the screen. It now
  rests at the bottom of the screen there, and at the end of a longer page.

## [3.23.0] — 2026-12-29
### Added
- **The band at the top says where you are.** With the sidebar folded it was empty. It gives the page's name, and once the
  summary bar has scrolled away it shows the asset's price, its move and the state of the data,
  with a button back to the top. On a phone it keeps to what fits; a warning goes first.

## [3.22.2] — 2026-12-29
### Fixed
- **The name at the top of the sidebar has one shape in every app of the family:** the name, then one line under it. That
  line was in wide capitals, broke in two on most sidebars, and came within 5px of the « button. It now gives the
  name in its own script and what the app is; on a tablet's narrow sidebar, the script alone.
- **The « is in the middle of its button.**

## [3.22.1] — 2026-12-28
### Fixed
- **The note behind the small ? on a card is whole.** On a phone the left card's note ran up to 79px off the page, and
  on a desk some went under the sidebar. A note is now a little wider than its card, wherever the card stands.

---

## [3.22.0] — 2026-12-28
Every word on every page was read beside the code that makes the figure. No figure, call or kept Read changes.

### Fixed
- **The Record line was coloured by the wrong rule.** It turned green from 1.3 standard errors, and red when there was no record at all.
  It now takes 2 either way, as the note under the card says, and stays amber otherwise.
- **Green no longer means rich in two tables.** On Data and in Swayam's single views, a positive gap or signal (stretched up) was green,
  the opposite of the charts. Readings are now uncoloured.
- **Words that did not match the code.** κ answers to the gap two sessions before, not yesterday's. Under 50%, not 40%, the momentum-only
  forecast outweighs the two that use the gap. The walk-forward edge grades every session's lean, not only the calls. Swayam's shares count
  views by weight, up to fifteen of them. The live record's "Independent" is now the count its ten-call rule uses. Which engine has a
  measured edge is read from its grade, not written in.
- **One name, two figures.** Price's share of closing, the gap's half-life and "valuation-led" each named two things; each now says which.
- **On the board, σ was printed as Σ.**

### Changed
- **No loose lines.** The notes under tables and charts now stand in the foot of the panel they explain, "nothing here" stands in a box, and
  where the data is kept is one box on System.
- **Messages say what did not happen and what to do.** A page or analysis that fails no longer shows the program's own error; it goes to the log.
- **Plain words.** Yahoo Finance, market data and "Modelled 10-Session Move" in place of yfinance, universe and ECM drift, also in the
  downloaded file's column names. System's caches and circuit breaker are now "Data Source": how much was reused, and whether it is answering.
- **Help on every input**, and on Overview's cards.
- Swayam's views are ordered by the sessions they look back over, with upright labels.

## [3.21.3] — 2026-12-28
### Changed
- **Universe has a globe for its icon**, in the rail and on its page. Its four squares looked like Overview's, right above it.

## [3.21.2] — 2026-12-28
### Fixed
- **The log keeps to those who use the app.** Streamlit runs the app by itself every few minutes to see that it works, and
  each time read as a new visitor. The check is now said once, under the session `self`, and again only when its answer
  changes.

## [3.21.1] — 2026-12-28
### Fixed
- **A typed fund is no longer valued against the thing it tracks.** 3.21.0 left out a fund's own column, but GLD was still valued against gold
  futures, SLV against silver and VOO against the S&P 500's sectors. What a typed symbol copies is now found from its prices. No single stock
  tested is affected, and nor is any of the 26 targets.

## [3.21.0] — 2026-12-28
A third audit, of the mathematics: `docs/THIRD_AUDIT_2026_12.md`. **Published valuations change**: the word (cheap, fair, rich) differs
on about 26% of past sessions. No side of any asset class is licensed, before or after.

### Fixed
- **Factors that were real were being dropped as noise.** The noise edge used half the true effective sample size, so it sat about a third
  too high. Checked on shuffled returns, it now lands on the largest eigenvalue noise produces.
- **P(price-side reversion) no longer counts moves made before a call could be entered.** Most of the reversion shown for USD/INR, the
  Nifty indices and the US indices was the next session catching up with markets that close later. Readings of 80% or more fall from 10%
  of sessions to 5%.
- **Precedent matches on all of its features.** The distance depended on each feature's units, so breadth and the oscillator decided the
  match and momentum, volatility and reversion speed barely counted. Its printed skill is now that of the matcher shown.
- **A fund typed as a stock is no longer valued against itself.** 131 US funds that can be typed, such as TLT and XLK, are also inputs.
- Swayam's view weights counted ten overlapping outcomes as ten separate ones, so they moved too far on too little.
- The regime filter scored a model that could not explain a session above models that could.
- The reversion equilibrium estimate was scaled wrongly for slow gaps. No page prints it.
- A closing-run poll that must not save could save, when a rescaled series could not be read again in full.

## [3.20.1] — 2026-12-28
### Fixed
- **An update no longer breaks a page that is open.** Streamlit dropped the app's code file by file while pages were still
  reading it, and a page could fail with a KeyError. Changed code is now read all at once, one page at a time.

## [3.20.0] — 2026-12-28
### Added
- **The terminal says what was done with the app**, one line for each thing, always in the same columns: time, session, page, event,
  result, time taken, facts. A visit, a page opened, a setting changed, a run, a data source, a save, a download and a failure each have
  theirs, in a fixed set of words. A click that changes nothing adds no line.
- Every data source says how it was served: live, cached, from the archive or stale, how wide, and to which day.
- Nothing typed that Tattva did not recognise is written to the log.

### Fixed
- **A crash says what broke and where.** An analysis that failed left "Analysis failed" and nothing else.
- The log's clock is India's wherever the app runs. On the hosted app it read 5½ hours behind the pages.
- Failures that passed in silence have a line, with what the app did instead: an unreadable print record, backtest record, live record or
  last-good copy, rebuilt closes that could not be read, and a link or symbol that leads nowhere.
- A page or a target that keeps failing is logged once, not on every click.

## [3.19.2] — 2026-12-27
### Fixed
- **On a computer in India the panel keeps to UTC days**, as it does on the server. Between midnight and 05:30 IST its own date was a day
  ahead of New York's session, which was then taken for a finished one while it still traded. The hosted app was right already.
- Diagnostics says how long ago the last fetch and failure were on any computer. In India it read 330 minutes too many.

## [3.19.1] — 2026-12-27
### Fixed
- **Wide tables**: a text column that starts past the edge of the frame runs on one line. Wrapped, it made every row tall for words nobody
  could see yet.
- **A date or a figure is not split at the end of a line.** "to 29 / Dec" and "₹2.72 / L" were. Now the whole of it moves down.
- A list in the cards of the start screen breaks after its dot. A line could begin with one.
- System shows the state of its one data source at the full width of the page; it stopped 16px short.
- Hovers over a chart of points or bars name one mark at a time. The divergence chart's was headed by a bare "−0.445".
- Divergence types and the text of notes read as words, with Mūla in its own spelling. A search for "(" or "+" no longer fails.
- The upload box is as tall as its words, which had run out of it.

---

## [3.19.0] — 2026-12-27
### Changed
- **The page list, after Samhita's.** A page's row is as wide as the fields and buttons under it; it stood 8px in from both sides.
  The open page has a blue icon and a blue, heavier name on a soft ground, and no bar at its edge. "Engines" and "System" stand
  in line with "Instrument".
- At laptop height a row is 32px tall, not 28, and the menu is only 4px longer: the space between the rows went into them.
### Fixed
- On Paper the line under the page list can be seen. It was drawn in the dark theme's colour.

## [3.18.0] — 2026-12-27
### Fixed
- **A finger passing over a chart scrolls the page.** It zoomed the chart instead, and the page stood still. A tap shows the
  figures until the next touch. To move a chart by finger, press Zoom or Pan in its toolbar; press it again to scroll the page.
  A mouse works as before.
- **An iPhone or iPad no longer enlarges the page when a field is touched.** Safari does so for type under 16px, so under a
  finger every field is 16px. A computer keeps 14px.
- A chart's window, or Paper and Slate, tapped again stays chosen. None was marked.
- **The menu under a finger:** its close button works at the first tap, the button that opens it is a full finger wide and stands
  on a bar of its own, and on a small tablet held upright the menu closes once a page is chosen.
- On a tablet a message's title stands over its words, not beside them.

## [3.17.3] — 2026-12-27
### Fixed
- **Turning an iPad in Chrome.** The page could keep the width and height of the way it was held, with the rest of the
  screen blank, also when its tab was in the background at the turn. It now takes the window's own size in one step.
- An address ending in `?turncheck` shows a small box with the sizes the device reports, for checking this on a real one.

## [3.17.2] — 2026-12-27 — *The two lines, shorter*
### Changed
- The start page has its two lines back, in fewer words: Run Analysis or one of three targets, and the link
  to Universe, which is the only visible way to the board before a run.

---

## [3.17.1] — 2026-12-27 — *A quieter start page*
### Removed
- The start page's two lines under the opening statement: the prompt with its five target links, and the link
  to Universe. The rail starts a run, and Universe still opens at `/universe` without one.

---

## [3.17.0] — 2026-12-27 — *Two targets fewer*
### Removed
- **Jeera and Nifty 50 - PE, entirely**, and the Google Sheet reader that only they used (`data/sheets.py`).
  Every target and input now comes from yfinance. Reads already kept for the two stay in the private ledger,
  and are neither shown nor graded.

### Changed
- **Every valuation moves.** Both series were also inputs to the other targets. On the same prices, the cheap,
  fair or rich word differs on 25% of past sessions; of 24 Dec's Reads, Gold's goes from Cheap to Fair
  (-1.54 to +0.12). The board shows no change across this version (`VALUATION_SINCE`).
- `data/priors/call_record.json` and the README's table regenerated for 26 targets on the same prices. No side
  clears the bar, before or after, so no call is printed.

### Docs
- **The word is sensitive to the inputs, and the guide now says so.** Dropping any two ordinary predictors
  changes it about as often as dropping these two did. This was so before; it had not been measured.

---

## [3.16.0] — 2026-12-27 — *One home for the board*
### Changed
- **The Last Close stands on Universe only.** The start page has one link to it, and is the family's
  three segments again.
- **Universe opens without a run**, from that link or at `/universe`. Pressing Run Analysis there opens the
  target's Overview. When a target cannot be analysed, the board stays, under the reason.
- Universe stands second in the rail, under Overview.

### Fixed
- A link that asks for Slate opens in Slate on the start page and on Universe. It opened in Paper until
  something else redrew the page.

### Removed
- **The catalogue scan** ("On Today's Prices", `pipeline/scan.py`). It took minutes; a name on the board
  opens that target on today's prices. A target's own hit rate, gap half-life and reversion odds are on its
  own pages.

---

## [3.15.3] — 2026-12-27
### Fixed
- **Section titles are drawn at the weight they were made for.** They asked for 650, which was not loaded, and came out as 700.
- **₹, ▲ ▼, ≈, → and the name in Devanagari look the same on every device**, on the page and in tables. Neither face's usual files have them, so each device drew its own.
- The estimated κ is written κ. Its hat was a sign no font here has.
- **The family skill** checks both: every weight is loaded, and every sign has a face.

## [3.15.2] — 2026-12-27
### Fixed
- An error or a warning has no coloured edge, like the other messages. Four kinds had kept theirs.
- **Charts group figures as the page does.** A scale or a hover reads 1,30,000, not 130,000.
- A chosen item in a list shows its whole name where there is room, and a message stands level in its box.
- **The family skill** has what Samhita's pass taught.

## [3.15.1] — 2026-12-27 — *A second look*
### Changed
- Convergence reads its stances in words ("Extreme bullish", not EXTREME_BULLISH), and yes or no.
- Swayam's table of sessions is newest first, like every other.
- Precedent writes its dates as 24 Dec 2026, and a move that rounds to 0.0% is neither green nor red.
- **The family skill** has what this pass taught.

### Fixed
- **On a phone the rail closes when you press Run.** It stayed open over the page, so the result was hidden behind it.
- Back leaves a page in one press. Each choice kept in the address had added a step.
- On a phone, the returns in an analog card stand three to a row: "+10.8%" ran out of its cell.
- **A figure is never cut in two.** On a 1280px laptop a long rupee amount dropped its last digit to a second line, and on
  a phone its sign stood alone above it. The row now takes the size at which its longest figure fits.
- A line never starts with a dot, and a plus or minus stays with its rupees.
- Greek letters keep their case in headings: σ had become Σ, which means a sum.
- A table one or two rows longer than its panel is shown whole, and an empty cell reads "—".

---

## [3.15.0] — 2026-12-27 — *Clear Sight*
### Changed
- **Easier to read, in both appearances.** Text stands at 7:1 or more against what it sits on (it was 4.5:1).
  Nothing is set under 12px: labels are 12, figures and tables 14, explanations 16. Pages are a little longer
  for it.
- **Cards you can see the edge of.** They stand clearly off the page in Slate and in Paper.
- **Four colours that mean something:** green up, red down, amber caution, blue for the app itself. A
  direction is never colour alone: the figure carries its sign or arrow as well.
- **The header is in order at every width.** What it is, its value and its status stand in one band, the facts
  in a row of cells under it. On a wide desk all of it is one line. The parts used to drop wherever the room
  ran out.
- **A chart's head is in order too.** Its words stand at the left and its status in the right corner, and a
  line of phrases breaks at a dot.
- **One ring on a list you are using.** A small blue pill stood beside the chosen values: the focus ring of
  the hidden typing field.
- **The family skill** has these rules, and a check for each fault found by eye.

### Fixed
- On a phone, figures stand two to a row, the first across both when the number is odd.
- A table longer than its panel ends half-way down a row, so it is plain there is more.
- **The tape can be paused** with its own button. It stopped only under a mouse, so a tablet could never stop
  it.
- A long table no longer runs past its own frame.

---

## [3.14.1] — 2026-12-25 — *Where you left it*
### Changed
- **A refresh keeps the chart window**, as it already kept the appearance. It used to come back at the
  default.

---

## [3.14.0] — 2026-12-25 — *The December look*
### Changed
- **Turning an iPad leaves no blank.** A row of figures that did not fit left the page empty beside it. It now
  divides evenly and fills its row at any width: five as three and two, never one alone. After a turn the page
  also asks Safari to measure it again, for when Safari keeps the zoom of the way it was held.
- **Message boxes have no coloured bar**: a hairline, a faint tint and the title in its colour, in every kind
  of box.
- **Tables sort** by a press on a heading, on the unrounded figure; a second press turns the order round and a
  third gives the table's own back. The first column stays in view when a table scrolls sideways.
- **A refresh keeps the appearance.** It used to come back in Paper whatever had been chosen.
- **Download the record is** on the foot of the table it belongs to, not loose under it.

### Fixed
- A table's column headings have their full row (their top 8px were under the band above), and the chosen
  value in a select box stands in the middle (it was 4px high).
- The palest text, the status chips and the main button in Slate now reach the 4.5:1 that small text needs.
- A loss written with its currency sign, "-₹11,800", takes the proper minus in tables.

---

## [3.13.0] — 2026-12-25 — *Everything known, on arrival*

The app was used as a person uses it, measured, and changed
(`docs/EXPERIENCE_2026_12.md`: the vision, the before and after, what was left).
No engine's method changed. No side clears the bar, so no call is printed.

### Fixed
- **A target is valued only through its own last print** (`pipeline/prep.py`). A session
  its source had not posted was valued on the price before: fourteen kept crypto Reads
  (21 and 24 Dec 2026). They stay as issued, are marked, and are graded nowhere.
- **A feed that has stopped is refused** after ten sessions without a print. Jeera's
  stopped on 5 Aug 2026 and it was still read every night. The closing run says
  "not valued" and does not fail. The class record still grades its real history.
- **The closing run rebuilds a late target's close** from hourly bars even when the
  session as a whole is settled.
- A failed fetch left a blank page and a failed engine a raw trace; both now say what
  happened and offer a way on.
- The tape read 0.00% for every market on a holiday; it now compares each instrument's
  last two prints.
- At laptop height the appearance switch covered Refresh Data and Start Over. On a phone
  the rail stayed over the Read it had just run.

### Added
- **The Last Close** (`pipeline/desk.py`, `ui/desk.py`): every target's Read at the last
  close and what changed, on the landing page and Universe. A change is shown only
  between versions that value alike (`core.config.VALUATION_SINCE`). It stands above the
  family landing's three segments, a deliberate exception: only Tattva has a nightly
  record to show. Anyone who can open the app sees it.
- **Addresses** (`pipeline/address.py`): a page and target can be linked, reloaded and
  bookmarked, stocks included (`RELIANCE.NS`, `US:AAPL`); Back and Forward follow.
- **As Issued** on Overview: the target's own kept Reads, moved from System.

### Changed
- Picking a target opens it. Page addresses are short (`/mula`), so old ones no longer
  open. The duplicate Read tile on Overview is gone.

### Performance
- Sessions share finished runs (`pipeline/results.py`): a target already run on the same
  prints opens in 3.5 s instead of 29.
- A first Read takes about 20 s instead of 46 (`data/store.py` splits months as numbers;
  a cached pull is not compared with the archive twice; the analog picker is vectorised).
  Outputs are identical.

### Docs
- `docs/EXPERIENCE_2026_12.md`; `docs/GUIDE.md`. 26 new test cases (`tests/test_experience.py`).

---

## [3.12.0] — 2026-12-25 — *What the first audit passed*

A second full audit (`docs/SECOND_AUDIT_2026_12.md`). Two defects were in the
numbers themselves. **Past and current readings change**: the valuation word on 16%
of past sessions, and on 7 of the 28 Reads of 24 Dec. No side clears the bar before
or after, so no call is printed.

### Fixed
- **A look-ahead in Mūla's factor model** (`engines/mula/factors.py`). Instruments not
  yet admitted counted in the test that decides when the factor basis is rebuilt, so
  a series that began printing in 2021 changed valuations from 2017 on.
- **The glitch screen no longer deletes real prices** (`data/fetcher.py`). Eight prints
  of March 2020 were set aside as source errors; seven look real, one (India 8-13Y
  G-Sec) is probably an error that is now kept. A print is now kept when a fifth of
  the panel moved beyond five times its usual day (`GLITCH_MARKET_SHARE`).
- **Refresh clears the Universe scan**, which stayed on the page when only the newest
  prices had changed.
- **Overview**: the t shown is the one the gate reads and its bar is scaled to 2.6;
  "This Target" is the called side, as "Class Record" is; Swayam's breadth keeps the
  date it was read on.
- **The first closing Read stands in a merge too** (`data/store.py`).
- Wrong statements on the Mūla, Swayam, Convergence and Data pages.

### Changed
- `data/priors/call_record.json` regenerated through 24 Dec 2026. The study now
  writes the README's table as well, and a test holds the two equal.

### Docs
- `docs/SECOND_AUDIT_2026_12.md`; corrections to `docs/FULL_AUDIT_2026_12.md` and the
  GUIDE; README's stale record table and licence bar.

## [3.11.0] — 2026-12-25 — *The record, as it could have been traded*

A full audit of the system on the real archive (`docs/FULL_AUDIT_2026_12.md`).
The engines are causal on real data, with the full panel and the panel cut 20
sessions short agreeing exactly on five targets. The grader re-implemented
independently agrees to zero, and the nightly run does what it says. Three findings
were in the live record, which will in time decide whether a call is printed,
and each would have let it count calls more favourably than they could have been
traded. No call is printed today, and no live call has matured, so the fixes land
before the live record counts its first call.

### Fixed
- **The first closing Read of a session stands** (`pipeline/ledger.record_closing`).
  A later run (the 05:31 UTC backup, a manual run) replaced the night's Read when it
  came to a different one, from prints revised since. The 23 Dec Reads issued at
  02:50 UTC were replaced that way at 12:42 UTC. A later run now only fills targets
  and sessions no closing run has written.
- **A live call is never entered at a close before its Read** (`pipeline/livecheck.entry_position`).
  The live record entered every call one session after the Read whatever time the
  Read was issued; 110 of the first 224 closing Reads were issued after that close.
  A call is now entered at the first close, on the venue's own calendar, after both
  the lag and the Read's `issued_at`. Kept Reads are not edited.
- **The live confirmation asks for evidence in favour** (`livecheck.confirmation`,
  `core/trust.licence`). "Ten independent calls and not below the backtest's hit
  rate" confirmed almost anything: at that count a side right 20% of the time live,
  against a 55% backtest, is "in line". A side whose backtest clears is now licensed
  only with ten independent calls, a **live excess t ≥ 1.0** (`CONFIRM_T`), and a hit
  rate not below the backtest's. The live excess t is each call's move beyond holding
  its direction through the live window, in the backtest's units with the side's
  discount, so a trending window does not confirm a side. The hit-rate test stays as
  the watch that raises the notice.
- The pending-licence text showed the discounted count against a threshold on the
  undiscounted one. It now shows independent calls of the ten needed and live t of
  the 1.0 needed. The System page's live table gains a Live t column.
- Crypto's closing-Read note said "about 22.5 hours into the UTC day's bar" on every
  Read; it now says how far into the bar the Read was taken, or that the bar was complete.

### Security
- The closing workflow cached all of `~/.cache/tattva`, including the private data
  repository's local mirror and the fetch cache's panels, in this public repository's
  Actions cache, which a pull request's workflow can restore. It now caches
  Numba's kernels only. **Delete the old `tattva-cache-*` caches** under Actions → Caches.
- `TATTVA_STORE_TOKEN` is given to the closing step alone, not to the dependency
  install and the actions.

### Docs
- `docs/FULL_AUDIT_2026_12.md`: every finding with its measurement. That includes
  two recommendations not built: a second glitch test that catches a bad print the
  price moves across (USD/NOK 20 Mar 2020; 18 prints in the archive, about fifteen of
  them real glitches), and flagging futures roll sessions (Cotton −27% on 24 Jun
  2022) out of the grader's forward returns.

---

## [3.10.1] — 2026-12-25 — *The corner, lined up*
### Fixed
- **The read card's corner lines up at tablet width.** With the rail open on a tablet, the corner (the record
  chip, what to do, and why) wrapped under the signal to the left edge, right-aligned inside its own width:
  the chip sat centred over left-set prose. It now keeps to the right edge, as on a desktop. Desktop and phone
  are unchanged.
- **Aarambh joins the family.** The README's family table lists twelve applications, Aarambh among them: fair
  value for the NIFTY 50 PE, how unusual the gap is, and what that has been worth.

---

## [3.10.0] — 2026-12-24 — *A gate that holds*
### Changed
- **The licence bar is family-wise: t ≥ 2.6, was 2.0** (`core/trust.py`). Ten class sides are tested at once
  and only a positive excess licenses; at 2 some side cleared on noise about one regeneration in five, at 2.6
  about one in twenty.
- **The gate reads the smaller of two t's.** The record now states, per side, the pooled `t` (one claim per
  horizon per target, halved for a class's targets moving together) and `t_dates`, which measures that
  dependence (each date's claims averaged into one, non-overlapping dates), with the `discount` the data
  implies. Measured on the shipped call it is 2.0–2.5 on most sides but 3.3 on the Indian short side; for a
  rule that claims the same way across a class (a trend rule) it is about 4 on the Indian indices and
  crypto, so the halving would have overstated t by about 1.4×. A record without `t_dates` clears nothing.
- **A backtest proposes; the live record confirms.** A side that clears prints BUY or SELL only once the
  closing run's own Reads of it have ten independent calls and are not below the backtest
  (`pipeline/livecheck.confirmation`, counting calls matured ten days before the Read, so replay agrees).
  Until then the Read says "LIVE PENDING" and what it waits on. The live-vs-backtest check also uses a
  side's measured dependence where it is larger than the declared one.
- **The call record regenerated** on the kept panel through 2026-12-23 with the new fields. No side is near
  the bar: the gate's t runs from −1.09 (crypto short) to +0.47 (US short). Nothing a user sees changes today.
### Added
- **The purpose audit** (`docs/PURPOSE_AUDIT_2026_12.md`), the second pre-registration (two trend rules,
  `studies/trend_study.py`, both failed development: t −1.77 and −0.89) and the scripts behind the audit's
  dependence and risk-sizing measurements (`studies/audit_2026_12/`).

---

## [3.9.3] — 2026-12-24 — *A history that stays small*
### Added
- **A guard on every write to the data repository** (`data/store.py`). Each write of a month file adds the
  whole file to `tattva-data`'s git history; months are small (~25 KB), so the risk is a bug that rewrites
  many of them again and again, as cost Sanket about 4 GB a year before v12.1.1. A write that would drop or
  alter a stored version or a kept Read is refused, and one process rewrites at most 8 MB of existing month
  files a UTC day (one restatement of the whole panel fits; creating a month is not counted). A refusal shows
  as the archive's error on the System page, and the closing run then keeps no Read.
- **The closing run reports its growth.** It ends with what it wrote (files, KB, how much rewrote kept
  months) and the repository's size, as a GitHub warning annotation past 2 MB in a night or 500 MB in all.
  Today: 16 MB in all, a normal night three files and ~70 KB.
### Fixed
- **The closing run saves the panel once while it waits.** Each 15-minute poll used to save the settled
  prints, so a futures bar the source was still forming was kept as up to ten revisions (Crude Oil's 22 Dec
  2026 close, 23 Dec 02:43–05:00 UTC), about a dozen commits a waiting night of prices that were never a
  close. The polls now keep nothing; the record is saved once, just before the Reads, and replay is unchanged.
  On the real store, a run made to wait two polls wrote three files.

---

## [3.9.2] — 2026-12-24 — *A bar named by default*
### Fixed
- **The shared default hover names a bar lying down.** A horizontal bar with no hover of its own was given the
  shared default, which formats the y value: on a bar lying down that is its name, so the hover printed "—"
  where the holding belonged (Samhita's Risk & Return Contribution read "— · −0.10%", fixed there in its own
  chart). The default now reads the figure from x and names the bar, "GOLDIETF: −0.28", so a chart added later
  without a hover cannot fall into it. Upright bars and hand-written hovers are unchanged.

---

## [3.9.1] — 2026-12-24 — *A bar hovers as itself*
### Fixed
- **A bar lying down hovers as itself.** A chart of horizontal bars took the shared x hover, which is headed
  by the x value: on a bar lying down that is its own length, so a hover read "7.237" over "Agriculture:
  7.2%". Such a chart now hovers one bar, named. A series named beside its hover reads "Read: −20", as every
  other line does, not Plotly's "Read : −20". Both rules sit in the shared chart helpers. Tattva's drivers and
  its Consensus line are two of them.

---

## [3.9.0] — 2026-12-23 — *Held to its record*
### Added
- **The live record against the backtest** (`pipeline/livecheck.py`). The closing run's Reads are graded the
  way the call record graded its backtest (CHEAP a long call, RICH a short one, the move over the record's
  horizon entered a session after the Read, one independent call per horizon per target, divided by the
  breadth discount), and each class and side is judged against the record's hit rate: below at two standard
  errors, once it has ten independent calls. Graded this way, every target's Mūla calls since 2016 came back
  within about a point of the record on all ten sides, each in line. Shown on the System page ("Live Calls
  Against The Backtest"), printed in the closing run's log, and named in the notice rail of every target of a
  class whose side falls below. It changes no setting and no engine reads it: the kept Reads still replay
  exactly. Today every side has too few matured calls (five sessions kept, none past its horizon).
---

## [3.8.5] — 2026-12-23 — *Hovers in the family's hand*
### Fixed
- **A chart's hover reads as the family writes.** A date in a hover read as Plotly writes it, "Aug 11, 2026";
  it now reads "11 Aug 2026", "Mar 2026" for a monthly series, with the time for an intraday one, on every
  chart whose axis does not name its own format. A value that rounds to zero no longer carries a sign: "−0.00"
  and "+0.0%" read "0.00" and "0.0%", as in the family's tables. A value in the default hover keeps its
  thousands separator, "13,294.10" as on its axis, not "13294.10". The rules sit in the shared chart helpers,
  so every chart passes through them; they come from Vaaydo 7.5.1's Health chart.

---

## [3.8.4] — 2026-12-23 — *Within its own session*
### Fixed
- **A closing Read is always issued inside the session it reads.** A Read is replayed as of
  `closed_through(issued_at)`, and the run's three-hour wait could carry its issue time past 22:30 UTC, when the
  closed session moves on: a run by hand at 20:03 UTC would have kept Reads of 22 Dec that replay as of 23 Dec
  and fail the check every night. The wait now ends 15 minutes before the closed session would move on
  (`pipeline.closing.wait_budget`), and a run whose issue time is past it anyway keeps no Read.

## [3.8.3] — 2026-12-23 — *The close it never posted*
### Fixed
- **A session the source never posts is still read.** Tuesday 22 Dec had no closing Read: Yahoo never posted
  that day's daily bar for most ETFs and the non-US indices (SPY's daily series went from 21 Dec to 23 Dec, more
  than a day after the close), so both runs waited their three hours on 51 and 70 of 210 inputs and kept nothing.
  The source's hourly series held the whole session. When the wait is spent, each missing close is now rebuilt
  from the hourly bars (`data/hourly.py`): the last hourly close of the session the venue's calendar gives, only
  if the bars reach the session's end. Measured against the source's daily closes over a month, every input
  (3,068 sessions): median 0.02%, 99th percentile 0.39%, at most 1.2% (an NSE index; NSE's close is a 30-minute
  average); crypto a median 0.03%. Currencies, futures (a settlement, up to 12% from the last trade), Treasury
  yields and the volatility indices (VIX 10% once) are never rebuilt; Korea's hourly bars stop short of the
  close, so the end check leaves KOSPI and KOSDAQ out. Run for 22 Dec against the live source: 135 closes
  rebuilt, 205 of 210 open inputs printed, 28 Reads, the replay identical.
### Added
- **A store kind for rebuilt closes (`hourly`).** Kept apart from the source's prints and used only where the
  panel has none (`data.fetcher.with_fills`): in the closing record, its replay and the app alike, so a daily
  bar posted later wins. The Read's `note` says how many inputs were rebuilt, and the notice rail names the
  sessions ("Closes rebuilt from hourly bars").
### Changed
- **The backup run does not wait again** for bars an earlier run already rebuilt: the session is measured with
  the stored rebuilt closes.

## [3.8.2] — 2026-12-22 — *The session it says*
### Fixed
- **The closing Reads are of the session that just closed.** The runs of 18 and 19 Dec dated every Read one
  session early (16 Dec, then 17 Dec). GitHub started them one to five hours late, into the hours when Yahoo has
  taken a finished session's ETF, crypto and non-US index bars away and not yet posted the final ones: the run
  of 19 Dec saw 53 of 210 inputs printed on 18 Dec, and Mūla withheld it as an incomplete fetch. Probed through
  the night of 21 Dec: 196 of 201 inputs carried the bar mid-session, 185 at 21:45 UTC, 178 at 23:45, 51 at
  01:45, 188 by 04:15. The run now measures the closed session as Mūla's gate does (printed among the
  instruments whose venue was open; a market holiday counts as settled) and, while it falls short, pulls again
  every 15 minutes for up to three hours. Over every session since 2018 the check would have waited on none;
  on the stored record of 19 Dec it finds 53 of 210 and waits.
- **No stale Read is re-issued.** If the final bars never come, the run keeps the prints and no Read, instead
  of re-issuing the session before over the one already kept.
### Changed
- **A backup closing run** at 05:31 UTC (11:01 IST), Tuesday to Saturday, for a night GitHub skipped or the
  source never settled; after a good night it writes nothing new. The job's time limit is four hours, for the
  wait.

## [3.8.1] — 2026-12-17 — *One scale, no bad prints*
### Fixed
- **A series the source rescales is read again whole.** Each run pulls only the last 120 days live; when the
  source restates a series' whole history (an ETF's split, a unit change), that stretch arrived on the new scale
  and the stored history stayed on the old one, a false jump in every output reading the series. When the
  oldest prints of the overlap all differ from the stored ones by one common factor, the whole window is read
  once more, and a notice names the series and the factor. If that pull fails, the series is carried from the
  archive on its old scale. On the live archive with UUP's stored history put on twice the scale, the factor
  (0.5) was found and the largest daily move afterwards was 6.2%, against a false 69% without it; on the
  archive as it is, nothing was found and the short pull stood.
### Added
- **Source errors are set aside.** A print that moves more than ten times the series' usual daily move (and at
  least 1% for a price), is undone to within a tenth the next session, and does so with fewer than four other
  series, is treated as no print, the previous one carried (`data.fetcher.screen_glitches`). Measured over the
  archive since 2015: 92 prints, about seven a year, nearly all thin currency pairs (USD/VND 48, USD/BDT 11,
  USD/TWD 11; USD/ZAR at -18% on 15 Nov 2024). Market-wide lurches (March 2020, crude below zero) are kept. The
  store keeps the source's value and the screen runs on every panel built from it, so a replay sees the same
  panel; the closing run and its replay still came back identical. Effect on today's Reads: Gold's oscillator
  -1.77 to -1.65, Nifty 50's 1.05 to 0.97, no signal changed. The newest print cannot be confirmed: a move of
  twice the threshold there is used, and named in a notice.

---

## [3.8.0] — 2026-12-17 — *Every version kept*
### Changed
- **The store keeps every version of every print.** A value the source revises is added beside the earlier one,
  each stamped with when it was first seen, instead of one value per cell. The newest value is what every run
  uses, at any age: the five-session window of 3.7.8 and the rule that a stored print is never replaced are
  gone, and so is the trade between current data and stable history. The values seen by any past moment are read
  back exactly (`store.archived(kind, asof=...)`). A month written before 3.8.0 holds one value per cell, read as
  known from the start, and gains stamps as it is next saved. Revisions add a row each (45 on a day like
  16 Dec 2026, against about 2,100 prints a month).
- **The closing run reads only what it keeps.** It stores the panel's prints through the closed session and
  each target's own bars (new: `archive/ohlcv/YYYY-MM.parquet`, versioned the same way, about 0.9 MB from 2015),
  then computes every Read from the store's view at that moment (`record_panel`), never from the live frames.
- **"The source revised stored prints"** now counts only revisions more than five sessions after the close, and
  says the newest values are used and the earlier ones kept.
### Added
- **Replay.** `python -m pipeline.replay TARGET DATE` rebuilds a kept closing Read from the values seen by its
  `issued_at`. Each night the closing run replays one Read kept by an earlier run of the same version, a
  different target each night, and fails the workflow (exit status 3; the Reads are still kept) if it does not
  come back identical. Measured before building it: the engines return identical Reads from identical inputs,
  across processes and hash seeds. On the live archive, five closing Reads replayed identically in a fresh
  process, and again after Gold, Copper and Silver were revised by 1% on the Reads' session.
- **Grading on final values.** `ledger.graded` measures each kept Read against the source's final prints: the
  final print of its session, the move over its horizon in the target's own sessions, and whether a bullish or
  bearish Read pointed the right way. The System page's ledger adds Final, After % and Right, and Since % now
  runs from the final print (the 15 Dec Gold Read saw 3717.9; the session's final print is 3738.1).

---

## [3.7.8] — 2026-12-17 — *Prints still settling*
### Fixed
- **The newest sessions follow the source until they settle.** A print was kept the moment its session counted
  as settled, and never replaced. Yahoo rewrites a futures session's bar for a day or more after the close, so
  the archive froze first drafts: Gold's 16 Dec print was kept at 3700.3 and later read 3638.8, Silver's at
  42.96 and later 41.38, and 45 prints of 15 and 16 Dec stood against the source under "The source revised
  stored prints". The newest five settled sessions, and the open one, now follow the live pull in the panel and
  in the archive (a session the pull has no print for keeps the stored one); a print is fixed once it is older,
  and only a revision after that is counted in the notice. A save that meets another server's upload keeps
  the same rule. On the live archive, the next pull replaces exactly those 45 prints, and the notice reads none.

---

## [3.7.7] — 2026-12-16 — *Whole words on a button*
### Fixed
- **A button keeps its words whole.** A button's label broke anywhere once its column was narrower than one of
  its words, so a squeezed row could read "REFRES / H", "POSITI / ONS" or "BANKNI / FTY". A label now breaks only between
  words; a column holding a button may still shrink, but never below that button's longest word, and when a
  word cannot fit, the row wraps instead of squeezing it. The rule sits in the family's shared block, measured
  under every app's theme at 320, 390, 834 and 1024px in Paper and Slate.

---

## [3.7.6] — 2026-12-16 — *Checkbox on the line*
### Fixed
- **A checkbox's box sits level with its option.** Streamlit sets the box 4px under the top of its label,
  which centres a 16px box on a 24px line; the family's options are 12px type on an 18px line, so the box hung
  3.5px below its text and below the option's (?) mark. It now sits on the centre of the option's first line,
  1px down, worked out from the option's type size, with the option's line height set to match; a toggle's
  track moves the same way, and an option that wraps keeps its box on the first line.

---

## [3.7.5] — 2026-12-16 — *Only closed sessions*
### Fixed
- **A closing run started by hand keeps closing Reads.** The run read the panel's newest session, which at
  04:01 IST is the day just closed. Started by hand at 09:45 IST, the newest session was the new day: Asia
  trading, and US futures, open since their evening restart, carrying the previous settle. All 28 Reads were
  dated that open day and kept as closing Reads. The run now leaves out every session after the newest UTC day
  at least 22.5 hours old (the panel, its print mask and each target's own bars alike), so a run at any hour
  keeps the last session every market has closed. The same rule covers US summer time, when futures reopen at
  22:00 UTC, before the scheduled 22:31.

---

## [3.7.4] — 2026-12-15 — *Legends under the chart*
### Fixed
- **Legends stay under the chart on a phone.** A legend was placed a fixed distance under the axis, in a 58px
  strip that holds one row. When it wrapped to two or three rows (a phone, and above all a phone turned to
  landscape) Plotly pulled it back inside the figure, over the lowest pane and its dates, and after a turn it
  kept the room it had made at the old width. It now stands on the figure's bottom edge, and Plotly keeps room
  for every row it is drawn with, at every width and after every turn: one row sits where it did, just under
  the dates; more rows take their height from the plot.
- **No room kept for an x title that is not there.** Every chart without an x title was given an empty one,
  and Plotly keeps about 40px under the axis for any title but its own default, an empty one too. That room is
  gone: a chart ends under its dates as its margin says, and a legend sits just under them.

---

## [3.7.3] — 2026-12-15 — *Periods in month names*
### Fixed
- **The IC bars name their periods in months.** Each engine's IC-by-period chart labelled a bar
  "2016-01 → 2017-10", the one place left that wrote a month as the store keeps it. A bar now reads
  "Jan 2016 → Oct 2017", and a period inside one year reads "Jan–Dec 2021", in the axis and the hover alike.

---

## [3.7.2] — 2026-12-15 — *The archive in the family's words*
### Fixed
- **The archive's notices write a day as every other notice does.** "Live pull failed — serving the archive"
  said "through 2026-12-12" and "Predictors carried from the archive" listed "(last print 2026-12-11)", as
  did the rate-limit notice's "(as of …)", while the rest of the app writes "12 Dec 2026". The stored ISO date
  is now written as a day.
- **Counts agree with their nouns.** The rate-limit, carried and revised-print notices wrote "predictor(s)
  were" and "print(s)"; they now read "1 predictor was … Its history … returns it" or "3 predictors were …
  Their history … returns them", and "1 settled print now reads" or "4 settled prints now read". Counts take
  the thousands separator, and the revised-print list says "+N more" past five, as the other two do.
- **The System page's kept-data note names months as the page does.** It said "the panel, 2025-11 to
  2026-12" (and "2026-12 to 2026-12" for a single month); it now says "Nov 2025 to Dec 2026", or "Dec 2026"
  alone.
- **The ledger table tints its signed columns.** "The Read, As It Was Shown" printed Oscillator and Since %
  in the plain ink; they now take emerald and rose by sign, as the Data page's Gap % and Oscillator σ do.

---

## [3.7.1] — 2026-12-15 — *The closing run kept running*
### Added
- **The workflow keeps itself scheduled.** GitHub disables a public repository's scheduled workflows after 60
  days without repository activity, and the closing run's commits land in `tattva-data`, not in Tattva. Each
  run now ends, pass or fail, by re-enabling its own workflow through the API (the job's own token,
  `actions: write`), so it stays scheduled without a commit to this repository.
- **The app says when the closing run has stopped.** A disabled workflow cannot re-enable itself, and a
  token expires (fine-grained tokens last up to a year, or as chosen) or loses access. So the app reads the
  ledger: when the newest closing Read is three business days old, every page's notice rail says the
  closing run has stopped, from which session, and what to check. One missed night (a late GitHub start, a
  holiday) is not reported, and nothing is said before the first closing Read exists. The System page gives
  the newest closing Read's session either way.

---

## [3.7.0] — 2026-12-15 — *The closing run*
### Added
- **Every catalogue target's Read, kept once a session after the close** (`pipeline/closing.py`,
  `.github/workflows/closing.yml`). In its first hour the ledger held 5 of the 28 targets, at the moments they
  happened to be opened, one of them (Dollar Index, 19:05 IST) taken mid-session: rows chosen by attention and
  timed by chance cannot be graded. A scheduled job now runs at 04:01 IST (22:31 UTC), Monday to Friday,
  after the US futures settle and before Asia opens. It builds the panel, runs each target through the same
  engines and the same verdict as the Overview, keeps the 28 Reads in one commit and saves the panel's settled
  sessions. It needs one repository secret, `TATTVA_STORE_TOKEN` (the app's token). Run by hand from the
  Actions tab at any time; a re-run of the same night writes nothing.
- **A Read says who wrote it** (`issued_by`: `close` or `app`). The closing Read is the session's record: it
  replaces the app's Read of that session, and no later app Read replaces it. A session the closing run has
  not reached keeps the last Read the app showed. Rows written by 3.6.0 count as the app's. Crypto never
  closes; its closing Read is taken about 22.5 hours into the UTC day's bar and its `note` says so.
- **The System page** marks each kept Read as the closing run's or the app's, and counts the closing ones.
### Changed
- **The Read is assembled in one place** (`pipeline/verdict.py`): the app's verdict and the closing run's are
  the same function on the same run products, so the Read kept at night is the Read the Overview would have
  shown for that panel. `app.py` keeps its old names (`_swayam_asof`, `_mula_asof`) as aliases.

---

## [3.6.0] — 2026-12-15 — *The data kept across restarts*
### Added
- **The panel can live in a private repository** (`data/store.py`), as Vyāpti keeps NSE's archive. Streamlit
  Community Cloud starts every redeploy and every wake on a fresh disk, where the rate-limit backfill had no
  snapshot to refill from: an instrument the batch missed fell out of the cross-section and every published
  fair value moved with it (one lost, a median 0.31% and up to 8%; three, up to 24%). With `[storage]
  github_repo` and `github_token` in the app's secrets (or `TATTVA_STORE_REPO` / `TATTVA_STORE_TOKEN`), the
  panel's settled prints are kept month by month (`archive/panel/YYYY-MM.parquet`, about 25 KB each, 4 MB
  from 2015), restored on a fresh server in about ten seconds, and the live pull starts 120 days before the
  archive's last session.
- **A ledger of the Read** (`pipeline/ledger.py`, `archive/reads/`). The record "as issued" is rebuilt by
  today's code each run, so after an engine change it is what the new code would have said. The ledger keeps
  what the Overview actually showed: one row per session and catalogue target (state, oscillator, signal,
  licence, Swayam's breadth, the precedent base rate, price, version, panel fingerprint), the last Read shown
  while that session was the newest, from a live or cached pull only, never rebuilt. The System page lists
  this target's kept Reads beside where the data is kept and when it was last saved.
- **Notices for what the archive did**: an instrument the pull missed is carried from the archive (its own
  stored prints, at most ten trading days stale) and named, as the same series rather than a rebuilt one; a
  settled print the source now reads differently is counted and the stored value kept; a failed live pull
  serves the archive and says the newest session is missing.
### Changed
- **A stored print is never replaced.** Saves upload only the months whose merge with the stored month
  differs; each names the sha it last saw, and a refused upload is merged and retried, so two servers saving
  the same month both keep their work. An unreachable repository leaves the run on the live build and saves
  nothing blind; a failed Read is retried at most every five minutes.
- **Checked on today's data**: the merged panel equals the live build on every settled session, with the same
  columns, order and panel fingerprint (`fc42eb64299b`), whether the archive is a week old, lacks a column
  (the whole window is then pulled once), or the pull misses one. The difference is four print-mask cells
  from India's weekend Diwali sessions (27 Oct 2019, 14 Nov 2020), whose value the archive keeps as
  Monday's print. Measured on the same machine: 0 of 626,115 settled cells changed at the source between
  8 and 15 Dec; only the newest, still-trading session moved.
- Without the settings nothing is kept and every fetch is the live build, unchanged.

---

## [3.5.3] — 2026-12-15 — *One input set*
### Fixed
- **One input set across the family.** Each app styled only the inputs it used, and any other input fell to
  Streamlit's static dark base: a near-black slab on Paper (a date picker in four apps, a multi-select in
  eight, a number's − and + in eight, a notes box in nine). The inputs an app did style disagreed between
  apps: white or grey fills (Vyāpti's As of was grey under a white Judge against), 34 to 40px tall, values at
  11, 12 or 16px. The shared block now carries one set for every app, used yet or not. A field is one bordered
  box, white on Paper and the recessed well on Slate, 40px tall, its value in the data face at 11px, the
  accent on focus; a number's − and + sit inside its box; a multi-select's values are quiet chips; the
  calendar is painted from tokens; a checkbox or toggle names its option in the reading face, with no square
  behind its (?). The set sits in a cascade layer, so no app's own field rule repaints a field, and Paper's
  white is a new `--well` token in LIGHT_TOKENS. In Tattva the dropdowns and text boxes look as they did.

---

## [3.5.2] — 2026-12-15 — *The help mark at the label's scale*
### Fixed
- **The help mark at the label's scale.** Streamlit draws the (?) that a `help=` puts beside a control's label
  at 16px: a 13px ring beside the family's 9-10px uppercase labels, more than twice their capitals and the
  largest thing in a rail of quiet labels (Vyāpti's Judge against and As of showed it). It is drawn at 12px,
  the size of the family's own (?) on a metric card, centred on the label's line.

---

## [3.5.1] — 2026-12-14 — *Alerts in the family's type and colours*
### Fixed
- **An alert reads in the family's type.** Streamlit's alerts (an error, a warning, a note, a success) were
  given the family's type on their box, sans at the small size, but the message inside is Streamlit markdown,
  and its wrapper sets Streamlit's own 16px Source Sans between the box and the text, so every message read in
  Streamlit's type, off the scale. The message now takes the box's type.
- **An alert shows its kind.** The rules that colour an alert by kind keyed on a `kind` attribute Streamlit
  does not set (it marks the kind on an inner element), so none of them matched: every alert wore the same
  neutral edge and fill, and an error read like a success. They key on the inner mark now: an error takes the
  short colour, a warning the caution colour, a note the system colour, a success the long colour.

---

## [3.5.0] — 2026-12-08 — *Precedent, read against drift*
The analog matcher was walked forward on all 28 catalogue targets at every horizon
(`docs/ENGINE_AUDIT_2026_12.md`, Precedent). The share of analogs that rose is uncalibrated —
said 25% → 58% rose, said 88% → 54% rose — and the matcher calls direction less often than
assuming the target's own drift (10 sessions: 52.4% vs 54.5%; 0 of 28 targets beat it). The
best calibrated estimate of what follows is that drift, so every precedent number is now read
against it.
### Added
- **The drift beside every base rate.** `analytics.analogs.pool_drift` — the share of every
  settled window in the same pool that rose, and its median — is carried by
  `summarize_forward` (`base_positive_pct`, `base_median`, `excess_positive`,
  `excess_median`), the pipeline's precedent summary and the walk-forward
  (`DriftPct`, `DriftMedian`).
- **Calibration on the target.** The skill read reports, on windows where the analogs sat
  10+ points above or below drift, what they said and what share rose.
- `tests/test_precedent.py`.
### Changed
- **Skill is graded against drift, with its noise.** `analog_skill_by_horizon` compares the
  analogs' majority call to the drift rule's call, paired window by window, and reports
  `edge`, `edge_se`, `edge_t` (`base` is now drift's hit rate; the hindsight majority moves
  to `majority`). Windows where price did not move are not scored.
- **The Read uses precedent only when it beats drift by two standard errors**, and then reads
  agreement as the share that rose minus drift. Otherwise the row says what the analogs said,
  what drift says, and the matcher's record against it.
- **Precedent page:** base-rate cards print drift; the skill chart is the edge against drift
  with ±2 SE, coloured only when measured; the "strongest horizon" headline (the best of six
  noisy numbers) is replaced by a count of horizons that beat or lose to drift and the
  target's own calibration; valuation chips on analog cards are uncoloured.
### Docs
- Audit section P1–P8, including why market stress — the one positive median IC in the
  second pass — is not adopted: it is one series counted 28 times, and date-clustered it is
  within noise and gone in the later half.

## [3.4.0] — 2026-12-08 — *One flow, one standard of evidence*
A second pass over the whole information flow — Mūla, Swayam, convergence, the grades, the
Read and every page — on all 28 catalogue targets (`docs/ENGINE_AUDIT_2026_12.md`, second
pass). No displayed reading carries 10-session direction; the system now says so in every
place it used to imply otherwise, and holds every claim to the same two-standard-error bar.
### Fixed
- **The Read's rows are toned by whether a reading changes the outcome.** Reversion,
  cross-section and Swayam rows took their colour from their own bucket's t, which restates
  the target's overall call record (Bitcoin's "blocks agree" read as hurting at t −2.86 when
  claims with and against agreement differed by t −0.16). Tone now comes from `t_diff`.
- **Agreement counts only sessions Swayam observed.** A carried-forward row is not a second
  opinion.
### Changed
- **A licence needs two standard errors, not one** (`core.trust.LICENCE_T` 1.0 → 2.0). Ten
  sides are tested at once; at one SE some side clears the bar by chance ≈ 82% of the time.
- **Edges are graded against their own noise.** `edge_tier(ic, se)` reads MEASURED EDGE /
  MEASURED NEGATIVE beyond ±2 SE and WITHIN NOISE otherwise, on every page; colour only when
  measured.
- **Overview: "Engine Agreement" → "Price's Share of Closing".** Agreement (66%) is matched by a
  5-session-return stand-in (65%); how much of past gaps' closing price did is the measured
  fact between "cheap" and "will rise".
- **Convergence page** shows agreement beside the stand-in (`proxy_agree` in the convergence
  frame), with every KPI uncoloured and the page's measured worth stated.
- **Mūla page Model Quality** measures instead of testing what holds by construction:
  "R² vs Trailing Mean" (0.64–0.93 everywhere) and "Gap Stationarity" (ADF p ≈ 0 everywhere)
  are replaced by the gap's half-life with its typical run, and "Price's Share of Closing"
  joins the error-correction section.
- **System page** replaces the ADF / KPSS "is the gap valid?" section with "How the Gap Has
  Closed" (narrowed %, gap closed %, price share, by side).
- **Uncoloured where nothing is measured:** window-agreement verdicts, κ̂ and valuation-led
  weight, Universe cheap/rich counts, Precedent median returns, positive-period counts.
### Removed
- **The divergence "risk" line in the Read.** Divergence events touched 70% of claims, and
  claims after one did no worse (−15 ± 16 vs −57 ± 29 bps). Events remain on the Convergence
  page as description.
### Docs
- Audit second pass: what every displayed reading is worth (IC and what it restates), C1–C9.
  System and Convergence page docstrings no longer name sections that are gone.

## [3.3.0] — 2026-12-08 — *The engines, walked on real data*
Both engines were run on all 28 catalogue targets and audited session by session
(`docs/ENGINE_AUDIT_2026_12.md`). Neither carries short-horizon information: Mūla's gap has
no rank IC at 5–63 sessions, and its long-horizon content is long-term price reversal, not
valuation; Swayam's breadth is an inverted five-session return. What the audit found broken
is fixed below; what it found true is now said.
### Fixed
- **Rising assets no longer read rich by construction.** The valuation regression had no
  drift term, so fair value lagged a steady outperformance by drift ÷ its catch-up rate: the
  mean oscillator matched that ratio across targets (slope 0.98, r 0.84) and 27 of 28 targets
  leaned rich. A deterministic trend now enters the cointegrating regression, both views and
  every leave-one-block-out refit (`VALUATION_TREND`; its coefficient is published as `trend`,
  apart from the coefficient tables). Mean FVO 0.23 → 0.00; rich/cheap sessions 40%/25% →
  32%/32%; band coverage unchanged at 95%; information at 10 and 63 sessions unchanged.
- **Indian indices were valued partly against themselves.** The Nifty 50 P/E series — the
  index's own price over slowly moving earnings — sat in every Indian index's valuation panel
  and was its closest predictor (daily r 0.87 with the Nifty 50). It is now excluded, as the
  sibling indices already were, from Mūla's panel and from Swayam's macro drivers.
- **Every Swayam view can vote.** A single-mechanism view squashed one bounded part and could
  never reach the ±5 line (L8·MOM and L52·FLOW voted on 0.0% / 0.1% of sessions on all 26
  targets). It is now put on the full view's scale by the causal ratio of their standard
  deviations; every view votes on 22–37% of sessions.
### Changed
- **The oscillator's scale is described as what it is.** FVO is the gap in units of its
  one-session predictive spread (GapScale), not "of its own typical size": the persistent gap
  spreads wider (FVO SD 1.0–1.4). "Within ±0.5" is no longer called normal noise; it is about
  a third of sessions.
- **Swayam's breadth discloses what it is made of.** The Net Breadth subtext gives its
  correlation with the target's last five sessions (about −0.7 everywhere); the breadth KPIs
  are no longer coloured as buy or sell.
- **The pooled call record is rebuilt on the 3.3.0 engine** (`data/priors/call_record.json`).
  No class side is licensed, as before.
### Docs
- `docs/ENGINE_AUDIT_2026_12.md`: every finding, its measurement, and what was done about it.

---

## [3.2.0] — 2026-12-08 — *The Read says what followed it*
A day-by-day audit of the Overview Read across all 28 targets (71,825 sessions) found the same-day logic
sound but the presentation claiming more than the record supports: the state words did not predict in the
contrarian direction on any target at t ≥ 2, gaps closed mostly by fair value moving rather than price, the
Swayam row was inverted (claims it "confirmed" did worse than claims it "contradicted"), and the expected
move had no rank skill (IC −0.001, sign right 49%). Every reading is now shown with its own measured record.
### Changed
- **The Read is a valuation read, graded over the horizon.** Under the headline it now says what followed the
  same reading on this target: price's move against its usual h-session move after past cheap (or rich)
  sessions, with its standard error, and how those gaps closed — how often they narrowed and how much of the
  narrowing price did versus fair value (`convergence.intelligence.read_record`, `gap_closure`).
- **A reading is coloured only by its measured record.** Reversion, cross-section and Swayam rows are split
  by their reading on each past claim day (`conditional_record`); a row shows green or red only when claims
  made with the current reading differ from holding by ≥ 2 standard errors (`EVIDENCE_T`), and the measured
  split is printed in the row. Labels describe the reading ("Swayam aligned", "blocks agree",
  "P(reverts) 85%"), not a verdict on it. The size of the gap is shown as information, not as support.
- **How long the word has held, and how this target usually reads.** The Read gives the current run of the
  state word against its typical spell (median two sessions), and the share of history read cheap and rich,
  naming a lean where one exists (most indices and FX lean rich). The Overview Valuation KPI shows the day count.
- **Swayam is read on the valuation's session**, not on its own last row: when Mūla withholds the newest
  session, the verdict and the Net Breadth KPI no longer set a different day's breadth beside it.
- **No directional colour without a record.** Overview's Valuation and Swayam Net Breadth KPIs, and the Mūla
  page's Valuation KPI, are neutral; the Data record no longer sign-colours the ECM drift.
- **The expected move is the ECM drift, a model output.** It is removed from the Read; on the Mūla page it is
  relabelled, uncoloured, and shown with its own walk-forward IC. "Price Reverts" is
  "P(Price-Side Reversion)", with the measured share of past closing that price did.
### Added
- **The run says whether the print record was the vendor's or inferred** (`report["print_mask"]`), with a
  notice and a Read caveat when inferred: without the vendor mask the engine infers which quotes were fresh
  prints, and the valuation can differ.
- The grading console prints each reading's split and the gap-closure split.
### Known
- Prep admits a predictor by its full-history print count, and the panel's columns enter the factor model, so
  a valuation rebuilt from a short early-history cut can differ from the full run's row for that date (0.3% of
  Nifty and 8.3% of Bitcoin rows at a 2021 cut). Cuts from 2023 on reproduce the issued read to 1e-12.

---

## [3.1.26] — 2026-12-08 — *Zero reads as zero*
### Fixed
- **A figure that rounds to zero reads as zero.** A table coloured a signed cell by its unrounded value:
  +0.004 printed as 0.00 took the gain colour, and a column of zeros could read as a split between gains and
  losses (Pragyam's Style Attribution showed one). A cell that shows zero now takes no colour and no sign
  ("−0.00" is "0.00", "+0.0%" is "0.0%"), in the shared table and in every column it sign-colours.

---

## [3.1.25] — 2026-12-04 — *Every number signed with a minus*
### Fixed
- **Every signed number carries the typographic minus** (−0.97, not -0.97), as the family writes them. It
  is applied where numbers reach the screen rather than at each f-string that makes one: Streamlit's
  markdown (`ui.theme.typographic_minus`, installed once; HTML-aware: only text and title tooltips change,
  never a style or script, never a hyphen after a digit or letter, so dates and tickers keep theirs),
  the shared table's cell formatter, and the chart panel (hover values, bar and heatmap text, legend names,
  annotations; a hover field Plotly would print with a hyphen is formatted in Python instead).
- **The landing's claim is on the type scale on a phone:** 19px (`--fs-xl`), not 1.25rem (20px).
- **Streamlit's Deploy button and ⋮ menu are gone** (`toolbarMode = "minimal"`), as across the family.

---

## [3.1.24] — 2026-12-01 — *A panel title keeps its words*
### Fixed
- **A panel title keeps its words.** A short title beside a long context shrank with it, so on a phone and an
  iPad the title broke mid-phrase (Sanket's *Sell · 3* read *Sell* above *· 3*; here and in Samhita, Swing and
  Arthagati too) while the context took the row. The title keeps its natural width; the context fills the rest of
  the row, or drops under the title when too little room is left. An empty right-hand slot no longer wraps onto a
  row of its own, which added 16px of empty band under the header. The shared fidelity block, in every member.

---

## [3.1.23] — 2026-11-30 — *A table's header on its panel*
### Fixed
- **A table's header sits on its panel's header band.** The table iframe began with 2px of top padding, a
  guard from before the panel header drew its own rule; it showed the panel's surface as a white strip
  between the grey header band and the grey column-header row of every table (plain on a phone: Vyāpti's
  Daily Breadth). The padding is gone; the band's rule is the one line between them.

---

## [3.1.22] — 2026-11-25 — *Text keeps its size on an iPhone*
### Fixed
- **Text keeps its size on an iPhone.** iOS Safari enlarges the text of a block it judges too wide to read
  ("text autosizing"): a table that scrolls sideways with long lines in it was drawn with its prose
  columns, and their headers, at twice the size of the rest (found on Nivesa's Audit Trail). The page and
  every table's own iframe now keep the type scale as written (the shared fidelity block, and the table iframe's stylesheet).

---

## [3.1.21] — 2026-11-24 — *The help icon, in step*
### Changed
- **The family's fidelity block, in step.** It gains the rule that makes a help icon's (?) follow its colour:
  Streamlit strokes the ring near-white at 60% whatever colour it is given, which all but hid it on Paper in
  Vyāpti, Pragyam, Arthagati, Nivesa and Anumaan. No widget here shows a help icon today; the block stays
  identical in every member, so the next one reads.

---

## [3.1.20] — 2026-11-23 — *The pages survive a restart*
### Fixed
- **A page link never goes dead.** Before a run there is nothing for the pages to show, and the
  app returned before registering them without registering them at all. A session that started on
  a page's address, or restarted under an open one (Streamlit Cloud reboots the app on every push
  to main, and wakes a sleeping app the same way), kept the old page links on screen for pages it
  had never registered: the next click showed the landing page, the address stayed where it was,
  and every link in the rail did nothing until the next run. The pages are now registered on every
  run, hidden before an analysis and each showing the landing page (or a failed preparation's
  message), so every address resolves, the stale links go, and a new run brings the pages back.
  Found in Vyāpti, reproduced here the same way.

---

## [3.1.19] — 2026-11-23 — *The window holds*
### Fixed
- **The chart window keeps its choice across pages.** The window control held the choice in its
  own widget state, which Streamlit deletes on any page that does not draw the control: a window
  picked on Mūla came back as the default after a visit to Overview. The choice now lives in one
  session key that each panel's control starts from and writes back, and clicking the chosen
  window cannot clear it. Found in Vyāpti, whose shared component carried the same rule.

---

## [3.1.18] — 2026-11-20 — *One box per tooltip*
### Fixed
- **A tooltip is one box, in the family's note type.** Every `help=` tip, the rail's refresh hint
  among them, drew a box inside a box: the tooltip rule styled the tip and the wrapper Streamlit
  nests in it alike, so it had two borders, two shadows and its padding twice. Its words kept
  Streamlit's own markdown type (Source Sans, 14px), so a two-sentence hint stood 250px tall in a
  narrow column. The wrapper is plain again and the words take the 10px mono note tier the rule
  always asked for: the same hint is one box, about half as tall, with every line inside it.

---

## [3.1.17] — 2026-11-19 — *The rail holds controls*
### Changed
- **The rail holds controls only.** The Record readout under the controls is gone (claims graded,
  hit rate, the any-day base, excess t and lean IC after a run). Every member's rail reads
  identity, controls, appearance, and VAAYDO's never had one; where a readout stood, each app
  showed a different kind of fact, and each pushed the appearance switch further down. Nothing is
  lost: the call's record is on the Overview reading and the System page.
- **The appearance switch sits at the foot on every screen.** Streamlit ends the rail with 96px of
  padding, so the switch "pinned to the foot" floated well above it on every screen, and on a rail
  taller than the screen it sat below the fold. The rail now ends 16px under the switch (plus a
  phone's home-bar inset), and the switch is pinned: where the rail scrolls, it stays at the foot
  on the rail's own ground and the controls pass behind it. A rail that carries the page list pins
  it on a desktop at least 820px tall; on a smaller screen it is the rail's last item, 16px from
  its end, so a long page list never leaves it half-hidden over the controls.

---

## [3.1.16] — 2026-11-19 — *The landing page in three segments*
### Changed
- **The landing page reads as Arthagati's.** Below the masthead and the claim, three segments in
  one order: **Engines** (the three parts of the system, each a plain paragraph on what it does
  and why it matters, then three short facts), **Inputs & Scope** (what it can be pointed at and
  the history behind it) and **Run Outputs** (the four things a run puts on screen). It ran
  Coverage, Systems, What a Run Returns: scope before the system it bounds. Each section now opens
  with one sentence saying what it holds.
- **Plain words.** The copy says what each part does and why it matters, without the internal
  shorthand it carried ("Recursive discounted DLM", "MP factors + asset blocks", "MSF + MMR
  oscillator", "HMM · GARCH · CUSUM"). A method's name stays only where it helps the reader.
- **One height, one row.** The three panels are one grid, so they stand at one height with their
  facts on one baseline (as Streamlit containers each sized to its own copy, the longest panel
  stood taller); the four output cards sit in one row, then two by two, then one per row on a
  phone (they wrapped three and one, the fourth alone on its row).

---

## [3.1.15] — 2026-11-18 — *The family console*
### Changed
- **One console, shared by the family.** `core/logger_config.py` is now the family console, the same file
  in all nine apps, as the fidelity block of `theme.css` is for the page. Seven consoles had grown
  from one design (five copies of the same module, two more embedded in Samhita and Swing) and
  drifted: rules 60 and 70 wide, phases written three ways, timers rounded to whole seconds
  ("[0s]"), colour codes written into captured logs, a second run id printed under the first.
- **One grammar.** The product's banner once per process; a run's masthead (title, version, one
  run id, its start); its inputs in a labelled block; numbered phases with their time; numbered
  steps that close with what they produced and how long they took; labels in one column, long
  values wrapping under it at 72 columns; ✓ ⚠ ✗ ℹ in their colours; result cards; and a closing
  line, RUN COMPLETE or RUN FAILED, with the run's time and its warning and error counts.
- **Library output joins the run.** yfinance's HTTP errors (`HTTP Error 401: Unauthorized{"finance":
  …}`), its "possibly delisted" notices and Python warnings (a pandas RuntimeWarning with its full
  site-packages path) printed raw into the middle of a run. Each now arrives as one dimmed ⚠ line
  naming its source, once per run, counted as a warning.
- **Colour only on a terminal**, so a captured log is plain text (`NO_COLOR` / `FORCE_COLOR` honoured).
- Data preparation is phase 1 of 5 (it was an unnumbered block above "Phase 2/5"); the run's
  configuration names its span and horizon, and the panel's eight count rows read as four.
- The Precedent phase reports its read (analogs, base rate, the matcher's skill); it printed nothing.
- Tattva's own module logs (fetch fallbacks, the circuit breaker) join the trace; they printed to
  stderr unformatted.

---

## [3.1.14] — 2026-11-18 — *Contribution over time, by date*

### Fixed
- **Mūla's "Contribution over time" table is labelled by session date.** Each row was labelled
  by its position in the engine's series ("2,851.00", "2,874.00"), a number that meant nothing
  on the page. Rows now lead with the session's date, newest first, and the band says what the
  rows are: "% contribution to fair value · every 25 sessions" (the history is a sample, one row
  every few sessions, not the latest sessions it claimed to be). The engine's history carries
  the date beside the position it already kept.

---

## [3.1.13] — 2026-11-18 — *Numbers written as text read as numbers*
### Fixed
- **Numbers written as text read as numbers.** A table column whose numbers arrive already
  formatted ("1,901.70", "+3.4%", "₹25,575", "12.4×", "1,625.48 (−14.5%)") was read by its type,
  text, so it sat left-aligned in the tertiary ink like a column of labels, beside the right-aligned
  numbers of the same table. A column whose every value is a written number (a dash for a missing
  one allowed) is now a numeric column: right-aligned, tabular, in the primary ink, and one the
  table colours by sign takes its colour from the written sign. The label column stays a label,
  whatever it holds. Brought from VAAYDO, where it was built.

## [3.1.12] — 2026-11-18 — *The appearance switch reaches the rail's foot*
### Fixed
- **The appearance switch reaches the rail's foot.** The rail is meant to read identity →
  controls → settings, with the Slate / Paper switch pinned to its foot. It stayed under the last
  control instead in every app whose rail is shorter than the window: the rail's content column
  was only as tall as its content, so there was nothing to push against, and Streamlit 1.52 wraps
  a keyed container in a layout wrapper, so the pin sat on the inner block rather than on the
  column's item. The column now fills the rail and the wrapper takes the pin; a rail taller than
  the window scrolls as before. Found while bringing VAAYDO into the family.

## [3.1.11] — 2026-11-17 — *Tooltips print rounded numbers*
### Fixed
- **Chart tooltips print rounded numbers.** Plotly.js 3.1, which Streamlit bundles, rejects a
  number format that pairs the sign flag with a fixed precision (`%{y:+.2f}`) and prints the raw
  float in its place: a tooltip read "Consensus : 0.2295574715461816 · NEUTRAL". Plain formats
  (`.2f`) were never affected, so the leak sat only in the signed readings. Every chart now passes
  through `fix_hover_formats` on its way to the page, which formats each signed value in Python
  and hands Plotly the finished string; a unified tooltip's header (the axis value) is rounded the
  same way. Measured by sweeping the pointer across every chart on every page.

## [3.1.10] — 2026-11-16 — *The cursor shows on Paper*
### Fixed
- **The cursor and typed search text are visible on Paper.** Streamlit's base theme is the dark
  one, and its inputs carried that theme's near-white text colour into two places the theme never
  named: the blinking cursor in every text, number and date field, and the characters typed into
  a dropdown to filter it ("Select transaction", "Select security"). On Paper's white fields both
  measured 1.2:1, all but invisible. Both now take the page's ink: 17.7:1 on Paper, unchanged on
  Slate. A dropdown keeps its hidden cursor; the letters you type are their own feedback.

## [3.1.9] — 2026-11-14 — *Rail buttons sized for the button*
### Fixed
- **A rail button's label is sized for the button.** Every button in the sidebar is a full-width
  44px action, but its label was 10px, the size of the 30px buttons in the page and the 24px
  theme toggle, so "RUN ANALYSIS" filled 79 of its 195px. The rail's buttons now carry the type
  scale's 12px. Where the rail narrows to 200px (1024px and below) the tracking closes from
  0.08em to 0.04em so the longest label still sits on one line. The theme toggle, the collapse
  arrow and the compact buttons in the page are unchanged.

## [3.1.8] — 2026-11-14 — *The sidebar stays open under a calendar*
### Fixed
- **The sidebar stays open while you use a pop-up drawn from it on a phone.** Below 768px
  Streamlit collapses the sidebar on any press outside it, so a tap on the page dismisses the
  rail. A date picker's calendar is drawn in a pop-up layer outside the sidebar, so on a phone the
  first tap on a day or a month arrow counted as "outside" and the whole sidebar closed under the
  finger. Every pop-up now keeps its presses to itself, as dropdown menus always did, and only
  below 768px; a tap on the page beside the sidebar still dismisses it. The script that does this
  rides in a zero-height frame lifted out of the layout, so no block on any page moves.

## [3.1.7] — 2026-11-14 — *One type system, one vertical rhythm*
### Fixed
- **Every label in the system's own faces.** Measured in all eight apps: every button, segmented
  control, tab and expander title rendered its label in Streamlit's Source Sans at 14-16px (the
  control was styled, but Streamlit wraps the label in a container that sets its own font). Labels
  now inherit their control's face; the ticker's separators, slider values and multiselect tags
  take the system's mono; one widget micro-label everywhere; page names at the rail's 12px; titles
  break into balanced lines instead of leaving one word on the last line.
- **One vertical rhythm.** A section's rule sat 24-72px below the block above it depending on what
  that block was; KPI cards sat flush on the panel below them; stacked card rows touched. Now:
  blocks in a section 16px apart, a boundary (section rule, page footer) 40px below the block
  above, a header 24px above its first block, a caption 8px under the block it describes. No
  doubled rule under a tab bar.
- **Rows keep one line and one height.** Cards in a row share the row's height (a row read
  162/132/132/147/147px); a row of buttons no longer drops its last button onto a line of its own
  on a tablet, and its buttons match when one label wraps.
- Section titles in Title Case and descriptions in sentence case throughout.

## [3.1.6] — 2026-11-14 — *Nothing hidden under the band*
### Fixed
- **Nothing hidden under a panel's header band.** Streamlit slides the element after a markdown
  header 16px up beneath it; once the header took Pragyam's opaque band, that covered the top of
  charts drawn right under it (subplot titles, the labels of reference lines placed above the
  plot). A chart under a header now starts below the band, with its own 8px of air.
- **Column headings sit on the band's rule.** A table under a header row that also holds the
  window strip started 10px below the band; it now sits directly on the rule, as under every
  other header.
- **Values and names at the plot's edge are drawn whole** (they were cut by Plotly's plot-area
  clip), and **reference-line labels take their tone at full strength** (some reused their line's
  25% tint).

## [3.1.5] — 2026-11-14 — *Pragyam's panel chrome across the family*
### Changed
- **Pragyam's panel chrome, across the family.** Every chart, table and readout panel's header
  (its context line, meta and chip) sits on a tinted band above a rule, as Pragyam's always did,
  so a panel reads as a labelled object and its content starts below the band; seven apps drew
  the header on the panel's own ground, where it ran into the first table row or the top of the
  plot. A header that shares its row with a window strip tints the whole row.
- **Pragyam's table rhythm.** Tables take 30px rows (were 27px in most apps) with the cell padding
  derived from the row height, so every row is exactly the height its frame is sized for: no
  clipped last row, and no blank strip under it.

## [3.1.4] — 2026-11-14 — *One button face across the family*
### Fixed
- **One button face across the family.** Measured in all eight apps, in Paper and Slate, at rest
  and on hover, the primary (run) button had drifted into several faces: a grey rim on the accent
  fill and a light-grey hover with dark type (Paper's generic button rules outranked the primary's
  own), a dark label on the accent (a Paper rule inking every markdown paragraph reached the
  button's label — Sanket's Run Screener), and Streamlit's own sans at 8px corners (Pragyam). The
  generic rules no longer match the primary at all, and one face is stated once: accent fill and
  rim, white mono label, uppercase, 6px corners, each appearance's own darker accent on hover.
- **One segmented control.** The appearance switch's idle segments are unfilled with tertiary ink
  in every app (one filled them grey, one white, with three different label inks).

## [3.1.3] — 2026-11-14 — *The copy keeps its gap below the header*
### Fixed
- **A panel's opening copy keeps its gap below the header's rule.** The header is markdown, and
  Streamlit's -16px bottom margin pulled the copy up under the rule: its first line sat 2px below
  the line. When text follows a header, the header keeps its full height, so the copy starts 18px
  below the rule, as in Arthagati's one-block panels. Charts and tables, which carry their own
  top inset, are unchanged.
- A toast's icon takes the accent (it kept the native near-white on Paper).

## [3.1.2] — 2026-11-14 — *A fidelity pass over every page*
### Fixed
- **A fidelity pass over every page.** Every page, tab and expander was scanned at 1440, 1024, 834
  and 390px in Paper and Slate for clipped or overlapping text, content past its panel or the
  page, chart-label collisions, native-theme colours on Paper and unreadable contrast; each
  defect was fixed at the rule that caused it.
  - *Panel header rows wrap.* On a phone a header's control (the 3M…ALL window strip) was pushed
    wholly outside its panel, invisible and untappable; it now drops to its own line.
  - *Nothing in the rail is cut with an ellipsis.* Page names on the 200px tablet rail, the
    tagline, and a select's value wrap instead.
  - *The page no longer drags sideways.* A KPI card's hidden tooltip opened to the right of an
    icon in the card's top-right corner and widened the page by 171px; it opens over its card.
  - *No native near-white or near-black on Paper.* The open-rail chevron (the only way to the
    navigation on a phone or tablet), help marks, slider min/max labels, expander rows and
    borders, toasts and unstyled widget labels are painted from tokens.
  - *Fields share one height.* A text input's wrapper kept a transparent 1px border, so every
    text field was 2px taller than the select or number field beside it.
  - *The instrument chip* no longer clips the tops of its capitals.

## [3.1.1] — 2026-11-13 — *Nothing sits on a panel's edge*
### Fixed
- **Nothing sits on a panel's edge.**
  - *Charts.* The chart box's 8px padding only displaced the figure, because Streamlit fixes that box
    at the figure's height: 8px out of its bottom (onto a footer's rule, or under the panel's
    clipping edge: the x labels, a bottom legend) and, on phones, 16px past the panel's right edge
    (the last x tick read "10(", the legend's end was cut). The top and bottom inset is now padding
    on the chart's container, and the figure fits inside it; the side inset is the figure's own
    margins (`PLOTLY_MARGIN` l/r +8).
  - *A panel's last line.* Streamlit gives every markdown block a -16px bottom margin, so a panel
    that clips at `overflow: hidden` ended 16px before its body did. Body markdown inside a panel
    keeps a zero margin, so a wrapped last line is no longer cut on a phone.
  - *Panel headers.* A long context line (instrument · window · units) wraps at word breaks instead
    of running off the panel on a phone.

## [3.1.0] — 2026-11-11 — *The call is graded as issued*

An audit read every module, ran Mūla on the whole catalogue and graded the call
the way a user would act on it (`docs/RESOLUTION_DIRECTIVE.md`). The call had
no measurable edge, and the page printed BUY and SELL anyway. This release makes
the system say only what it has measured, fixes the defects the audit found, and
adds a way to earn a call legitimately. (3.0.0 was used by a reverted build.)

### What you will see
- **A state, and a call only where one is licensed.** Overview reads `FAIR`,
  `CHEAP` or `RICH`. It reads `BUY` / `SELL` only when that side of the asset
  class's pooled record is at least one standard error above zero and beats the
  any-day base. With the committed record no side of any class is licensed, so
  every claim currently reads as a state with its record printed beside it.
- **No conviction percentage.** The six readings are shown with their numbers
  and are not multiplied: graded on past claims, their product did not separate
  good calls from bad.
- **About twice the history.** Gold's published valuations start in January
  2016 instead of June 2021 (2,797 sessions instead of 1,402).
- **A Universe page**: every catalogue target valued in one scan, cheapest
  first, each with its own record.
- **Zinc is gone** (its feed had 12 distinct prices), and a target whose price
  has stopped updating is refused.

### Added
- `pipeline/` — data preparation, every engine phase, the universe scan and the
  freshness notices, with no Streamlit in them. `app.py` is the shell (2,106 →
  908 lines).
- `convergence.intelligence.call_record` — claims graded as issued: entered at
  the next close, in excess of always holding the claimed direction.
- `studies/pooled_record.py` → `data/priors/call_record.json`; `core/trust.py`
  reads it. `studies/render_record.py` renders the README table from it.
- `studies/PREREGISTRATION.md`, `studies/candidates.py`, `studies/run_study.py`
  — seven fixed alternative readings, a 252-session holdout no script reads,
  one promotion bar. Run on the development sample: none clears it.
- The System page's "The Call's Record"; the gap's percentile of its own
  history beside the gap; total-return grading for dividend-paying targets.
- Tests: 25 → 47 (the pipeline end to end, ragged panels, Swayam's causality,
  the call record, the licence, the scan, total return).

### Changed
- **Data preparation is ragged.** A predictor keeps its leading gaps and is
  admitted by the engine when its own print count allows. Previously every
  target was cut to the listing date of its youngest predictor, and a predictor
  crossing the 1,500-row guard would have cut published history again in early
  2027.
- **The fetch starts on a fixed date** (`core.config.EPOCH`, 2015-01-01), and
  the vendor's own print mask is carried to the engine instead of being
  inferred from value changes.
- **Every grade is entered at the next close** (`EXECUTION_LAG = 1`): series
  IC, Swayam's view weights, the analog matcher.
- **Swayam's macro regression runs on log returns** with a causal replica
  screen (it used rolling correlations of price levels and a full-sample
  screen). A view with no macro read is carried wholly by its price signal, so
  the price-only views vote. The flow threshold scales with the instrument's
  own volatility.
- **Factor levels keep their meaning** when the active correlation memory
  switches: the incoming basis is matched to the one the levels were built on.
- **Crypto** is read on the model's five-day calendar by both engines.
- The precedent reading counts only when the matcher's own walk-forward skill
  at the horizon beats its base.
- The universe no longer lists reciprocals and re-denominations (INR/USD,
  JPY/USD, KRW/USD, CNY/USD, UDN, ten X/INR crosses) or the dead IEGA.L.

### Removed
- Conviction, its tiers and the STRONG / LEAN words.
- The convergence dimension machinery: four agreement dimensions, the online
  weight learner, the weighted composite and its drift-diffusion filter. The
  verdict read none of it. Convergence is now the two leans joined by date.
- Mūla outputs nothing read: the rolling OU refit and its projection, crossover
  signals, thirteen per-row diagnostics, the level R² card.
- The per-instrument tuning scaffolding in `core/config.py`, and `vault/`.

### Measured
- Call as issued, 27 targets, eleven years: about 45,500 claims, hit rate 47.0%
  against a 48.2% any-day base, and no side of any asset class above t = 1.
- Published values moved with the ragged panel and the factor fix (they had
  to); the call record stayed inside its noise at every step. Each commit
  message carries its own before and after.

## [2.8.2] — 2026-11-10

### Fixed
- **Black native surfaces on dark-mode phones.** With both `[theme.light]` and `[theme.dark]`
  in `.streamlit/config.toml`, Streamlit's native widgets followed the viewer's OS while the app
  follows its Paper/Slate toggle, so a dark-mode phone in Paper got near-black native surfaces.
  The config now has exactly one `[theme]` section (a fixed native layer for every viewer, as in
  Pragyam, Samhita and Swing), and the tab strip's overflow fade is painted from `var(--bg)`.
- Text inputs: BaseWeb's input wrapper is transparent and borderless, so the field's own token
  border is the only one (the wrapper painted a graphite box on Paper once the native layer is fixed).

## [2.8.1] — 2026-11-10 — *Layout fixes*

### Fixed
- **iPad portrait: a blank strip when the rail is collapsed.** At 1024px and below, the
  narrow-rail floor (200px) also held the collapsed sidebar's slot in the layout. It now applies
  only while the rail is open.
- **Icons drawn from `<rect>`** (cpu, grid, briefcase — e.g. "Model Quality", "What the
  Convergence Learner Concluded") rendered blank or dotted: icon normalisation stripped
  width/height from inner elements, not only the outer `<svg>`.
- **Rows of columns stopped 16px short** of the panels around them (KPI strips, card rows):
  Streamlit's column basis relies on flex-grow, which the design system turns off; each
  unwrapped row now gets the exact basis for its column count.
- **Tables lost their last row and their bottom 8px.** Cell padding rendered ~30px rows against
  the 27px budget the iframe is sized by, and the gap under the panel header was a margin the
  container did not account for. Padding now derives from the row height, and the gap is
  container padding the iframe height includes.

## [2.8.0] — 2026-10-17 — *One graded call · the council audit*

A five-seat review (Mūla methodology, the signal chain, the data layer, UI and
information design, product coherence) read every module against what the
system claims to be, ran it end to end on live data, and found the design right
and the machinery behind it pointing several ways at once. This release keeps
the architecture — Mūla, Swayam, Convergence, Precedent, the conviction chain,
the Paper/Slate design system — and makes each part say what it does.

### Changed — the call
- **One claim, six independent gates.** The conviction chain had seven gates,
  three of which re-counted each other (Mūla/Swayam agreement sat in the breadth
  gate, the agreement ratio and the half-Mūla consensus; mean reversion in two).
  It is now mispricing · reversion · cross-section · convergence · edge ·
  precedent, each asked once, and the tier cut-points' "six gates" rationale is
  true again.
- **The word follows the tier.** A cheap reading the gates do not support reads
  **HOLD** with the reason — never "BUY" beside "STAND ASIDE · no actionable edge",
  which the card used to print. LEAN / BUY / STRONG at low / moderate / high.
  Conviction prints as a percentage; inside the noise it prints "no claim".
- **The edge grades the call.** The Edge gate, trust chip, Overview KPI and rail
  read Mūla's own walk-forward IC at the horizon. They used to read a
  walk-forward of the unsigned *agreement* composite at 5 days on overlapping
  rows — which returned −0.01 on a synthetic signal with a planted IC of +0.31.
- **Reversion means price reverts.** On real data price accounts for 2–24% of
  daily gap closure; the rest is fair value moving to price. The reversion gate
  reads P(κ̂ > 0) from the price-side error-correction regression, not the gap's
  own stationarity.

### Fixed — Mūla
- Error-correction drift: published the opposite sign of the model's own
  expected move, at about one day's size labelled as ten (`phi` was the
  regression coefficient itself). Now `b·z·Σφᶻᵏ` with the gap's own persistence;
  synthetic correlation with the true h-day move +0.94 (was −0.89). κ̂ is
  published as −b (positive = reverts); its SD is an h-day SD.
- κ̂ printed **0.000** on every card (the hero read `mula_kappa`, the summary
  stored `kappa`).
- One engine, two directions: the zone stack (BUY/SELL, "OVERSOLD", window
  breadth) was built on 3/5/10-day windows — a two-week timing read, corr 0.85
  with the 5-day change in the gap. Re-based on 21/63/252-session windows and
  zero-anchored, it agrees in sign with the oscillator on every claim row.
  `Regime` is the oscillator's valuation state; the engine no longer publishes
  BUY/SELL of its own.
- The 3-day window was always empty (`min_periods` 5 > 3); the "robust z" divided
  by the 95% range, not the IQR (≈0.34× a z-score).
- **Model Spread** is now the SD of the fair-value level (median 17–77 bps), not
  the residual noise around it (≈274 bps, mislabelled). The oscillator's
  denominator is published as `GapScale`.
- **Valuation Confidence** composed a saturated term (P(φ<1) = 1.000 on every
  row) and printed a different number beside it; it is now √(P(κ̂>0) × XS).
- A withheld latest session was reported as "fairly valued" (NaN → 0).
  `get_current_signal` reads the last published row and flags the withheld one.
- The OU half-life labelled "full history" was a 60-day fit; the Bai-Perron test
  never ran (the class does not exist in statsmodels) and `break_detected` was
  always True; Hurst read 0.99 everywhere and fed nothing. Removed / corrected.

### Fixed — signal chain
- Swayam's view-skill learner credited momentum (+oscillator before a rise)
  while every consumer reads Swayam contrarian; it scores the bullish lean now.
  The 0.5 shrink was re-measured under the fix and kept (all differences < 1 SE).
- The convergence learner scored unsigned agreement against signed returns (in
  an up-trend it put 0.85 on a constant dimension); it scores each dimension's
  signed contribution, starts from the instrument's own prior, and recomputes
  the agreement ratio with the weights it learns.
- The consensus was demeaned by its own history, so it could read STRONG BUY with
  both engines at exactly zero; it is zero-anchored and causal, and read from
  Mūla's oscillator (not the window-agreement score).
- Dates with no Swayam row were scored against an impossible 50%/50% stand-in;
  they are skipped. The divergence count was anchored on the latest event, not
  the latest session. The precedent matcher filled a forming session's state
  with zeros and ignored its own "unusable" verdict.
- One DDM pass on the learned composite (two ran, neither was shown).

### Fixed — data and pipeline
- A stock symbol typed in one session joined every later fetch's panel and
  became a predictor of Gold — moving published history and the fingerprint.
  The fetch iterates the catalogue frozen at import; stocks never enter the
  shared frame.
- Swayam's MMR leakage guard matched names against tickers and dropped nothing
  (GLTR, r = 0.985, stayed in Gold's pool). Swayam's drivers are now the same
  friendly-named panel Mūla reads — one fetch, one panel.
- A cached switch-back showed the previous target's error-correction read; the
  Swayam caches were keyed by target only.
- The circuit breaker counted failures for the life of the process and treated
  "no such symbol" as a service failure (three typos opened it for every
  session); it counts consecutive failures, and a missing symbol is not one.
- Refresh pulled the universe twice and failed silently; it pulls once and says
  when it could not. Stale-snapshot warnings travel on the frame. "Reset", which
  promised a fast re-run and returned to the landing page, is **Start over**.
- The "gaps in the trace" report read a variable before it existed and never ran.
- US index targets were rebuilt by their own components (VTV + VUG explain 99.5%
  of the S&P 500); the whole US equity complex is excluded for them.
- Per-view frames are kept at the drill-down's nine columns once aggregation has
  used the full ~270 (measured ~76 MB per target before, held up to six times
  across the session caches).

### Changed — pages
- Every page leads with its answer and its own grade, then evidence. Overview:
  Call · Conviction · Valuation · Edge · Swayam net breadth · Agreement.
- **Mūla** plots the oscillator its call is made on, the ±0.5σ no-claim band and
  the error-correction read; driver importance moved here from Diagnostics.
- **Swayam** counts views, not "instruments" or "constituents"; shows the
  effective view count it promised and the per-view skill weights.
- **Convergence** no longer carries a "TATTVA CONVICTION" card with BUY/SELL words
  of its own; it shows agreement against the target's own history, the
  consensus, the learned composite and its edge, and the divergences table.
- **Precedent** uses the hero's one valuation classifier, prints distinct-episode
  counts with a usability flag, and says what it is: a base rate conditioned on
  the engines' own state, not a check independent of them.
- **System** (was Diagnostics) leads with every engine's edge side by side; the
  Stationarity chip was green for "Non-Stationary" (a substring test).
- **Data** shows the gap in % and σ (it rounded a log gap to 0.0) and exports the
  joined Mūla + Swayam + Convergence record.
- The chart window shows only where it frames the charts; snapshot panels say
  "full history". One freshness reading feeds both the notices and the chip
  ("CURRENT", not "LIVE").

### Removed
- `engines/fvo/`, `ui/tabs/tab_fvo.py`, `tab_aarambh.py`, `tab_nirnay.py`,
  `data/constituents.py`, the constituent scrapers and ETF basket,
  `analytics/hurst.py`, `analytics/structural_breaks.py`, and the dead config
  they left behind. These deletions were announced below but never reached the
  repository: the GitHub web upload adds and overwrites files and cannot delete
  them, so delete locally and push (or delete in the web UI) when publishing.
- Sixteen NSE sector indices yfinance serves 1–2 bars for (they could only fail);
  "India Sector ETFs" is the **Nifty 500** under India Indices.
- `scikit-learn`, `lxml`, `html5lib` (nothing imports them).

### Added
- `core/semantics.py` — the one sign vocabulary and valuation-state classifier.
- `tests/` — offline assertions: causality (`data[:T]` vs `data[:T−200]` exact),
  the ECM's sign and horizon, edge recovery, the learners' signs, the chain's
  rules. `python -m pytest tests -q`.

### Docs
- README, LICENSE citations and the landing page rewritten to the system as it
  is: the conviction chain as the headline, Mūla as a valuation (not a
  forecast), Swayam as self-views, counts from the catalogue that can run.

---

## [2.8.0-dev.2] — Mūla · Swayam consolidation (development notes)

*Recorded before the 2.8.0 audit. Several deletions below did not reach the
repository until 2.8.0 (see its Removed section).*


### Removed
- **The "V2 valuation core" rail selector.** With Mūla as the only valuation
  engine and Swayam as the only breadth engine, there is nothing to choose
  between — a migration-era control has no place in a shipped product (same
  doctrine as every retired knob before it: removed, not retained inert).
  app.py now always runs `MulaEngine`. The only fallback that survives is the
  silent import guard: if `engines.mula` fails to import in a degraded
  environment, the app runs the pipeline core without the ECM layer rather
  than crashing. No user-facing control, no session key.

### Ship-ready consolidation — MŪLA · Swayam
- **Engine 1 is MŪLA (मूल), Engine 2 is Swayam — the whole system now says so.**
  - **Package consolidation.** `engines/fvo/` is merged into **`engines/mula/`**:
    `base.py` (the recursive fair-value pipeline core, class `FairValueEngine`),
    `valuation.py` (long-run equilibrium leg), `factors.py`, `blocks.py`,
    `regime.py`, `ecm.py` (the error-correction / expert-pooling layer), and
    `engine.py` (`MulaEngine`, the class app.py runs). Public import surface:
    `from engines.mula import MulaEngine, FairValueEngine`.
  - **Dead UI removed.** `ui/tabs/tab_aarambh.py` and `tab_nirnay.py` were never
    imported by app.py (Nirnay even imported a nonexistent `engines.nirnay_self`);
    deleted. `data/constituents.py` (basket-mode routing with zero callers since
    Swayam's self-ensemble replaced baskets) deleted.
  - **Tab identity.** `tab_fvo.py` → `ui/tabs/tab_mula.py`
    (`render_mula_tab`); sidebar page title, landing-page System-01 spec row,
    theme band label, console phase names ("MŪLA ENGINE"), progress labels,
    run-report items, hero-verdict copy, convergence-tab help texts, divergence
    descriptions, and config header comments all read Mūla.
  - **README** rewritten to the Mūla/Swayam pairing, including the engine table
    (now describes the ECM read, κ̂ and drift decomposition) and project structure.
  - **Stable wire format, documented.** Deliberately NOT renamed: the ts_data
    column `FVO`, signal key `fvo`, per-instrument config fields `fvo_*`,
    constants `FVO_BURN_IN` / `FVO_MIN_PRINTS` / `FVO_VALUATION_DELTAS`,
    session keys `fvo_engine` / `fvo_ts` / `fvo_fit_key`, divergence type
    `FVO_LEADS`, and the `nishkarsh_*` conviction-model fields (cross-fork port
    contract, audit note F22). These are load-bearing across
    analytics/analogs.py, convergence/* and the InstrumentConfig registry;
    renaming them is a mechanical, grep-verified pass reserved for its own
    change. Every such site carries a comment noting the stable key.


### Removed
- **SPANDA from the product path; engine pairing is now MŪLA (Engine 1) + Swayam (Engine 2).**
  `engines/spanda/` is deleted along with its app.py Phase-3 branch, hero-card plumbing
  (`spanda=` verdict input, `spanda_hero` session keys) and the `SpandaProb` precedent
  feature hook. Rationale: after measuring both breadth engines on real data, the retained
  Swayam ensemble already carries skill-weighted aggregation over a span-to-weight member
  bank, and one orthogonal-views rebuild in the product was judged more surface than the
  evidence demanded. The measured lessons survive in the changelog history below and inform
  MŪLA's design (calibrated probabilities, multiple-testing discipline, two-way gates).
  The rail toggle is now "V2 valuation core (MULA)" and covers Engine 1 only.
  Superseded the SPANDA bullets in the Added entry below (pre-release; retracted here).

### Added
- **V2 engines behind the incumbent contract: MŪLA (मूल) valuation and SPANDA (स्पन्द) breadth**, toggled by the rail checkbox "V2 engines (MŪLA · SPANDA)" (`engine_v2_toggle`, default ON; auto-off if the packages fail to import).
  - **MŪLA** (`engines/mula/`) subclasses `FairValueEngine` — the entire proven pipeline runs unchanged — and adds the short-run **error-correction read**: Δp_t regressed on the LAGGED LEVEL gap identifies the reversion speed κ̂ with fast memories, which the level regression cannot do (one-step likelihood is degenerate on integrated regressands, not differenced ones). Three forecast families (valuation-led {1,z}, momentum-led {1,r}, full) are pooled by exponentially-discounted cumulative log predictive density (Geweke & Amisano 2011). Publishes `MulaKappa`, `MulaDriftPct` (expected h-day gap-closure move), `MulaSdPct`, `WValuation/WMomentum/WFull`; republishes `MRProb := WValuation+WFull` (legacy value preserved as `GapRevProb`). Regression runs on EWMA-standardised inputs — unstandardised, the unit-variance DLM priors destabilise (measured κ̂→2e5).
  - **SPANDA** (`engines/spanda/`) replaces lookback-variant ensembles with views over ORTHOGONAL information sets: UC trend/cycle (discounted local-linear-trend DLM), à-trous wavelet scale-consistency, TSMOM, vol-state, bipower jumps, Amihud illiquidity, OBV divergence, macro-orthogonalised momentum, Adams-MacKay changepoint drift, trailing-range position, macro-PC deviation. Each view is calibrated online to P(up|h) (ADF logistic, trained only once its horizon resolved), admitted/demoted by an expanding stationary-bootstrap Reality Check with Holm correction (Politis-Romano blocks preserve overlap-induced serial dependence), pooled by log-score softmax, and conviction-scaled by inverse realised vol (Barroso-Santa-Clara / Moreira-Muir direction). Output carries the legacy `Avg_Signal` schema (+`SpandaProb`, `PoolNeff`) so Phase-3 reduction and convergence consume it unchanged.
  - **Precedent** state vector gains availability-guarded features when v2 columns exist: `ExpertW` (WValuation), `GapSpeed` (κ̂), `SpandaProb`.
  - **Hero card** gains a conditional ECM gate (valuation-family weight × drift alignment) and SPANDA's pooled probability inside the breadth gate's detail.
- **research/realdata_study.py** — S6/S7/S8/S10-lite harness. Measured 2026-08-26, yfinance daily 2020→2026-08 (~1,650–1,730 rows/target):
  - Directional edge (pooled P(up) vs h=10d fwd return, Newey-West lag 10): **GC=F t≈+2.3…3.4, USDINR=X t≈+2.5, ^GSPC t≈+0.8 (no edge — honestly disclosed)**. Sign convention verified: prob-scale slopes positive where edge exists.
  - Calibration: every view's mean predicted P tracks its realised base rate within ~0.03 across all three targets.
  - Orthogonality: mean pairwise |ρ| ≈ 0.66–0.69 on real data (shared drift/base-rate component inflates it vs the synthetic 0.64); pool N_eff ≈ 8–10 of ~11.
- **research/smoke_spanda.py, research/smoke_mula_hero.py** — synthetic validation. OU-world recovery: κ̂=0.054 vs true 0.050; WValuation=0.70 (valuation family owns a reverting world); drift-vs-theory corr 0.95. Regime-flip stress: two-way admission demotes stale views without repaint (prefix-determined decisions).

### Fixed
- **Landing page (and 38 other sites) rendered the engine name as "ūla" —
  missing its leading M.** The identity sweep script had defined its
  substitution variable as `\u016bla` (ū + la) instead of `M\u016bla`, so every
  scripted replacement dropped the M: 36 sites in app.py — including the
  landing page's System-01 panel, console phase names ("ŪLA ENGINE"), and a
  dozen comments — plus two uppercase phase labels. A repo-wide repair pass
  (negative lookbehind, so intact instances were untouched) fixed all of them
  and asserts zero bare "ūla" remain across every .py/.md/.css; mojibake /
  replacement-character audit clean. The landing page's System-01 spec rows
  were additionally updated from the retired ensemble's descriptors
  ("PCA-OLS + Huber", "Walk-forward OOS") to Mūla's actual machinery
  (recursive discounted DLM · MP factors + asset blocks · ECM κ̂ by
  predictive likelihood).
- **SPANDA ensemble initially never trained** — the driver emitted predictions but never registered pending calls, so calibrators had zero samples and coverage was 0/N. Fixed via `ViewCalibrator.observe()`.
- **Stale-view persistence under permanent admission** — one-way gates let first-regime winners survive a regime flip (measured: post-flip accuracy 0.38–0.43 on five views). Admission is now two-way; because expanding-window decisions are functions of their prefix, history remains bit-reproducible.


### Fixed
- **Envelope tests measured the calendar, not the code.**
  `test_composition_sensitivity` and `test_fvo_invariants` fetched
  `today - 3650 days`, so at midnight the window START rolled forward and
  dropped the oldest bar. FVO is a recursive filter, so initialising one day
  later shifts EVERY subsequent state: settled values moved **0.49%-1.55%**,
  roughly 10x the drop-one-predictor sensitivity the first test exists to
  bound. It passed on 2026-08-17 and failed on 2026-08-18 with no code change
  between — the fastest way to teach someone to ignore a red suite. Both now
  PIN THE START and let the end roll, which keeps them current because
  appending data is precisely the property the system guarantees (and
  `test_reproducibility` measures at `0.000e+00`); moving the start is not.
  Verified: with the window pinned, FVO reproduces prior values to
  **0.000000%**, confirming no regression from the day's engine changes.
- **Snapshot backfill silently truncated an instrument's history, rewriting
  published output.** When yfinance rate-limits a ticker its column is rebuilt
  from a cached snapshot — but the candidate snapshots were ranked by *mtime*,
  and the pool is not homogeneous (observed spans: 2610, 2089, 783 and 2351
  rows). Whenever the newest happened to be the short one, the rebuilt column
  lost ~1800 rows of history; that instrument's admission and print counts
  changed, the factor basis changed with them, and every published date moved.
  Two fetches minutes apart hit *different* transient timeouts, so each rebuilt
  a different set of tickers: **1563 settled input cells differed, moving 5743
  published output cells from the first post-burn-in row onward, on 1 of 4 fetch
  pairs.** This is the mechanism behind the "markers change on previous dates"
  reports. Candidates are now ranked by **actual coverage of the required
  index**, with recency only as a tiebreak; a too-stale snapshot no longer drops
  the ticker outright but falls through to the remaining candidates. After the
  fix the same probe measured 1 differing input cell at row 2602 of 2607 (the
  last week) instead of 1563 from row 251. The snapshots themselves were never
  the problem — on shared dates they match a live pull to ~1e-4 with zero dates
  invented by forward-fill.
- **`_panel_fingerprint` could not see the change it existed to detect.** It
  hashed column names and index span only, so two fetches whose settled
  `ConvictionRaw` differed by 50% on a past date both reported
  `3daceb55a97a`. It now hashes settled CONTENT with the newest row excluded —
  stable through intraday ticking, moves the instant history moves. It flagged
  a real repaint (`fp DIFF`) on the run that exposed the backfill defect.
- **FVO confidence bands understated risk by up to 14 points.**
  `FairValueLo/Hi` was `exp(fv ± 1.96·sd)`, which assumes the standardised
  residual is unit-normal. Realised coverage of the nominal-95% band was
  **81.0% / 89.6% / 87.0%** (Gold / Copper / Silver) — an interval a position
  is sized against, systematically too narrow. Replaced with an
  **adaptive conformal** band: `pred_sd` still sets the scale, but the
  multiplier is the causal empirical quantile of realised `|fvo|`, and the level
  itself tracks realised coverage (Gibbs & Candès 2021) because residual
  dispersion is non-stationary and an expanding-window quantile lags it. Now
  **94.4% / 95.1% / 94.2%**, with widths flat and Silver's *narrower*
  (29.54% → 23.67%). A fixed conformal level was tried first and reached only
  91.7 / 93.3 / 94.0; splitting warm-up from post-warm-up refuted the
  hypothesis that the shortfall was the Gaussian opening year.
- **MMR was never exercised by any repaint test.**
  `research/test_repaint_real_full.py` called
  `build_swayam_frames(ohlcv, None, [], …)`, and `calculate_mmr` returns
  all-zeros with an empty candidate pool — so `MMR_Weight` was 0.0,
  `MSF_Weight` 1.0, and `Unified_Osc` bit-identical to `MSF_Osc`. Every
  non-repainting guarantee for Swayam covered the MSF half only, while MMR's
  rolling top-N driver selection over ~100 macro candidates — the most
  look-ahead-prone code in either engine — had no coverage at all. The harness
  now passes macro, and `assert_mmr_live()` guards against vacuous success: a
  dead MMR passes every determinism check, because a column of zeros never
  repaints.
- **MMR's leakage guard could not see an unnamed replica.**
  `swayam_macro_columns` excludes by NAME, so a series tracking the target at
  r ≈ 1.0 under an unrelated name survived it — the documented silent-death
  mode (driver selection locks on, deviation collapses, `mmr_quality` reads
  perfect). A structural screen now drops candidates above
  `MMR_REPLICA_MAX_CORR` inside `calculate_mmr`, where the data actually is.
  Correlation is used only to EXCLUDE, never to select or weight, so the
  per-bar driver ranking stays `shift(1)` causal. Removes nothing from today's
  240-column pool (0 survivors measured) — it guards a future addition.

### Changed
- **Swayam view skill-weighting is shrunk halfway toward equal weight**
  (`SKILL_WEIGHT_SHRINK = 0.5`). The weights are causal and never revised, but
  the skill they measure does not persist: split-half rank correlation of the
  weights is **-0.379 / -0.007 / -0.054** on Gold / Copper / Silver while raw
  spreads reach **9x**, and equal-weighting beat skill-weighting at h=10 on both
  Gold (-0.0324 vs -0.0104) and Copper (-0.0493 vs -0.0380). Shrunk rather than
  removed because Bitcoin is the counter-case (+0.744 persistence, and
  skill-weighting genuinely wins there). `1.0` restores the previous behaviour
  exactly. NOTE: none of those ICs is individually significant (0.0–0.7σ); what
  justifies the change is that the IC ordering agrees with the independent
  persistence measurement on all four instruments.
- **Snapshot-backfill notice raised from info to warning.** The old copy said
  only that momentum goes flat, which understates it — a rebuilt column is a
  different series, so the run's published history may differ from one that
  fetched cleanly.

### Added
- `research/test_swayam_invariants.py` — leakage, MMR liveness, determinism,
  weight scale, shrinkage bounds, redundancy disclosure.
- `research/test_fvo_invariants.py` — CI coverage, over-coverage, width
  usability, band ordering, adaptive-level clamps.
- `research/test_repaint_live_refetch.py` — two independent live fetches, full
  pipeline, every published column, date-aligned; treats a value published by
  one fetch and withheld by the other as a failure. Dumps every differing cell
  to CSV on failure.
- `research/repaint_rate_probe.py` — measures how OFTEN the live repaint fires,
  and separates a DATA cause (inputs changed) from a LEAK (outputs moved while
  inputs held), which need different fixes.
- `research/test_composition_sensitivity.py` — drop-one-predictor drift envelope.

### Fixed
- **Panel completeness is measured against the exchanges that were OPEN, not
  against the whole admitted universe.** The FVO panel spans ~14 venues and NYSE
  alone is 124 of 241 predictor columns, so a `printed / admitted` ratio collapsed
  whenever New York was shut — whether or not any data was actually missing. The
  gate was therefore wrong on **83 of the 88 rows it withheld**: Good Friday 2024
  printed 42 of the 45 instruments that *could* trade (a complete session) and
  scored 0.175, indistinguishable from Christmas Day's 10 of 53. Only four
  historical sessions are genuinely thin (Christmas, Good Friday, two New Year's
  Days, at 0.19–0.22 of scheduled). Coverage now runs through
  `data.calendars.panel_session_matrix`, which walks one calendar per venue rather
  than one per column, and the row count trusted by the statistics moved
  **2262 → 2345**. A new `NScheduled` column exposes the denominator.
- **`PANEL_MIN_PRINTS` added alongside the coverage ratio**, because a ratio
  cannot express estimability: a session where 10 instruments were scheduled and
  all 10 printed scores a perfect 1.00 and still cannot support the realised
  `k` of 13. Set to 30, roughly 2.3× median `k`.
- **Crypto was modelled as closed whenever New York was.**
  `resolve_exchange("BTC-USD")` fell through to the bare-symbol branch and
  returned `XNYS`, so every crypto instrument was treated as shut on weekends and
  US holidays. Added a `_CRYPTO` always-open sentinel, matched on the
  quote-currency suffix so share classes (`BRK-B`) still resolve to NYSE.
- **Convergence conviction cards rendered the string `+nan`.** The
  panel-completeness gate publishes NaN for an unsettled session, and all four
  cards guarded with `is not None` — which NaN passes. They now fall back to the
  last settled reading, labelled with the session it belongs to, and relabel the
  signal through `classify_normalized_signal` rather than a locally invented
  threshold.

### Changed
- **The newest session is published as `Provisional` rather than withheld.**
  Thin panels have two causes and only one is permanent: a live session is still
  filling (105 of 238 scheduled instruments had printed at 12:15 UTC and climbing),
  while a holiday never will. Withholding both cost the live reading to protect
  against four holiday rows. `publish` (the value is emitted) is now separate from
  `Valid` (the value may be *trusted*), with `Provisional = publish & ~Valid`.
  `Valid` still gates the analog precedent pool, adaptive tier estimation and the
  regime distribution, so a partial cross-section never becomes a precedent that
  today is matched against. "Forming" requires the row to be the current date —
  keying it to "last row of the slice" would have published a value in a truncated
  backtest that the untruncated run withdrew, which is itself a repaint.
- **The valuation family follows `publish`.** `FairValue`, its CI bounds,
  `Residual`, `ModelSpread`, `FVO`, `PctMispricing` and `Confidence` are masked on
  sessions the gate rejects, matching `AvgZ`/`ConvictionRaw`. On those four dates
  the target did not trade either, so `Actual` was a carried-forward quote and the
  fair value a regression against a tenth of the panel. `Actual` is deliberately
  left unmasked — it is an observed price, not a claim of ours.
- **Basket breadth removed; Swayam is the only breadth engine.** Nirnay ran a
  per-series MSF/MMR/regime kernel across a *basket* — an index's constituents,
  or a hand-curated proxy basket for a commodity/FX target — and aggregated the
  results into cross-sectional breadth. A basket is a proxy, and every proxy
  needed curation: which names, capped at how many, co-directional or inverse
  (there was a `TARGET_POLARITY` flag to flip the ones that ran the other way).
  Those were judgement calls the data never got to overrule, they went stale as
  constituents changed, and on a large index they cost a 503-symbol OHLCV fetch.
  Swayam asks the same breadth question of the target's OWN price across a bank
  of timescales × information-sets × mechanisms, so "breadth" means agreement
  among independent views of the thing itself. The kernel survived (Swayam is
  built on it) and moved to `engines/swayam/kernel.py`; the orchestration did
  not. **S&P 500 end-to-end: 830s → 45s.**
- **Swayam views are skill-weighted, not counted equally** (`view_skill_weights`).
  Each view's vote is scaled by its own discounted directional skill, so a
  timescale that has stopped predicting this instrument fades out of the
  aggregate without a grid having been chosen. Counts and percentages keep their
  exact scale (rows sum to the view count), and `Total_Analyzed` stays
  unweighted because coverage is participation, not skill.
- **Tuned constants replaced by causal estimates** (`analytics/adaptive.py`).
  Weights are the exponentially-discounted realised skill of what is being
  weighted, with sharpness scaled by `sqrt(n_eff)` so concentration requires
  *significance* rather than merely elapsed time. Classification and display
  cut-points are the expanding empirical quantile of the signal's own past,
  wired at every site that had a hand-set tier: the FVO engine's regime labels
  and current signal, the conviction interpretation card, breadth alerts,
  model-spread tiers, and the Unified-Signal plot markers. Config keeps the old
  values as **warm-up priors** — used only until an instrument has a year of its
  own history, so a new target's first year behaves exactly as before rather
  than flapping on a quantile of forty points.

  Measured effect: the p90 conviction cut-point resolves to 15.28 on Gold,
  12.26 on USD/INR, 11.94 on Nifty 50 and 13.10 on S&P 500, against a single
  pooled 15.13 for all four. Under the constant a quiet instrument sat
  permanently NEUTRAL and a volatile one permanently STRONGLY-something.

  What stays declared is structure — horizons, the view bank and discount grid,
  the estimability floors — because those are choices about the question, not
  estimates of an answer. Still genuinely hand-set and honest about it: the DDM
  filter constants, the analog blend weights, and the Swayam kernel knobs.
- **Intelligence: Optuna calibration → online learning.** The TPE search fit
  dimension weights and thresholds on the WHOLE history and applied the winner
  back across it, so adding one session rewrote every convergence score ever
  published; the winner was also persisted to disk and reloaded, making output
  depend on when you last calibrated. Weights are now learned recursively from
  outcomes that had already resolved — at date *t* the weights reflect outcomes
  through *t − h* and nothing later. The module went 1146 → ~330 lines, the
  optuna dependency and the profile JSON are gone, and the "Intelligence Mode"
  toggle went with them (there is no expensive optional step left to gate).
  The tab survives as a read-only diagnostic: learned-vs-prior weights, and the
  walk-forward IC that was always the honest number here.
- **Precedent analog now matches on valuation state.** The feature set gained
  **FVO** — how rich or cheap the target is versus its macro-implied level, in
  units of the engine's own predictive SD. The matcher previously read only
  price dynamics and breadth, so it would call two dates analogous while the
  asset was two SDs rich on one and two cheap on the other, which is the most
  decision-relevant difference the system computes. Dropped the rolling DFA
  Hurst feature: on a price series it saturated near its 0.99 clip and was
  effectively a constant, contributing a wasted dimension and a near-singular
  covariance direction.

- **UI: the "Graphite" ground replaces the navy one, and the page shell is
  restructured.** Three separate problems, one pass.
  *Colour* — the surface ramp was a saturated navy (`#04070D` → `#1E2C44`) under
  the stock Tailwind-500 semantic set (`#10B981`/`#EF4444`/`#F59E0B`). Every
  panel carried a blue cast, so the accent had to shout to read as interactive
  and the greens/reds read as decoration against an already-coloured field. The
  ramp is now near-achromatic graphite (`#0A0C10` → `#1C212A`) and the semantics
  are muted toward the institutional register (`#4C7DF0`/`#2CA36B`/`#DD5A5A`/
  `#D79A3C`/`#4E9FC4`). Every ink tier and every semantic hue clears WCAG AA on
  every surface it is used on, in **both** themes — including the 9px
  micro-label tier, which previously did not. `_PALETTE_RGB` (the chart palette)
  and the iframe table tokens moved with them, so a green line still equals the
  green value beside it.
  *Flow* — page order was: freshness notices → a decorative "◄ CONFIGURE"
  arrow → seven full-width timeframe buttons → command bar → content. The
  instrument you were looking at was the fourth thing on the page, under an
  apology and a control row. It is now: tape → command bar → toolbar strip →
  notice rail → content, identically on every page. Freshness notices are
  queued during the pipeline and rendered *below* the chrome they qualify, one
  compact row each instead of stacked boxes.
  *Modes* — the timeframe is a segmented control docked under the command bar
  (local scope), and the theme is a segmented Terminal/Paper control at the
  *bottom* of the rail (it was the first control under the brand, giving the
  least consequential switch in the app the most valuable position in it). The
  rail itself is now grouped by frequency of use — Instrument → Session →
  Model → Appearance — with real widget labels instead of markdown divs
  posing as labels, which also gives screen readers an accessible name.
  Overview leads with the KPI strip and follows with the conviction chain,
  rather than the reverse.

- **UI: one component system — panels, charts, tables, icons, motion.** The
  palette pass above unified how the app *looks*; this one unifies what it is
  *made of*.
  *Charts* — all eighteen now render through `render_chart_panel` into the
  shared panel chrome, and every one passes the same `PLOTLY_CONFIG`. That
  config existed as `PLOTLY_MODEBAR` and was wired to **zero** call sites, so
  every chart shipped Plotly's stock toolbar, its logo, and a link out to
  plotly.com — the one element in the app that visibly belonged to another
  product. Panel headers carry *context* (instrument · window · units,
  resolved from the same session keys the command bar reads) rather than a
  title, because every chart already sits under a section header that names
  it. Axis ticks and titles are the app's mono at its own micro sizes; the
  crosshair is now on **both** axes.
  *Tables* — all four go through `render_table_panel`. The iframe declared
  `IBM Plex Mono` while importing JetBrains, so the declared family never
  loaded and every table in the app fell through to the system default:
  tables were the one surface rendering in a typeface the rest of the UI does
  not use. Header rule went from a 2px accent bar (the heaviest horizontal
  line in the app, under its quietest content) to a hairline; rows from 42px
  to 27px.
  *Everything else* — nine `st.caption`s became one note tier, four
  `st.info`/`st.warning`s became the app's own empty states, `st.error` and
  the spinner were brought into the notice system, and the inline `style="…"`
  fragments in the tab files became shared classes. Icons are normalised to
  one stroke weight by `get_icon` regardless of what each SVG literal
  declares, and the Material glyphs Streamlit's nav forces on us are pulled to
  the same optical weight via `font-variation-settings`. Motion is three
  duration tokens and three easings, with `transition: all` removed and the
  progress bar's inline `box-shadow: 0 0 10px` glow — on the element every
  user watches for a full minute — deleted.

- **UI: the rail, the landing page, and where controls live.** The mark is
  pinned above Streamlit's page-nav (which cannot be preceded in the DOM, so
  it is positioned against the sidebar content box). Rail order is now
  Instrument → Model → Session → Appearance; the Source readout is gone and
  Session's actions are stacked full-width like the selectboxes above them.
  Navigation leads with Convergence, the read that combines the other two.
  The chart-window control has left the page chrome and now renders in the
  panel header of each page's primary chart. The cold-start screen gained a
  counted Coverage strip and a five-phase run breakdown with durations, so a
  three-minute first run is expected rather than discovered. Removed outright:
  the Recent Divergences table, FVO's Market State and Current Lookback
  States, Swayam's ensemble blurb, Precedent's prediction-history section, and
  the calibrated-model overlay — a second line making the same claim as the
  consensus, in the one colour reserved for interaction.

- **UI: alignment and legibility, measured rather than asserted.** The panel
  header holding the window control was built from two columns, and its text
  sat 8px below the control's centre line. Columns were the wrong primitive:
  `stColumn` computes to zero height, so centring the column centred an empty
  box while the text hung half its own height below it — and every override
  aimed at the column chain either did nothing or collapsed it outright. The
  header and the control are now siblings in one flex row, Streamlit's markdown
  wrappers are removed from layout with `display: contents` so no intermediate
  box can collapse, and the header no longer carries the padding and border the
  row already supplies. Also in this pass: the rail's collapse chevrons are
  drawn in app ink (near-invisible against Paper before, now 4.9:1); the brand
  reserves the chevron's width so the tagline is no longer clipped mid-word;
  the selectbox's text caret is hidden, since nothing here is an editable field
  shaped like a dropdown; help tooltips follow the active theme through their
  BaseWeb portal; and axis titles, tick labels and trace colours resolve per
  render instead of at import, so both themes get their own palette.

### Added
- **`research/test_repaint_real_full.py` — the remaining components, on real
  data.** Closes the gap the other two harnesses left: the Swayam view bank,
  the convergence dimension weights and the Precedent analog walk-forward were
  only ever asserted against a synthetic generator. All three now run on real
  yfinance history for Bitcoin (native 7-day spine, 834 weekend bars) and Gold
  (weekday spine), withholding 250 sessions. Ten checks, every one at
  `max drift 0.000e+00`.

  Two things the harness had to get right before it meant anything. First,
  `FairValueEngine.ts_data` carries a RangeIndex, not dates — an index
  intersection of two RangeIndexes silently compares by POSITION while looking
  like it compares by date; that is exact here only because truncation removes
  the tail, and the file says so rather than leaving it to be discovered.
  Second, the guarantee is "a value once PUBLISHED is never revised", not "the
  two runs are identical": the analog walk-forward leaves `Realized` NaN until
  a forward window completes, so the shorter run legitimately holds NaN where
  the longer one holds a number. Comparing that as a difference reported `inf`
  and called a correct component broken. The comparator now restricts to cells
  the truncated run actually committed to, which is the assertion that carries
  the meaning — a record extending is the opposite of a repaint.

- **`research/test_repaint_24h.py` — the non-repainting guarantee on the
  calendars that actually occur.** `test_reproducibility.py` proves the
  mechanism is causal, but it runs on a synthetic `bdate_range`, so it never
  sees the two things that make a 24-hour instrument different: bars on days
  the macro cross-section is shut, and a current bar that is still forming.
  This drives the same engine and the same causal primitives with real
  yfinance history for Bitcoin, Ethereum, Brent and Gold, on two spines — the
  weekday spine the app builds, and the instrument's own 7-day spine with
  weekend bars included, which is the case that would expose an alignment
  quietly re-indexing. It also perturbs the final bar 3% to simulate an
  unfinished session and asserts that nothing before it moves.

  All 26 checks pass at `max drift 0.000e+00`, including Bitcoin on its native
  spine — 2672 shared dates, 834 weekend bars, 20,108 finite cells — and the
  partial-bar case at 2921 prior dates. The final bar itself does move when it
  is revised, which is not repainting but the bar changing.

- **A target no longer has to be a predictor in order to be fetchable.** The
  macro batch pulls exactly the columns in `GLOBAL_MACRO_MAP` +
  `MACRO_SYMBOLS_YF` (plus the index levels merged into it), so a target whose
  ticker sits in one of those maps arrives for free — which was true of every
  commodity and FX target that predates this, because each is also a PREDICTOR
  under the same name (Gold, Copper, Dollar Index). A target outside those maps
  got no column at all and the guard downstream reported it as a failed source
  fetch: "'Bitcoin' data is currently unavailable". Nothing was wrong with the
  ticker — BTC-USD returns 366 bars a year — nothing fetched it.

  The injection helper that existed for free-form stock targets is now gated on
  the real condition (column missing, ticker is a yfinance symbol) rather than
  on `is_stock_target`, which had been the only known case of a target outside
  the batch. A new target now works by being registered, instead of also having
  to be added to the predictor universe just to be fetchable — which would have
  changed every other target's cross-section as a side effect.

- **Aluminium and Zinc (commodities), and a Crypto asset class** with Bitcoin,
  Ethereum, Solana, XRP, BNB, Cardano and Dogecoin — 36 targets to 45. Every
  ticker was fetched before being registered rather than assumed: `ALI=F` and
  `ZNC=F` both return full OHLC, and `ALUMINUM` and `JJU` (a zinc ETF) do not
  exist on yfinance at all. Aluminium and Zinc exclude `Base Metals (DBB)`
  from their predictor sets for the reason copper already did — DBB is roughly
  equal thirds of the three, so it would let the regression explain a metal
  with a basket containing it.

  Crypto is the first target class that trades 7 days a week: 366 daily bars a
  year against ~252 for a future, while every macro predictor prints on
  weekdays only. `data/calendars.py` has no calendar for it and falls back to
  a weekday mask, so weekend bars drop out of the model spine rather than
  being carried against stale macro — a Saturday move is real, but nothing in
  the cross-section was open to explain it. The class starts on the global
  default config; a hand-picked knob with no sweep behind it would be a guess
  wearing a number.

- **Dollar Index (DX-Y.NYB) as a target**, under Currency (FX). It was already
  in the macro universe as a PREDICTOR, which is the whole difficulty: the
  index is a fixed basket of six crosses (EUR 57.6%, JPY 13.6%, GBP 11.9%,
  CAD 9.1%, SEK 4.2%, CHF 3.6%), so most of the FX complex reconstructs it
  arithmetically rather than explaining it. Left alone, a handful of
  predictors rebuild the target to ~96% by weight and the residual that
  remains is rounding — an OOS R2 near 1.0 that means nothing. Fifteen columns
  are excluded for this target: the index column itself, the three USD-index
  ETFs that track it (UUP long, UDN its exact inverse, USDU a broad USD
  basket), and the component legs. Non-component FX stays, because AUD, the
  INR legs and the EM crosses drive the dollar rather than compose it; 191
  predictors remain. Verified end to end on a live run — mispricing -0.33 SD
  (0.3% vs fair value), walk-forward IC +0.033 across 6 windows, model spread
  93.9 bps. For comparison Gold reads 286.2 bps: a genuine uncertainty band in
  both cases, which is what a self-explained target would not have.

- **The dark appearance is called Slate**, not Terminal. Terminal named the
  application, not the surface — and the app is a terminal in both appearances,
  so the label distinguished nothing. Slate and Paper are both reading
  surfaces, one dark and one light, which is the actual distinction, and it
  matches the Graphite ramp the dark theme is already built from. The two names
  now live in one `APPEARANCES` tuple, and `theme_choice()` treats a value
  outside it as unset — a session opened before the rename still holds the old
  string in its durable key, and handing an unknown option to the segmented
  control as its default is an error rather than a fallback.

- **`research/test_reproducibility.py` — the non-repainting guarantee, asserted.**
  Runs the system on `data[:T]` and `data[:T-250]` and requires exact agreement
  on every shared date across the FVO engine, Swayam view weights, aggregated
  breadth, convergence dimension weights and the adaptive thresholds. A
  component that consulted the future cannot pass it, which is why this is
  asserted rather than argued. Verified on real market data too: withholding
  1/5/60/250 sessions leaves the surviving history byte-identical.

### Removed
- `engines/nirnay.py`, `engines/nirnay_self.py`, `data/constituents.py`,
  `COMMODITY_BASKETS`, `NIRNAY_BASKET_ALIAS`, `TARGET_POLARITY`,
  `TARGET_ARCHETYPE`, `apply_polarity`, and the `archetype`/`polarity`/`basket`/
  `basket_alias` config fields. `TARGET_ARCHETYPE`'s one genuine use — deciding
  whether a target's price column needs separate injection — became
  `STOCK_TARGET_MARKETS` / `is_stock_target`, which states that fact directly
  instead of inferring it from a routing label.
- Nine research studies whose subject no longer exists: the basket-engine
  sweeps (`nirnay_tuning_study`, `nirnay_index_check`, `nirnay_swayam_study`,
  `test_polarity`), the calibration comparisons (`conv_weights_study`,
  `calibration_lift_study`), and the three that existed purely to anchor the
  now-estimated tiers (`markers_study`, `hero_threshold_study`,
  `ui_anchors_study`). The suite went 20 studies → 8. Shared loaders they
  hosted moved to `research/_fvo_panel.py`.
- `optuna` from `requirements.txt` — nothing imports it any more.

### Fixed
- **The threshold lines moved while the markers no longer did.** Once markers
  were classified per date, the flat `add_hline` at today's tier level became
  the last moving element on the figure: the dots stopped being re-labelled but
  the bar they were measured against still slid with each run, so a dot could
  sit the wrong side of its own threshold. All five tier-based reference lines
  across the three rows are now step traces driven by the same per-date arrays
  the markers use, so line and dots always tell one story. Verified live: 6 of
  7 dotted traces vary over time; the only flat lines left are the fixed
  zero-lines, which should be flat.

- **The Unified Signal plot re-labelled its own history.** Markers were
  classified against `tier_now(...)` — a single scalar, the p90/p75 of the
  whole series "as of the last row", which that function's own docstring
  reserves for "display code that colours a SINGLE CURRENT reading". Applied
  across a series it re-tests every past point against a level that moves each
  time data arrives, so any dot near a tier boundary changes size and colour.
  The VALUES never moved — `causal_normalize` guarantees that, and the
  reproducibility harness asserts it — but the chart was asserting something
  different about a past date than it had the day before, which is repainting
  as far as a reader is concerned.

  All three rows (consensus, base conviction, Swayam average) now classify
  against `adaptive_tiers`, the column form of the same statistic already used
  by the FVO engine, where each row's level is built from strictly earlier
  rows. Measured on a 1700-point series with a late regime shift: withholding
  ONE day changed a past marker under the old path and 250 days changed 108 of
  1450 (7.4%); under the fix, zero past markers change at any horizon.

  Scope was narrower than first thought. The other thirteen `tier_now` call
  sites in the UI colour a metric card or draw a "today's level" reference
  line from one current reading, which is exactly what the scalar form is for.
  The convergence plot's three marker loops were the only place a card
  statistic was being asked to label a series.

- **The landing page is now on the section-rhythm contract, and so is every
  header that has no description.** The landing sat at 24px above its first
  rule and 8px between a header and its content, against 40/24 everywhere
  else. Chasing it exposed a real inconsistency underneath: on Streamlit 1.52
  the page column contributes no gap between a header and the block below it,
  so that distance was being made up from different parts depending on whether
  the header had a description — 8px with one, 24px without. `margin-bottom`
  is now the full 24px on every section header rather than 8px plus a gap that
  no longer exists. Verified on 1.52.2: landing reads 40/24/40/24/40/24/40 top
  to bottom, Data's description-less header 24px, and all six FVO headers 24px
  where they had been 8px.

- **A blue pill appeared beside the value in every dropdown.** Not the caret,
  which was already transparent — a 2px accent `outline` from the app's own
  `:focus-visible` rule landing on the selectbox's hidden type-to-search
  input, a 2px x 22px box. A focus ring with a 2px offset around a 2px-wide
  element is a floating pill, not an indicator. The ring is removed on that
  one input; focus is not lost, because the control around it already takes an
  accent border on `:focus-within` — a box the reader can actually see.

- **The four "What a run returns" cards clipped their own last line and came
  out uneven.** They were Streamlit containers, and on 1.52 the anonymous row
  that wraps markdown sized to 31px around 47px of copy and refused to grow —
  `min-height: fit-content`, `flex: 0 0 auto`, dissolving the wrappers and
  `overflow: visible` all left it at 31px. Each card was ~15px short, and by a
  different amount, which is what made the grid ragged. These four cards are
  static text and gain nothing from a container, so they are now one CSS grid
  of plain divs carrying the panel's surface, hairline and radius. Verified:
  4 cards, heights 116/116/116/116, widths 283/283/283/283, one row, nothing
  clipped.

- **The appearance toggle filled 59% of its control and truncated a label.**
  Its button wrapper carried `flex-basis: auto`, so it sized to its two
  segments and then declined to grow — 127px inside a 215px group. The
  segments were a correct 50% of the wrong box (64px each), `PAPER` ellipsed
  to `PAP…`, and the right third stayed dead however wide the rail was
  dragged. `width: 100%` was already on it and could not help: for a flex item
  the basis decides the main size, and an auto basis reads the content rather
  than the declared width. At `flex: 1 1 100%` the wrapper measures 209px and
  the segments 105/105 — 97% fill, both labels whole.

- **The UI was verified against a frontend that was never deployed.**
  `requirements.txt` asked for `streamlit>=1.51.0,<1.53.0`, so local ran 1.51.0
  and Streamlit Cloud resolved 1.52.2 — and 1.52 inserts an anonymous
  `display: flex; flex-direction: row` div between `stMarkdown` and
  `stMarkdownContainer`. Every rule in theme.css that repairs Streamlit's
  collapsing wrappers lands somewhere different because of it: the landing
  page's system panels rendered with their copy beside their spec rows at
  188px each instead of stacked at 375px, and the rail's group labels
  overlapped the controls under them. Reproduced locally by installing 1.52.2
  in a venv, which is the only reason the cause was found rather than guessed.

  Two fixes. `stMarkdownContainer` is no longer dissolved anywhere — leaving
  the innermost container as a block keeps its children stacked whichever
  wrapper sits above it — and the rail's group label carries an explicit 38px
  floor (16px group separation + 14px label + 8px to its first control)
  because the label's own margins overflow a row box that will not grow.

  Streamlit is now pinned EXACTLY, at 1.52.2: this package is a UI contract,
  not a dependency with a floor. Not 1.51.0, the version the design system was
  originally measured against, because 1.51 cannot run on Cloud at all — it
  requires `pyarrow<22` and pyarrow only ships cp314 wheels from 22.0.0, while
  Cloud is on Python 3.14. Verified on 1.52.2: landing panels stacked at 375px
  and nothing clipped, spec values 17px from the panel edge, section rhythm
  40/17, all rail labels at 8px clearance, zero phantom blocks.

- **Vertical rhythm had four sources and no contract.** Spacing between
  sections came from Streamlit's 16px flex gap, `.section-hdr`'s margin, its
  padding, AND a `section_gap()` helper that injected an 8px empty div taking
  a slot of its own in the flex column — so the space above a section rule was
  16+8+16 = 40px where an author had remembered to call it and 16px where they
  had not. Measured across FVO, Convergence and Swayam, identical-looking
  boundaries landed at different distances for no reason a reader could infer.
  All 23 calls and the helper are gone, and the boundary is now stated once:
  40px to the rule, 16px rule-to-title, 16px title-to-content, 16px between
  blocks. Re-measured: every page is a uniform 16px with no off-scale gaps.

  A second invisible element was doing the same damage between TABS. Four of
  the six pages emitted a decorative `<div class="tab-bg">` that CSS had
  already switched off — but `display: none` on the child does not remove
  Streamlit's element container around it, and that container still took a
  slot in the column's flex gap. So FVO and Convergence carried 56px above
  their first section rule while Data and Precedent carried 40px: identical
  markup, different spacing, for an element nobody could see. The markup and
  the class are gone. Measured across all five analysis pages afterwards,
  every section header on every page now reads the same — 40px to the rule,
  17px rule to title, 4px title to description, 24px description to content.

  The last of it was a lesson in measuring the wrong thing. The section header
  overflowed its own flex item by 16px — the exact gap meant to separate it
  from the section's first block — so the description landed flush on the
  cards. Dissolving the wrappers with `display: contents` made the header the
  flex item and restored that gap. But the BOX numbers then read 8px above the
  description and 16px below, which looks like correct grouping and is not:
  measured as INK, the visible distances were 26px above and 19px below, so
  the sub-header still belonged to the chart rather than to the heading it
  explains. Line-height was the whole story — a single-line title spends its
  extra leading below itself. The title gives up that leading (1.25 -> 1.1)
  and the row gives up its gap; measured after, 17px above and 27px below.
  The rail got the same treatment scaled down — it had been 0px under a group
  label (the label's margin was collapsing out of its flex item), 8px between
  controls and 44px above the next group, so a label sat *closer* to the
  control below it than the controls sat to each other. Now 8px within a
  group, 24px above one. The real cause took four tries to find, because the
  label's box is a lie: its rail item computes to ZERO height, so the label
  paints 14px and occupies none, and Streamlit lays the next control out 6px
  INTO it — which is what put the readout panel's border through the word
  MODEL. No margin or padding on a zero-height box can fix that. Dissolving
  the wrappers with `display: contents` makes `.sidebar-title` itself the flex
  item, so it occupies the space it paints; verified at 8px clearance under
  all four group labels, where three of them had been overlapping.

- **The landing page was built from components that existed nowhere else.** A
  bespoke `.fact-row` of oversized numerals where every other count in the
  product is a metric card; `.system-card` with a 2px coloured top bar where
  every other container is a 1px hairline panel; a floating `.outcome-grid`
  with no container at all; and no section headers, which made the landing the
  only page not on the section-rhythm contract. It is now built from the app's
  own parts — `render_section_header`, `render_kpi_strip`, `panel()` — and the
  three dead compositions are deleted from the stylesheet (21 rule blocks).
  Building it from panels surfaced a fifth instance of the container-collapse
  family: the panel body computed to 27px around ~209px of prose and spec rows
  and the panel's `overflow: hidden` cut the last row in half, 15px past the
  edge. Verified after: 3 section headers, 7 panels, 3 metric cards, zero
  bespoke compositions, zero phantom blocks, nothing clipped.

- **The progress bar did not say which phase of the run it was in**, while the
  console beside it printed `Phase 3/5: SWAYAM ENGINE` — one run described two
  different ways. The bar now derives the phase from the percentage against a
  single band table (`RUN_PHASES`), so ~25 call sites gained a correct phase
  readout without having to pass and maintain one by hand. Two percentages were
  wrong in a way the bar made visible: the convergence scoring loop ran to 85%
  and the step that follows it reported 83%, so the bar moved backwards
  mid-phase, and data acquisition finished on the FVO band's first number.
  Verified against a live run — phase labels match the console exactly, the
  sequence is monotonic, and the sub-lines carry real work (`225 Instruments ·
  1597 Rows`, `1/15 views` with the actual view names).

- **README read as a changelog.** It described the system in terms of what it
  used to be — "defaults = the former globals", "identical to prior behaviour",
  "the layer that replaced the tuned constants", "an earlier build offered" —
  which tells a first-time reader about a version they never saw. Rewritten in
  the present tense throughout. Two passages were also simply wrong: the rail
  order (it is Instrument → Model → Session → Appearance) and the chart-window
  control (it lives in the primary chart's panel header, not a toolbar strip),
  and one sentence about Swayam's data source had been left mid-edit and no
  longer parsed. Added a short reading path at the top.

- **The solid white crosshair, finally understood.** Plotly draws every
  spikeline TWICE — a contrast halo underneath, then the configured line on
  top — and the halo is not reachable from the figure object. With a
  transparent plot background it falls back to solid white at
  `spikethickness + 2`. Every previous attempt at this set `spikecolor`, and
  `spikecolor` was never wrong; measured mid-hover, the two elements were
  `stroke=rgb(255,255,255) width=3px dash=none` and
  `stroke=rgba(139,149,166,0.22) width=1px dash=3,3`. Verifying the figure's
  layout could never have caught it, because the layout was correct.
  Both lines are now styled identically from CSS off a `--spike` token, so
  the halo is no longer a separate mark and the crosshair follows the
  appearance mode: `rgba(139,149,166,0.45)` on Terminal,
  `rgba(90,100,114,0.45)` on Paper, 1px, 3/3 dashed, verified in both.

- **The stylesheet was pushing every page down by 16px.** `inject_css` ships
  theme.css through `st.markdown("<style>…")`, and Streamlit wraps that in an
  element container like any other block — `display: block`, height 0, first
  child of the page column, taking a full slot in the column's flex gap. The
  container is now hidden, which does not disable the CSS (a `<style>` tag is
  never rendered, and stylesheets inside a `display: none` subtree still
  apply). Measured after: zero real zero-height boxes remain on any page. The
  other block flagged alongside it turned out to be `display: none` already
  and was never consuming anything — an earlier probe of mine had mislabelled
  it.

- **The convergence plot's moderate-signal dots were effectively invisible.**
  Drawn at 55% alpha, a moderate red dot composited to **2.31:1** against the
  panel in Terminal and 2.46:1 in Paper — the marks a moderate reading depends
  on were the ones the eye could not find. Strength had been encoded partly in
  opacity, which is not a weaker signal but an unreadable one. Opacity now only
  separates "no signal" from "signal" (0.90 → 4.30:1 and 4.62:1), strength is
  carried by size alone (4 / 6 / 9px), and every marker takes a 1px outline in
  the panel's own colour so dots in a dense run read as separate marks rather
  than a thick segment. One tier definition now serves all three rows; the
  third row's comment claimed three tiers it never implemented.

- **Streamlit Cloud served 500s to every request, health checks included.**
  `requirements.txt` asked only for `streamlit>=1.42.0`, so the deploy resolved
  to whatever was newest. Streamlit 1.53 began moving off Tornado to
  Starlette/uvicorn and did not cap its Starlette dependency until 1.61.1;
  Starlette 1.4.0 had meanwhile made `thread_minimum_size` a required
  keyword-only argument of `GZipResponder.__init__`, which Streamlit's
  `_MediaAwareGZipResponder` subclass does not pass. Every HTTP request died in
  the gzip middleware before reaching the app — nothing in Tattva was involved.
  Pinned to `streamlit>=1.51.0,<1.53.0`, which keeps the Tornado server and the
  frontend the design system was measured against; a full dependency resolve
  for the deploy target (Linux x86_64 / Python 3.14) confirms 65 packages,
  Streamlit 1.52.2 on Tornado 6.5.8, no uvicorn, and no pre-releases.

- **Paper mode reset itself on every action that mattered.** The appearance
  choice lived in `theme_mode` — a WIDGET key — and Streamlit garbage-collects
  the state of any widget not instantiated during a run. The control sits at
  the bottom of the rail, so every path that returns or reruns before reaching
  it (Run Analysis, which calls `st.rerun()` from inside its own handler;
  target switch; Reset; Refresh) discarded the value, and the next run fell
  back to Terminal. That is why Paper survived idle reruns but died on exactly
  the actions a user takes, and why it read as "entirely buggy" rather than
  simply broken. The choice now lives in a plain session key, which is never
  collected. Verified surviving Run Analysis, a window change and Reset.
- **A session that lost its data pretended to be a cold start.** When the
  server drops `session_state` under memory pressure — routine on Community
  Cloud, where the results cache holds up to six full pipeline results — the
  app fell back to the landing page while the rail still read `run_analysis`
  and drew itself as live. Every control then pointed at state that was gone,
  which is the "sidebar looks loaded but clicking does nothing" report. The
  state is now detected and named, and the stale flag cleared.
- **Tab-local colour aliases were frozen at import.** `EMERALD = chart_color(...)`
  and friends were module-level constants, evaluated once when there is no
  session to read a theme from — the same import-time binding that stopped the
  original `COLOR_*` constants following Paper mode, reintroduced by the sweep
  that removed them. Inlined to their call sites, with a static check that now
  asserts no theme-resolving call runs at module scope.
- **The chart crosshair drew as a solid white rule.** At 1px `across` it was
  the loudest mark on the panel and belonged to no part of the design system.
  Now 0.5px, dotted, at the theme's own low-alpha spike colour.
- **The legend sat under the plot toolbar and was invisible on Paper.** It was
  anchored top-right, exactly where Plotly puts the modebar, and its font dict
  named a size and family but no colour — so Plotly used its own default ink
  rather than inheriting the layout font. Moved below the plot, right-aligned,
  with the colour supplied per theme.
- **Stacked-subplot y-axis titles did not align.** Plotly derives the title
  standoff from each subplot's widest tick label, so rows carrying different
  magnitudes ("0.5" vs "-100") put their titles at different x. Fixed
  standoff; the three convergence titles now share one left edge.
- **Paper (light) mode was applied one rerun late, and half-applied within
  that rerun.** `inject_css()` runs first in `main()`, but the derived `theme`
  key was written by the appearance control far down the sidebar — so on the
  rerun following a click the CSS still used the *previous* theme while every
  chart, which resolves its palette at render time further down the script,
  already used the new one. The page rendered as a mix of both. The theme is
  now derived from the control's own widget key at the top of `main()`, where
  Streamlit has already restored it, so the whole script agrees on one value.
- **The app's button rules had never matched a single element.** They were
  written as `.stButton > button`, but Streamlit renders the `<button>` inside
  a wrapper, so the child combinator selected nothing — every button in the
  app was wearing Streamlit's own face. On the dark theme that happens to look
  close enough that it went unnoticed for as long as the rules have existed;
  on Paper it rendered as a near-black pill with near-black text
  (`rgb(20,24,31)` on `rgb(20,25,32)` — measured, not inferred). The rules now
  target `[data-testid^="stBaseButton"]`, which is the button itself.
- **Paper mode wore the dark theme's text colour.** `.streamlit/config.toml`
  pins Streamlit to `base = "dark"` with `textColor = #E6EAF1`, and that is a
  STATIC config — it cannot follow a runtime theme switch. So on Paper the
  token swap repainted every surface white while Streamlit kept colouring its
  own internals near-white: navigation labels, button faces, input text and
  placeholders all rendered white-on-white, while anything drawn through the
  app's own classes stayed correct. That split is what made the failure look
  arbitrary rather than total. `LIGHT_TOKENS` now reclaims those natives
  explicitly.
- **Charts never followed the theme at all.** The tab files imported
  `core.config`'s `COLOR_*` constants *by value* at module load, and that
  palette is tuned for the dark ground: a `#2CA36B` that clears 5.9:1 on
  graphite manages 2.6:1 on white. Paper mode therefore flipped the chrome and
  the axes while every line, bar and marker kept its dark-theme colour — "some
  elements show up, some do not". Colours now resolve per render through
  `ui.theme.chart_color`/`chart_rgba` against a per-theme palette whose light
  values are the same hexes the chrome uses. Twelve in-plot rules hardcoded as
  `rgba(255,255,255,…)` (white on white) became `grid_rgba()`; the driver-
  importance bars, which *lightened* toward the panel as contribution rose,
  now vary opacity instead; `--violet` was the one semantic with no light
  override and its tints were inlined — both fixed.
- **Rail buttons wrapped mid-word.** "Refresh" at the app's uppercase +
  0.1em tracking broke to "REFRES / H" in the two-up Session row, leaving the
  pair at different heights.
- **Component copy inherited page typography through a stray `<p>`.**
  Streamlit runs component HTML through a CommonMark parser, which wraps bare
  text nodes in `<p>`; that `<p>` then picked up `.stMarkdown p`'s size,
  colour and 1em margins. It is why a section header's subtitle sat ~15px
  further from its title than the header's own row-gap specified, and it was
  doing the same, invisibly, inside several other components.
- **`render_table_panel(units=…)` raised `TypeError`.** `units` was not a
  declared parameter, so it fell through `**table_kwargs` into
  `render_data_table`, which has no such argument — every table panel that
  passed one died with `render_data_table() got an unexpected keyword
  argument 'units'`.
- **The command bar's session change was wrong by 100×.** `render_top_bar`
  received the change as a *fraction* (`0.0042`) and printed it through a
  `"%.2f%%"` format, so a `+0.42%` session rendered as `0.00%` — on every page,
  on every render, for the one number a desk reads before any other. It now
  takes percent points, with the flat band at half a basis point.
- **`analytics/causal.py` moved out of `engines/fvo/`.** The generic one-sided
  estimation primitives sat under an engine while `analytics.adaptive` imported
  them, pointing the dependency backwards — analytics is the layer engines are
  built ON. It surfaced as a genuine circular import the moment the adaptive
  layer was wired into both the engine and the UI.
- **The online re-weighting was overwriting `convergence_score` with the wrong
  quantity.** The published score is `-consensus_direction × agreement_strength`
  — direction from the engines' signed leans, magnitude from weighted agreement.
  The first implementation published the re-weighted *agreement* alone, which
  looks like a signal and moves like a signal but has no direction in it. Caught
  by `test_convergence_integrity`'s says-vs-does check (divergence 109.28 vs a
  0.2 tolerance), which exists precisely to catch this substitution.
- **`test_reproducibility` could certify all-NaN output.** Two frames of NaN
  compare equal, so a component that had silently stopped producing anything
  would have passed. The comparison now counts finite cells and fails when there
  is nothing to compare — found by injecting a deliberate repainter and watching
  the test pass it.

## [2.8.0-dev] — FVO engine

### Changed
- **Aarambh replaced by the FVO valuation engine** (`engines/fvo/`, ported from
  AMIS's Market Valuation Engine). Aarambh answered "what forward return do
  trailing macro momenta predict?" — a return-space supervised regression whose
  residual was a forecast error. FVO answers the question the rest of the system
  actually consumes: *where should this asset be trading, given the state of the
  world?* Log price is regressed on the **integrated** common factors of ~200
  macro instruments with time-varying coefficients — a dynamic cointegrating
  regression (Bierens & Martins 2010), not a spurious level regression: both
  sides are integrated and the residual is the deviation from the time-varying
  long-run relation, i.e. the mispricing.

  Two consequences. The residual is a **level**, so fair value is a price and the
  gap is a genuine mean-reverting spread — which means the OU half-life, ADF/KPSS
  and pivot machinery that Aarambh's mode flags had to suppress (they were
  measuring a forecast's persistence, audit finding F20) are now interpretable,
  and the OU projection is drawn again. And the residual's stationarity is
  testable **online**, so the engine can say whether valuation is informative
  *today* rather than assuming it always is.

  Two valuation views are averaged by their own out-of-sample predictive
  evidence: a **latent** view on the cross-section's principal factors, and a
  **block** view on 12 named asset-class aggregates (`engines/fvo/blocks.py`
  classifies each Tattva macro column). Leave-one-block-out refits give
  ablation-based driver importance and a cross-sectional consistency score.

  Everything downstream is unchanged: the multi-lookback robust-quantile
  z-scores, zones, breadth, DDM conviction, regime labelling, divergences and
  forward-change tests all now run on the mispricing gap, so the convergence
  layer, Nishkarsh, the Intelligence calibrator and the precedent analog matcher
  consume exactly the columns they always did. `FairValueEngine`'s public surface
  is deliberately identical; only `fit()`'s inputs changed (a price panel, not a
  feature matrix and forward labels).
- **`R² vs RW` → `R² vs Trailing Mean`** on the FVO tab. A random-walk null is the
  wrong yardstick for a level regression — one step ahead, yesterday's close beats
  any valuation of a near-integrated price, so that card read a large negative
  number for a perfectly sound cointegrating relation and measured a claim the
  engine never makes. The baseline is now the honest competitor: the asset's own
  causal 252-day trailing mean. New `Valuation Confidence` and `Mean Reversion`
  cards surface the engine's own gate (`mr_prob × xs_consistency`) and the ADF
  test on the gap.
- **Diagnostics "Feature Impact" → "Driver Importance"** — per-block ablation
  (refit without the block, measure how far the mispricing moves) instead of
  Aarambh's `coef @ pca.components_` read-off, which was uninterpretable across
  ~200 collinear macro series. It is also a genuine time series now: the
  ablations run every published session, where the previous attribution existed
  only for the last walk-forward chunk (audit finding C4).

### Removed
- **Every Aarambh training knob**, global and per-instrument: `MIN_TRAIN_SIZE`,
  `MAX_TRAIN_SIZE`, `REFIT_INTERVAL`, `RIDGE_ALPHAS`, `HUBER_EPSILON`,
  `HUBER_MAX_ITER`, `ENSEMBLE_MODELS`, `pca_components`, and the seven
  `aarambh_*` `InstrumentConfig` fields with their 61 tuned override entries. The FVO engine is recursive — no training window, refit cadence,
  ensemble roster or regularisation path — so none of them has a counterpart, and
  a tuning measured on a retired model is not evidence about the current one, so
  they were removed rather than remapped. Replaced by `FVO_BURN_IN`,
  `FVO_MIN_PRINTS` and `FVO_VALUATION_DELTAS` (plus `fvo_*` per-instrument
  fields) — estimability floors and a coefficient-memory grid argued from first
  principles in `core/config.py`, not searched.
- **`research/aarambh_tuning_study.py`, `confirm_max_sweep.py`,
  `test_aarambh_config.py`, `precedent_vs_model_sweep.py`** — sweeps of parameters
  that no longer exist. `run_tuning.py`'s suite, segments and config reference
  updated accordingly. New `research/_fvo_panel.py` holds the one copy of the
  app's valuation-panel construction; three studies previously carried
  near-identical copies that had drifted.
- **DFA Hurst is no longer surfaced** on the FVO tab (it remains on the engine for
  the signal contract and the analog feature pool). `analytics.hurst.hurst_dfa`
  fits a single log-log slope over box sizes 8..n/4, which is badly biased upward
  for a *short-memory* series — exactly what a mean-reverting valuation gap is.
  Measured on synthetic AR(1) at the gap's own ~7-day half-life it reads 0.96 at
  n=1354 and is still 0.78 at n=20000, against a true asymptotic 0.5, so it would
  have labelled a gap that ADF calls strongly stationary "trending" and
  contradicted the card beside it. This is a pre-existing limitation, previously
  invisible because Aarambh's forecast mode swapped the Hurst card for Val IC;
  fixing the estimator would change the analog matcher's Hurst feature too and
  belongs in its own change.

- **`FORECAST_MOMENTUM` → `ANALOG_MOM_WINDOW`** (`InstrumentConfig.forecast_momentum`
  → `analog_mom_window`). Not a removal: the constant did double duty as the
  forecast engine's predictor-momentum window *and* as the precedent analog
  matcher's state-feature window (trailing momentum, realized vol, and at 3× it
  the rolling Hurst). Those were never the same quantity — they shared a value —
  and only the second use survives, so it is named for that. Validated by
  `precedent_univ`, which is what always swept it.

### Fixed
- **Stale quotes no longer enter the valuation cross-section as fabricated zero
  returns.** An instrument now contributes only on days it genuinely printed. The
  exact mask is the vendor's own NaNs, but `data/fetcher.py` forward-fills at
  source, so a mask captured in `app.py` would be all-True and would assert that
  a Nikkei quote on a Tokyo holiday is a real print; the engine instead infers
  prints from where values change (conservative in the same direction as the gate
  itself), and `fit()` takes an explicit `printed=` mask for when the fetcher can
  supply one. Measured effect: ~5% of panel cells are stale carries.

## [2.7.0] — 2026-07-20 — *Nirnay-Swayam self mode · individual stocks · full per-instrument configuration · research-suite overhaul*

### Added
- **Interpretation layer is now per-instrument too** — markers, UI display tiers,
  classification thresholds, and analog blend weights, matching the engines.
  25 data-anchored interpretation constants (Unified-Signal markers, agreement /
  breadth / model-spread tiers, conviction + convergence display tiers,
  consensus/composite thresholds, `analog_w_*`) became `InstrumentConfig` fields
  (defaults mirror the module globals — pinned by a new sync check in
  `test_instrument_configs`). Read sites now resolve the active instrument's
  values: the convergence-classification threshold SEED is `_icfg.composite_thresholds()`
  (weights seed / nirnay oversold-overbought were already per-instrument); the
  Convergence / Aarambh / Nirnay tabs shadow their marker & tier globals with the
  active instrument's config; the analog matcher's maha/trajectory weights are
  parameters fed from `_icfg`. Structural constants (R²/ADF/KPSS/HMM cut-points,
  chart dims) stay global — statistical definitions, not distribution anchors.
  Behaviour-preserving until an override is wired via `_PER_INSTRUMENT_OVERRIDES`.
  The interpretation STUDIES (`markers`, `hero_thresholds`, `ui_anchors`,
  `conv_weights`, `analog`) now emit gated per-instrument recommendations too —
  percentile-anchor studies adopt a target-specific anchor only when its own
  distribution diverges from the pooled default by ≥25% with ≥250 obs; the IC
  studies use the engine gate — so every study is at full per-instrument parity.
- **Aarambh forecast engine is now tunable PER INSTRUMENT / asset class**, like
  Nirnay (`nirnay_*`) and Swayam (`swayam_*`). Seven training knobs moved onto
  `InstrumentConfig` — `aarambh_refit_interval`, `aarambh_min_train_size`,
  `aarambh_max_train_size`, `aarambh_ensemble_models`, `aarambh_ridge_alphas`,
  `aarambh_huber_epsilon`, `aarambh_lookback_windows` (defaulting to the global
  constants, so behaviour-preserving). `FairValueEngine.fit(..., config=<cfg>)`
  reads them off the instrument's config into per-run instance attributes
  (replacing the former module-global references throughout the walk-forward; the
  `@staticmethod` ensemble path takes them as parameters). `app.py` threads
  `get_instrument_config(target)` into the fit call, so any instrument or asset
  class can retune the forecast in isolation via `_PER_INSTRUMENT_OVERRIDES` /
  `STOCK_CONFIGS`. `aarambh_tuning_study` now emits a gated per-target
  `_PER_INSTRUMENT_OVERRIDES` snippet (via `research/_per_instrument.py`) alongside
  its class-level block, and a new `test_aarambh_config` (suite key `t_aarambh`)
  pins the threading contract.
- **Orchestrator "from scratch" run option** (`research/run_tuning.py`). A new
  interactive action `f) Run EVERYTHING end-to-end FROM SCRATCH` and a `--fresh`
  CLI flag wipe the persistent study-result cache (`research/.tune_cache/` — the
  aarambh resume CSV) and pass `--fresh` through, so a full re-run carries nothing
  from a previous report and recomputes every result. Segment / specific-study
  selections that include a cache-bearing study prompt for it too. Deliberately
  does NOT clear the raw market-data cache (`~/.cache/tattva`) — that is shared and
  expensive to refetch, and the preflight re-warms it. `--fresh` no-ops (with a
  note) when the selection has no persistent cache, and for the tests-only run.
- **Per-instrument configuration for the five catalogue classes.** Commodities,
  the currency, every India index, every US index and the ETF target now each
  carry their OWN tuned InstrumentConfig knobs, layered on their class default via
  a new explicit `PER_INSTRUMENT_TUNING` map in `core/config.py` (auto-seeded with
  a slot for every per-instrument-class target, so it can't drift from the
  catalogue). Hand-wired values live in `_PER_INSTRUMENT_OVERRIDES` and are
  validated at import (tunable fields only, real targets only). The India/US STOCK
  classes deliberately stay ASSET-LEVEL (one config per market via `STOCK_CONFIGS`),
  since free-form symbols can't be pre-tuned. `PER_INSTRUMENT_CLASSES` /
  `ASSET_LEVEL_CLASSES` name the split, and the derived-view invariant (each
  config == class default ⊕ per-instrument override) is pinned by
  `test_instrument_configs`. Behaviour-preserving until values are wired.
- **Studies now emit PER-INSTRUMENT recommendations.** `swayam` (per-commodity
  Swayam grid), `nirnay_index` (per-index MSF, expanded to all 24 India indices),
  `nirnay` (per-target basket knobs for USD/INR + Jeera) and `per_asset` (per-index
  MSF for S&P 500 / Nasdaq 100 / Dow Jones + the ETF target) each print a gated,
  copy-paste-ready `_PER_INSTRUMENT_OVERRIDES` snippet via a shared helper
  (`research/_per_instrument.py`). The gate adopts a per-instrument value ONLY when
  that target's own best |IC| clears an absolute floor AND beats its class-default
  |IC| by a margin — otherwise the instrument keeps its class default (no
  overfitting per-target grid noise). `per_asset`'s stock classes stay pooled
  (asset-level), matching the config split.

### Changed
- **Per-instrument values wired from the 2026-07-20 from-scratch suite run**
  (`reports/tuning_20260720_025604.txt`; full 19-study run, `--fresh`, on the
  fixed aarambh baseline). The per-instrument layer fired as designed — the
  studies gate-passed a systematic set of overrides now in
  `core.config._PER_INSTRUMENT_OVERRIDES` (24 instruments):
  - **19 India indices → long MSF** (`nirnay_index`). India equity indices
    systematically prefer MSF 25–60 over the commodity-tuned class default of 5,
    with |IC| up 3–7× (Nifty Energy 0.164 vs 0.061; Nifty Services 0.148 vs
    0.022; Nifty Metal 0.145 vs 0.045). Nifty PSU Bank is the lone short-window
    winner (MSF 3). FMCG/IT/MNC/Media wanted short windows but within noise →
    kept at default; Smallcap 100 had no basket.
  - **Copper → swayam_lengths (8,14,22,34,52)** (`swayam`; |IC| 0.075 vs 0.044).
    The other commodities' grid stayed at the class default (within noise).
  - **US indices + ETF** (`per_asset`): S&P 500 MSF 40, Nasdaq 100 MSF 18, Dow
    Jones MSF 8, India Sector ETFs MSF 12 (each |IC| 0.11–0.16 on its basket).
- **Class-level / global constants applied LITERALLY from the same 2026-07-20
  report, per explicit user directive** (track the report's recommendation outputs
  rather than the "adopt only beyond noise" default). Applied:
  - **Aarambh** (`aarambh_full` RECOMMENDED block): `REFIT_INTERVAL` 63→**40**,
    `ENSEMBLE_MODELS` →**("ols",)**, `MAX_TRAIN_SIZE` 350→**150**, `MIN_TRAIN_SIZE`
    150→**1000**, `RIDGE_ALPHAS` →**(0.1,1,10)**, `HUBER_EPSILON` 1.1→**4.0**,
    `InstrumentConfig.pca_components` 2→**20**. ⚠ MIN>MAX is an OFAT interaction —
    the engine uses `max(MAX,MIN)` so the window is 1000 and MAX=150 is INERT;
    flagged at the constants and worth a joint MIN×MAX grid. A single-member "ols"
    ensemble also zeroes the Model Spread indicator. (These ICs are small and some
    non-monotonic — applied as directed, not as an endorsement of separation.)
  - **Nirnay class-level** (`nirnay` best-per-knob): `NIRNAY_MSF_LENGTH` 5→**20**,
    `NIRNAY_ROC_LEN` 2→**60**, `NIRNAY_REGIME_SENSITIVITY` 6.0→**8.0**,
    `NIRNAY_MMR_NUM_VARS` 4→**15** (base_weight 0.0 unchanged). The per-instrument
    India/US-index overrides above still supersede the MSF default for those targets.
  - **DDM** (`ddm` best-mean-IC leak, gain held): consensus `CONV_DDM_LEAK_RATE`
    0.15→**0.01** (drift 0.012); engine `DDM_LEAK_RATE` 0.65→**0.03** (drift 0.056).
    Much lighter smoothing of the hero trend / conviction display (a product-character
    change; lag stays within the 10d horizon).
  - **Interp markers/thresholds** (`markers` / `hero_thresholds` anchors):
    `UI_CONSENSUS_STRONG/MODERATE` →**0.41/0.27**, `UI_CONVRAW_STRONG/MODERATE`
    →**66.67/33.33**, consensus `DEFAULT_THRESHOLDS` →**±0.284/±0.428** (p75/p90).
    COMPOSITE_THRESHOLDS already on-anchor (±0.19/±0.33 ≈ p75/p90) → unchanged.
  - **stock_us** (asset-level, `per_asset`): `swayam_roc_frac` 0.7→**0.55**
    (stock_india unchanged; both stay pooled at market level).
  - **Not changed — the report recommended KEEPING current:** `conv_weights`
    (factory vector stands; best alt scored negative), `calibration_lift`
    (consensus-primary stands), `analog`/`analog_confirm` (current 1/0/0 wins),
    `LOOKBACK_WINDOWS` (already at the recommended ultra-short(3-10)), the analog
    horizon/precedent structure (validated).
- **Re-tune from the 2026-07-18 full suite run** (post per-instrument / self-mode
  refactor; `research/reports/tuning_20260718_173837.txt`). Each result was read
  against its study's own "adopt only beyond noise" rule — most knobs stood; two
  changed:
  - `NIRNAY_MSF_LENGTH` **18 → 5**. Short MSF windows won CROSS-UNIVERSE at the
    corrected baseline — `nirnay` (commodity/FX baskets: |IC| 0.083 @5 vs 0.039
    @18) and `nirnay_index` (India indices: 0.103 @5 vs 0.050 @18) both peak at
    the short end, with 18 in the worst part of each curve. Basket-mode only
    (self-mode Swayam members carry their own `swayam_lengths`).
  - `COMPOSITE_THRESHOLDS` **±0.11/±0.16 → ±0.19/±0.33** (p75/p90). The composite
    distribution shifted once commodities moved to Swayam self mode, and the old
    pair had drifted to ~p58/p69 (moderate firing 42% of days); re-anchored to the
    house occupancy convention. Cascades to the intelligence seed thresholds and
    the conviction-model display tiers (both derived), which auto-tracked.
  - **Stood, per each study's rule:** Nirnay ROC/sensitivity (inert), base_weight /
    MMR_num_vars (gains concentrated in self-mode or single targets), the Swayam
    grid (within noise), both DDM filters (the lower-leak IC "gain" is just less
    smoothing + more lag — a product choice), convergence dim-weights (inert), and
    the UI/marker anchors (within convention, or an unexplained ConvictionBounded
    shift not worth chasing on one run).
- **Research: fixed the stale `aarambh_tuning_study` baseline.** Its `BASE` held
  `refit=5/maxt=750/mint=500/pca=20` while live config is `63/350/150/2`, so the
  2026-07-18 aarambh sweeps measured interactions off-baseline (their numbers are
  not authoritative). `BASE` now pulls from live config (as `nirnay`'s already
  did), and the stale hardcoded "base: len20/…" header renders from `BASE`.
- **Research: hardened `per_asset` stock-universe fetching against rate-limiting.**
  The self stock classes fetched one ticker at a time (~200 individual yfinance
  round-trips across Nifty 100 + Nasdaq 100), which tripped the rate-limiter and
  opened the circuit breaker on the 2026-07-18 run — Nasdaq 100 collapsed to a
  ~40-name snapshot, so nothing from those two classes was adoptable. Each
  universe is now batch-fetched in ONE call up front (`_prefetch_ohlcv`); a
  prefetch below `MIN_UNIVERSE_COVERAGE` (75%) is flagged `[UNRELIABLE: thin
  universe]` in the recommendations instead of silently trusted, and
  `STOCK_UNIVERSE_CAP` is now env-overridable for a fast smoke pass. No config
  values change from this — it makes the *next* `per_asset` re-run trustworthy.

### Fixed
- **Nirnay-Swayam self-mode copy propagated to the rest of the UI.** When self
  mode was added the Nirnay tab was made mode-aware, but the Convergence tab, the
  cross-system divergence messages, and the hero fallback still assumed a
  constituent basket — so a commodity/stock target (which runs Swayam self mode)
  read "Nirnay constituents haven't turned", "Bottom-up constituent momentum",
  "The constituent basket's data ends…", and "Aarambh only (no basket
  convergence)". These now read mode-aware/neutral wording ("views" vs
  "constituents", "bottom-up breadth", "the instrument's own price data"). All
  the underlying LOGIC was already in sync — the numbers were correct (identical
  breadth schema, `expected_constituents`/coverage handled, polarity a no-op in
  self mode); only the descriptive copy lagged.

### Changed
- **Every instrument now carries its own full config (`InstrumentConfig`).** The
  system moved from global engine constants + a few sparse per-target maps to an
  explicit per-instrument config registry (`INSTRUMENT_CONFIGS` in
  `core/config.py`): each instrument's config holds BOTH its routing (Nirnay mode /
  basket / polarity / excluded predictors) AND every tunable engine knob — Nirnay
  (MSF length, ROC, regime sensitivity, base weight, MMR vars, oversold/overbought),
  the Swayam grid (lengths + ROC fraction), Aarambh forecast horizon/momentum/PCA,
  convergence DDM (leak/drift/lrv) and dimension weights, and the precedent term
  structure. `app.py` reads `get_instrument_config(active_target)` once and drives
  the whole pipeline from that instrument's fields, so any instrument can be retuned
  in isolation without touching the others. **"Defining them is a must":** every
  named catalogue target (6 commodities, USD/INR, all 24 India indices incl. Nifty 50
  & Nifty 50 - PE, 3 US indices, the ETF universe) has an EXPLICIT registry entry —
  the 22 non-Nifty-50 India indices copy the Nifty 50 baseline tuning by design but
  are each present as their own entry; `get_instrument_config` raises for an
  unregistered target rather than falling back silently. India/US **stocks** are
  configured per asset class (`STOCK_CONFIGS`), and each free-form symbol gets its own
  registry entry (cloned from its market's class config) at resolution time via
  `register_stock_target`. Per-class default configs (`CLASS_CONFIG_DEFAULTS`) let a
  whole asset class be retuned in one place. **Behaviour is byte-identical on
  introduction** — every field defaults to the exact former global constant, so the
  signal only changes once a specific instrument's (or class's) config is edited to
  diverge. The legacy per-target maps (`TARGET_ARCHETYPE`, `TARGET_POLARITY`,
  `TARGET_EXCLUDED_PREDICTORS`, `COMMODITY_BASKETS`, `NIRNAY_BASKET_ALIAS`) are
  retained as the routing source the configs are built from, so downstream consumers
  are untouched. New test suite `research/test_instrument_configs.py` (completeness,
  defaults-equal-former-globals, routing parity, the India-index copy rule, stock
  asset-class registration, and per-instrument tuning isolation).

### Removed
- **The Signal-Horizon selector (Tactical 10d / Positional 20d) is gone —
  Tattva reads one fixed horizon.** By the system's own walk-forward evidence
  (`precedent_univ` + `precedent_model`) the leakage-free directional edge lives
  at 1–10d and fades by 15–20d, so the 20d "Positional" option was a
  slower-turnover re-expression, not an independent edge; it doubled the
  Intelligence calibration surface (a second profile per target) and asked the
  user a question the evidence already answered. `SIGNAL_HORIZONS` /
  `DEFAULT_SIGNAL_HORIZON` are replaced by flat constants — `FORECAST_HORIZON`
  (10), `FORECAST_MOMENTUM` (20), `HOLD_HORIZONS` (5/10) — and the convergence
  DDM now reads the shared `CONV_DDM_*` consensus-filter tuning directly (the
  per-lens DDM override only ever differed for the removed Positional lens).
  Behaviour is byte-identical to the previous **default** (Tactical) run: same
  forecast horizon, momentum window, DDM parameters, calibration grid, and
  precedent hero read (10d). The Intelligence profile key drops its lens tag
  (now one profile per target); existing on-disk profiles keyed `"<target> ·
  Tactical (10d)"` won't match `"<target>"` and recalibrate once on next run.
  The Precedent tab is unaffected — it already shows the fixed 1/3/5/10/20/60d
  term structure independent of any lens.

### Changed
- **Liquid commodity futures now run Nirnay in Swayam self-mode.** Gold, Silver,
  Copper, Cotton, and Brent Crude are re-classified `TARGET_ARCHETYPE = "self"`,
  so Nirnay is formulated on each commodity's OWN front-month futures OHLCV (the
  self-referential timescale × information-set × mechanism ensemble,
  `engines/nirnay_self.py`) instead of a curated basket of related miners /
  agribusiness names. The futures carry real yfinance volume, so the MSF
  microstructure/flow components stay genuine. Nothing downstream changes — the
  ensemble emits the identical breadth schema the basket did, and the leakage
  guard (`swayam_macro_columns`) already drops the commodity's own macro column
  from the self-MMR driver pool. **Two commodity-group targets stay on baskets
  by data necessity, not preference:** *Jeera* (NCDEX cumin has no yfinance
  OHLCV — sheet-sourced Close only — so a Swayam ensemble can't be built; keeps
  its hybrid Indian-agribusiness basket) and *USD/INR* (FX, its own sidebar
  category and volume-less on yfinance; keeps its dollar-strength proxy basket).
  The retained `COMMODITY_BASKETS` for the now-self targets are still resolved
  by `research/nirnay_swayam_study.py` for its self-vs-basket A/B IC comparison.
  The sidebar shows a "Nirnay · Swayam self-ensemble" hint for these targets.
- **Precedent analog term structure expanded to a fixed 1/3/5/10/20/60d span,
  1d promoted to a normal horizon.** The Precedent tab previously showed the
  active lens's hold grid plus an "honorary" +1d reference tile (so Tactical
  read 1/5/10d, Positional 1/10/20d), with 1d caveated as "no edge, reference
  only." It now shows a **fixed, lens-independent** term structure —
  `PRECEDENT_HORIZONS = (1, 3, 5, 10, 20, 60)` in `core/config.py` — across the
  base-rate cards, the analog-card forward-return tiles, and the walk-forward
  **Analog Skill — Term Structure** chart. **1d is now a first-class horizon**
  (no honorary caveat); where the analog edge is genuinely weak (the 1d and
  60d ends), the per-horizon walk-forward IC + p-value on the skill chart
  disclose it honestly rather than a blanket note. The `PRECEDENT_HONORARY_HORIZON`
  constant is removed. The hero card's precedent second-opinion is unchanged —
  it still reads the base rate at the active lens's forecast horizon (10d
  Tactical / 20d Positional, both members of the new set). Because the analog
  cards now display a 60d column, `find_similar_periods`' Theiler exclusion gap
  and tail purge widen to 60d for that card set (analogs are drawn ≥60 trading
  days apart so the 60d outcome column is non-overlapping) — fewer but more
  genuinely-independent analogs; the per-horizon walk-forward chart is
  unaffected (it already uses each horizon's own gap).

### Fixed
- **Individual-stock targets failed with "data is currently unavailable".**
  `STOCK_TARGETS` tickers were registered into the sidebar (`ALL_TARGETS`)
  but never added to the macro batch `fetch_commodity_dataset` pulls, so the
  target's own price column never reached the Aarambh model matrix and the
  target-column guard in `app.py` failed clean with a misleading "pick
  another target" message. Fixed with a single-ticker injection path
  (`data.fetcher.fetch_stock_target_series`, called from
  `app._ensure_stock_target_column` before the guard) — deliberately NOT a
  macro-batch addition, since that batch's cache is keyed on `(start, end)`
  only and a per-target ticker set would break cache coherence. The guard's
  error copy now distinguishes a genuine stock-fetch failure (names the
  ticker) from a dead sheet/macro source (unchanged copy).

### Added
- **Free-form individual-stock symbol entry.** Selecting **India Stocks** /
  **US Stocks** as the sidebar Asset Class now shows a symbol text box
  instead of a fixed drop-down. India symbols probe `SYMBOL.NS` (NSE) first,
  then `SYMBOL.BO` (BSE) — an explicit suffix skips the probe; US symbols are
  used as typed (`.`→`-`). A resolved symbol registers as a first-class
  target at runtime (`core.config.register_stock_target`, idempotent —
  replayed from `st.session_state["dynamic_stock_targets"]` on every rerun)
  with the same Aarambh predictor-exclusion policy, Nirnay-Swayam self mode,
  and per-`(target, lens)` calibration as every other target. New
  `data.universe.resolve_stock_symbol` (7-day disk cache for successful
  resolutions only — a not-found symbol is session-memoized but never
  disk-cached, so a transient yfinance outage can't brand it invalid for a
  week). The `STOCK_TARGETS` static seed registry is now empty (kept for any
  future pinned defaults); the 7 hard-coded names it used to list are
  superseded by free-form entry. New test suite
  `research/test_stock_targets.py` (4 groups: fetch extraction, column
  injection/alignment, symbol resolution probe order + caching, runtime
  registration idempotency).
- **Nirnay-Swayam (स्वयम् — "self")** — a self-referential Nirnay mode for
  targets with no constituent basket (individual stocks). Instead of
  cross-sectional breadth over a basket of related instruments, breadth is
  formulated on the **target's own OHLCV**: a deterministic 15-member
  ensemble of causal views spanning three diversity axes — timescale (MSF
  length 10/14/20/28/40), information set (macro-anchored MSF+MMR vs
  pure-price-action MSF-only), and mechanism (MSF's momentum/structure/flow
  components promoted to standalone voters). Each member runs through the
  UNCHANGED per-instrument pipeline (`engines.nirnay.run_full_analysis`) and
  the UNCHANGED aggregator (`aggregate_constituent_timeseries`), so nothing
  downstream (polarity, calendar reindex, cross-validator, calibration,
  precedent, UI) needed to change — only a new instrument-selection mode.
  New module `engines/nirnay_self.py`; mode resolution via
  `TARGET_ARCHETYPE == "self"` (`data.constituents.get_nirnay_mode`) —
  individual stocks register into this archetype via free-form symbol entry
  (see "Free-form individual-stock symbol entry" above). A leakage
  guard (`swayam_macro_columns`) drops the target's own macro column from the
  MMR driver pool — without it, MMR would silently "explain" the target with
  itself and zero its own deviation oscillator. An eigenvalue-based
  effective-member-count diagnostic is surfaced in the Nirnay tab to disclose
  that self-ensemble views are correlated by construction (unlike an
  independent-name basket). Purpose-preservation invariants (documented in
  `NIRNAY_SWAYAM_PLAN.md`): no forward-return forecasting inside Nirnay (so
  Convergence stays a genuine state-read-vs-forecast agreement), strict
  causality/no-repainting, and byte-identical output for every existing
  basket-mode target (the only `engines/nirnay.py` change — an optional MSF
  component mask — reduces to the pre-existing combine formula when unset).
  Gated on a new A/B efficacy study (`research/nirnay_swayam_study.py`,
  registered in `run_tuning.py` as `nirnay_swayam`) comparing self-ensemble
  vs basket-mode breadth IC on targets where both are runnable; the
  basket-empty → Swayam fallback (`NIRNAY_SWAYAM_FALLBACK`) ships `False`
  until that study's acceptance gates pass. New integrity tests:
  `research/test_nirnay_swayam.py` (schema parity, byte-identity, causality/
  no-repainting, leakage guard, volume degeneracy, determinism).

---

## [2.6.0] — 2026-07-13 — *Signal tables · hero decision synthesis · full system re-tune · universe expansion*

Ships the Obsidian-Quant data tables and 2-decimal hover across every plot, a
hero-card decision-synthesis layer that weighs all evidence rows (not just the
raw consensus), a chart-palette single source of truth, an accessibility lift on
the muted text tier, an instrument-universe expansion (11 macro predictors + 7
Nirnay basket members), and a full from-scratch re-tune of every engine/interp
constant against widened 10→3000 grids — with config now tracking the tuning
report's recommendation outputs literally. `ENSEMBLE_MODELS` kept at
`("ols","huber")` (the report's single-member "huber" pick is declined to
preserve the Model Spread indicator).

### Added
- **Obsidian-Quant signal tables everywhere (`render_data_table`).** Ported the
  Position-Guide table design from the sibling Pragyam app into a single reusable
  component in `ui/components.py` and wired it into **every** tabular view — the
  Data-tab dataset viewer, Convergence "Recent Divergences", the Nirnay
  constituent board, and the three Diagnostics tables (feature impact, signal
  performance, saved profiles) — replacing all six `st.dataframe` calls. Rounded
  glass card, uppercase amber-ruled sticky header, zebra rows with amber hover,
  right-aligned tabular numerics, and a bold Space-Grotesk label column. It
  renders via `components.html` (an iframe that can't see `theme.css` `:root`
  vars), so the Obsidian-Quant tokens are resolved and inlined; the component is
  generic (auto numeric detection, per-column precision, NaN em-dash, optional
  sign-colouring of signed columns like the Nirnay oscillators) and scrolls
  horizontally/vertically under a fixed height, so it is safe on both the 10-row
  divergence table and the full dataset (capped to the most recent 300 rows on
  screen; full set still exportable via CSV).
- **Hero card DECISION synthesis.** The hero card's top-line label was previously
  read straight off the raw normalized-consensus value (factory ±0.3/±0.5
  thresholds); MODEL, CALIBRATED, TREND, PRECEDENT, INTERNALS and RISK were
  display-only commentary that never changed the recommendation — a CALIBRATED
  conflict could say "stand aside" in small print under a headline still shouting
  BUY. `build_hero_verdict` now folds the trust tier and every evidence row into
  an explicit action tier (`_synthesize_action`): HIGH / MODERATE / LOW
  CONVICTION · STAND ASIDE · NO ACTION, with documented ordinal weights
  (calibrated conflict −2, coherent precedent divergence −2, engines split −2,
  trend contradiction −1, recent divergences −1, confirmations +1), a hard
  no-edge gate (validated Val IC ≤ 0 → stand aside regardless of soft evidence),
  and a cap at MODERATE when the edge is unvalidated. The headline itself remains
  the normalized consensus (reconciliation invariant with the Unified Signal plot
  and the TATTVA CONVICTION card) — the new DECISION line, rendered below the
  evidence with its itemised drivers, is what the card now recommends acting on.
  Pinned by a new decision-table check group in `research/test_hero_verdict.py`.

### Removed
- **Hero MODEL-row noise copy.** Dropped the `Calibrated <timestamp>.` suffix and
  the `(Val IC is measured on the calibrated variant — see CALIBRATED row.)`
  attribution note from the MODEL evidence row, along with the now-dead
  `profile_age` plumbing (`_trust_tier` → `build_hero_verdict` → `app.py`).

### Changed
- **Tuning suite grid depth ~doubled + full deep-grid re-run (2026-07-12).**
  All 11 studies' parameter grids densified: Aarambh REFIT 7→13 values,
  ENSEMBLE 9→12 baskets, MAX/MIN_TRAIN 9→16/15 values (dense 100–2000),
  PCA 8→14 (2–60), RIDGE_ALPHAS 5→8 grids; Nirnay 32→57 OFAT values; analog
  blend 12→22 / TOP_N 8→15 / recency 10→16 + pairwise feature drops + two new
  aggregation modes (equal mean, 20% trimmed mean); precedent sweeps +7/15/30d
  horizons; markers percentiles p50–p99. The aarambh study resumes its
  (lever,value,target,horizon)-keyed CSV cache, so only new grid values cost
  compute — with the explicit warning that changing the OFAT BASE requires
  `--fresh`. Suite re-run clean (11/11 exit 0, 273 min, zero ⚠LEAK rows):
  `research/reports/tuning_20260712_010302.txt`. Verdict: every engine lever's
  variation sits inside ±0.01–0.04 IC noise — the live config is confirmed
  optimal within resolution; no engine constant moved.
- **`UI_NIRNAY_AVG_THRESHOLD` 2.5 → 2.9.** The Row-3 (Nirnay Avg_Signal) marker
  tier re-anchored to the freshly measured p75 (2.88, n=12135 pooled) per the
  block's stated p90/p75 anchoring policy; 2.5 sat at ~p65 and colored ~35% of
  days as extreme. Rows 1–2 already matched their anchors exactly (0.39/0.26,
  50/20).
- **Config rationale notes refreshed from the clean deep-grid report.** The
  "VALUES PROVISIONAL — under active re-tuning" placeholders on the Aarambh
  window/ensemble blocks, the Nirnay knobs, and the marker thresholds were
  replaced with validated 2026-07-12 figures. The `SIGNAL_HORIZONS` comment no
  longer cites pre-purge leaked analog ICs (+20d 0.162 "peak") as justification —
  post-purge the analog is ≈0 at 1–5d and negative ≥7d; the 1–10d band is carried
  by the purged model forecast (+1d IC +0.069, 31/34 targets), and Positional 20d
  is documented as a turnover lens, not an edge claim.

### Added
- **Hero classification-threshold study (`research/hero_threshold_study.py`,
  suite key `hero_thresholds`).** The hero card's BUY/SELL/STRONG cut-points had
  never had a dedicated study — the markers study anchors the *plot guides*, not
  the *action classifier*. The new study pools the exact live constructions
  (causal consensus at 10d/20d; CrossValidator composite at 5d/10d) across 8
  targets on non-overlapping windows, sweeps 30 percentile-anchored
  (moderate, strong) pairs plus the current pair on forward-return tier
  separation with occupancy floors, and applies an explicit decision rule:
  adopt a sweep winner only if its separation is believable (|t|≳2 on both
  horizons), otherwise anchor at the p75/p90 occupancy convention. Wired into
  `run_tuning.py` (T5) with both threshold dicts in the tuned-config reference.
- **`DEFAULT_THRESHOLDS` (hero consensus classifier) re-anchored ±0.3/±0.5 →
  ±0.26/±0.39.** First run (reports/tuning_20260712_141326.txt): no threshold
  pair shows believable forward-return separation (max |t|≈0.9, spreads flip
  sign across horizons) → occupancy anchoring applies. The old hand-set pair sat
  at p82/p93 and disagreed with the Row-1 plot markers (0.26/0.39 = p75/p90 of
  the same distribution); the hero classifier, plot markers, and hero-history
  bands now share one extremeness vocabulary. `COMPOSITE_THRESHOLDS`
  (±0.11/±0.18) re-validated on 8 targets (p75/p90 = 0.107/0.174, matches
  within rounding) — PROVISIONAL tag removed, values unchanged.

- **Three-arm hero-headline comparison (`calibration_lift_study.py`, suite key
  `calibration_lift`).** Extended the calibrated-vs-raw lift study with a paired
  CONSENSUS arm (the hero's live headline object), all three scored on identical
  purged test blocks with the same non-overlapping sign-flipped Spearman, one
  engine fit per target (shared ts/nd memo). First run (48 paired windows,
  8 targets, `reports/calibration_lift_20260712.txt`): pooled IC consensus
  +0.039 vs raw +0.022 vs calibrated +0.022; cal−raw lift +0.000 ± 0.004 (the
  Optuna layer adds nothing out-of-sample); consensus > calibrated in 48% of
  windows, +0.017 ± 0.031. Verdict: the consensus-primary hero headline stands
  on evidence, not just architecture; the calibrated composite remains an
  evidence row. Registered in `run_tuning.py` (T5) so every re-run re-answers
  this.

- **Full tuning-coverage audit — every constant classified, three new studies
  (`research/TUNING_COVERAGE.md`).** Every tunable constant is now study-tuned,
  data-anchored, structural, or budget — none justified by assertion. New suite
  members: `ddm` (both drift-diffusion filter sets swept on a leak grid at
  constant gain — both shipped sets sit on the IC plateau, kept), `conv_weights`
  (17 unfitted dim-weight vectors — the whole grid within ±0.01 IC of the
  factory 0.30/0.25/0.25/0.20, kept as validated-insensitive), `ui_anchors`
  (pooled live distributions for every remaining tier constant), plus
  HUBER_EPSILON and LOOKBACK_WINDOWS levers in `aarambh_full`.

### Changed
- **Six tier families re-anchored to their measured distributions
  (`ui_anchors`, 2026-07-12).** The audit found several tier vocabularies
  unreachable or meaningless in practice:
  `CONVICTION_WEAK/MODERATE/STRONG` 20/40/60 → 9/17/27 (old STRONG = p100:
  printed on 0.5% of days); `UI_AGREEMENT_MODERATE/STRONG` 0.5/0.7 → 0.82/0.91
  (old STRONG = p50: half of all days "strong agreement");
  `CONV_*_BULLISH/BEARISH` label tiers ±10/30/60 → ±11/18/27 (old STRONG
  unreachable — max observed |score| ≈ 35; new values = COMPOSITE_THRESHOLDS×100);
  `UI_NIRNAY_BULLISH/BEARISH` ±2 → ±2.9 (p75, unified with
  UI_NIRNAY_AVG_THRESHOLD); `UI_MODEL_SPREAD_HIGH` 50 → 35 bps (p90 under the
  LIVE ols+huber basket). Validated-and-kept: NIRNAY_OVERSOLD/OVERBOUGHT (±5 =
  p81), UI_BREADTH_HIGH (≈p96 alert), both DDM sets, CONV_WEIGHT_*.

### Changed
- **Config now tracks the tuning report's recommendation outputs literally
  (policy change, per user directive).** The latest from-scratch report's
  explicit RECOMMENDED/best/anchor lines were applied as-is — no sub-SE
  judgment holds: Aarambh `MIN/MAX_TRAIN` 750/1000 → **150/350**,
  `REFIT_INTERVAL` 7 → **63**, `ENSEMBLE_MODELS` → **("huber",)**,
  `RIDGE_ALPHAS` → high(1..1k), `HUBER_EPSILON` 1.35 → **1.1**,
  `LOOKBACK_WINDOWS` → **(3,5,10)** (breadth now quantized in 33% steps),
  app.py PCA literal 20 → **2**; Nirnay `ROC_LEN` 14 → **2**,
  `REGIME_SENSITIVITY` 1.5 → **6.0**, `BASE_WEIGHT` 0.6 → **0.0** (fixed half
  of the blend goes fully to MMR), `MMR_NUM_VARS` 5 → **4**, and `MSF_LENGTH`
  20 → **18** (universe-share-weighted winner across the commodity + equity
  result tables; the commodity-slice winner 10 is universe-weighted WORSE than
  20); DDM engine filter → **leak 0.65/drift 1.219**, consensus filter →
  **leak 0.15/drift 0.18** (lens dict co-updated at the 1.2× gain invariant);
  `CONV_WEIGHT_*` → **0.50/0.20/0.20/0.10**; consensus `DEFAULT_THRESHOLDS`
  strong → **±0.41**, `COMPOSITE_THRESHOLDS` strong → **±0.16** (per
  hero_thresholds' printed occupancy anchors; conviction-model tiers derive
  automatically). Markers/UI tiers/CONV label tiers unchanged (their studies
  measured current values on-anchor). Operational notes: with a single-member
  ensemble the ModelSpread tile loses its cross-member meaning if the engine
  fits only huber, and several adopted values sit on noise-level margins by
  the reports' own spreads — the next re-run may legitimately move them again.

### Docs
- **Config comment hygiene — measurement snapshots removed.** `core/config.py`
  (and the factory-threshold block in `convergence/normalization.py`) carried
  run-dated tuning snapshots (ICs, percentiles, correlation values, report
  filenames) that go stale with every re-run. All tuned/anchored constants now
  follow one convention, stated once at the top of the config: comments carry
  the constant's ROLE, its validating study key, and any hard GUARD that must
  survive a re-tune (cross-universe MSF rule, F1 threshold-distribution pairing,
  F3 constant-gain DDM sweeps, same-barrel Brent exclusions, live-basket
  ModelSpread anchoring, USD/INR rejected-alternative). Measurements, dates and
  report paths live in `research/TUNING_COVERAGE.md` and this CHANGELOG. No
  constant values changed — verified by assertion and both regression suites.

### Added
- **Instrument-universe audit → 11 macro predictors + 7 basket members
  (2026-07-13).** Audited GLOBAL_MACRO_MAP / MACRO_SYMBOLS_YF for factor-space
  coverage and every Nirnay commodity/FX basket for cohesion; every addition was
  verified fetchable on yfinance (5y) and, for basket members, co-directional
  with its target. Macro spine: EM FX legs `USD/MXN·BRL·ZAR` (LatAm/Africa were
  absent) + `USD/THB·TWD·MYR` (used in the USD/INR basket but missing from the
  spine), ag depth `Cocoa`/`Soybean Oil` (edible-oil import complex), refined
  products `RBOB Gasoline`/`Heating Oil` (added to the Brent target's exclusion
  list — same-barrel logic as WTI), and `^MOVE` bond volatility. Baskets: Copper
  +FM.TO/+LUN.TO (r +0.49/+0.52 — the largest missing pure-plays), Silver
  +AYA.TO/+USAS (r +0.53/+0.49; scarcity is structural, GATO/SILV delisted via
  M&A), Brent +SU/+CNQ (r +0.56/+0.60; refiner exclusion now documented —
  crack-spread businesses are not co-directional), Cotton +ZW=F (completes the
  acreage-competition triangle). USD/INR and Jeera baskets validated as-is
  (both already data-curated). New symbols enter the predictor pool on the next
  data refresh; the tuning suite should be re-run after that refresh, not before.

### Changed
- **Full tuning suite re-run FROM SCRATCH — zero config changes warranted
  (2026-07-13, `reports/tuning_20260713_004005.txt`).** Wiped the Aarambh result
  cache and ran all 16 studies on the widened grids (~12.5h; aarambh_full alone
  ~8.4h with no cache to resume). Every study reproduced its prior verdict and no
  constant moved: Aarambh window/refit/PCA/huber/ridge/lookback all noise-level
  (the widened 10→3000 window sweep confirms saturation past ~625 and the same
  sub-SE short-window hump, not adopted; the new 10-row window correctly trips the
  ⚠LEAK guard and is excluded); Nirnay MSF=20 holds on the cross-universe equity
  check (commodity winner MSF=10 stays worse on the 27-index majority); both DDM
  sets sit on their plateaus; SIGNAL_HORIZONS unchanged (analog ≈0 standalone, the
  purged model carries 1–10d); analog/blend/TOP_N/recency all noise; markers
  anchors byte-match the shipped p75/p90 (consensus ±0.26/±0.39, ConvictionRaw
  ±20/±50, Nirnay ±2.9); hero thresholds find no separation (occupancy-anchored,
  unchanged); calibration_lift reconfirms consensus (+0.039) ≥ calibrated (+0.023)
  with cal−raw lift −0.001; conv_weights flat; every ui_anchors tier matches its
  occupancy target. The recompute also validated the cache was never stale (≥100-row
  Aarambh rows byte-match). Config comments updated with the from-scratch provenance.

### Changed
- **Tuning grids widened again (depth pass 2, 2026-07-13).** Every study's test
  grid was expanded to span from near-degenerate to well past the current optima
  so the full response curve is visible: Aarambh windows now sweep **10 → 3000**
  (MIN capped at 2000 by the 9-yr sample; MAX ≥ sample saturates and is kept to
  confirm the plateau), REFIT 1–63, PCA 2–150, HUBER_EPSILON 1.0–4.0, plus two
  wider ridge grids and two denser lookback sets; Nirnay knobs densified (e.g.
  MSF 3–100, BASE_WEIGHT in 0.05 steps); analog TOP_N 1–150 and recency 15–3000d;
  both precedent horizon sweeps get a fine 1–25d band out to 120–180d;
  `conv_weights` 17 → 31 vectors (every simplex face); `ddm` leaks 0.01–0.80;
  `hero_thresholds` 30 → 96 percentile pairs; markers/ui_anchors percentiles down
  to p25/up to p99.5. The Aarambh resumable cache means only ~33 new configs
  (~2h) recompute; `hero_threshold`'s quantile set is now derived from its P_MOD/
  P_STR grids so a widened grid can't reference a missing key. Suite ETAs updated.
- **Chart palette centralized to a single source of truth (zero pixel change).**
  Design-system audit found the app shipped *two* palettes for the same semantic
  colors — the Plotly charts (`config.COLOR_*` + inline `rgba()`) used the
  brighter Tailwind-400 family while the CSS surfaces used a -500/custom family
  (only amber-gold was shared). Introduced `core.config._PALETTE_RGB` + an
  `rgba(name, alpha)` helper as the one definition for the chart palette, and
  migrated the 70 scattered inline `rgba(r,g,b,a)` literals across the four chart
  tabs to it. **Values are byte-identical** — this is centralization, not a
  recolor, so a future palette reconciliation is now a one-line-per-color edit.
  The chart↔CSS hue divergence is documented at `_PALETTE_RGB` for a later,
  deliberate decision.
- **Muted text tier lifted to clear the accessibility floor.** `--ink-tertiary`
  `#4B5563` (2.55:1 on `--bg-base` — below the WCAG 3:1 UI-contrast minimum, and
  it drives table headers, section subtitles, and chart annotations) → `#5B6675`
  (3.31:1). Still clearly the de-emphasized tier (secondary is 7.5:1); the
  hardcoded `.kv-table` header color now tracks the token instead of duplicating
  it.

### Fixed
- **False `COLOR_PURPLE` comment.** It claimed "matches CSS `--violet`" while the
  two differ by Δ47 (`#A78BFA` vs `#8B5CF6`); comment corrected as part of the
  palette centralization.
- **Hover values across every plot now clip to 2 decimals.** Plotly silently
  ignores a d3 number format inside a hovertemplate (`%{y:.2f}`) — and the axis
  `hoverformat` — under `hovermode="x unified"`, so hover boxes leaked full float
  precision (e.g. `Consensus (50/50): -0.3687992004699925`). Fixed centrally in
  `ui/theme.apply_default_hover`, called from `style_axes` (which every chart
  invokes right before `st.plotly_chart`): each visible trace's y-values are
  pre-formatted to strings in Python and inserted via `%{customdata[0]}`, which
  has no client-side format to ignore. Preserves `hoverinfo="skip"` fills,
  intentional `%{x…}` templates (the precedent Z-vs-forward scatter), custom
  `%{customdata}` labels (the fair-value "Implied target"), and marker `text`
  labels (the hero "S. Buy"/"Hold"); idempotent across multi-row subplots.
- **conviction_model binned the smoothed COMPOSITE with the ENGINE's tiers
  (F1 pairing violation).** `UnifiedConvictionModel._classify_signal` used
  CONVICTION_MODERATE/STRONG (anchored on ConvictionBounded) to bin the
  DDM-filtered convergence score — on that distribution the old 40/60 sat at
  ~p98/p100, so the TATTVA CONVICTION card read NEUTRAL ~96% of days and never
  printed STRONG. It now bins on the composite's own anchored set
  (COMPOSITE_THRESHOLDS × 100 → ±11/±18, WEAK at measured p50 ≈ 6).
- **CI band-width tier removed (measured degenerate).** The DDM's mean-reverting
  variance pins band width to 40.2–42.5 (p1–p99), so UI_BAND_NARROW/WIDE (30/60)
  could never fire — the interpretation-card sentence permanently read "Band
  moderate — some uncertainty". The sentence and both constants are deleted
  (a percentile-vs-history replacement would be a new unvalidated indicator —
  the class this audit exists to eliminate); the CI band itself remains drawn
  on the conviction chart, and ui_anchors keeps an informational distribution
  row so a future regime change in band width would still be visible.
- **Stale "current" markers in three studies.** `confirm_max_sweep.py` hardcoded
  `MIN=750` and flagged `←current` at MAX=750 (live: MAX=1000) — now reads
  `core.config` live; `markers_study.py` printed hardcoded current markers
  (0.5/0.25, 40/20, 2/2) instead of the live `UI_*` constants; `analog_confirm.py`
  labelled the live maha-only blend as ".55/.35/.10". All three now self-report
  from live config.

---

## [2.5.0] — 2026-07-04 — *Audit hardening · hero verdict rebuild · UI/UX polish*

Resolves an end-to-end statistical/correctness/infra/docs audit spanning the
walk-forward engine, the Intelligence calibration, the Precedent analog matcher,
regime detection, and the data/cache layer; rebuilds the hero convergence card
from a pure, unit-tested verdict function; and completes an institutional-grade
UI/UX polish pass (grid rhythm, motion, focus/a11y) within the existing design
language.

### Fixed
- **Warm-up look-ahead in the walk-forward signal stack.** The first
  `MIN_TRAIN_SIZE` rows of `predictions` were filled with an expanding mean of
  `y[:t]` — in `forward_signal` mode `y` is the h-day FORWARD label, so that mean
  drew on labels overlapping the forecast window it was standing in for. Those
  rows fed the Intelligence calibration frame, the analog matcher's `NetBreadth`
  feature, and several research sweeps. `predictions[:MIN_TRAIN_SIZE]` (and the
  breadth/conviction columns derived from it) are now left genuinely NaN/missing;
  every consumer (calibration loop, analog feature pool, DDM seed, pivot/divergence
  detection) now explicitly excludes or gracefully handles that region instead of
  reading a fabricated "neutral" reading from it.
- **Forward-change table and divergence detection used a corrupted pseudo-price.**
  `_compute_forward_changes`/`_compute_divergences` reconstructed a "price" via
  `cumsum`/`exp(cumsum)` of `y`, which in `forward_signal` mode is the h-day
  FORWARD return — summing it double-counts each daily return up to h times,
  inflating `FwdChg_*` (and the Diagnostics "Signal Performance" hit-rates/t-stats
  built on it) by roughly h×. `FairValueEngine.fit` now accepts an optional
  `price=` series (the app passes the real target price) and uses it for both.
- **AR(1) bias correction had the wrong sign.** The OU/half-life estimator's
  finite-sample correction subtracted `(1+3a)/n` from the OLS AR(1) coefficient;
  the correction is additive (Kendall 1954; Orcutt & Winokur 1969) — subtracting
  doubled the downward bias instead of removing it. Also corrected the citation:
  this is not Andrews (1993), which is a different (quantile-table-based)
  estimator.
- **Val IC / walk-forward IC were scored on overlapping daily forward returns.**
  Adjacent h-day forward-return observations share up to h-1 days, so a
  daily-sampled IC's effective sample size is ~n/h, not n — overstating precision
  by ~√h. The *reported* Val IC and each walk-forward-IC window are now scored
  non-overlapping (stride = the shortest hold horizon); the Optuna objective
  itself is unchanged (still scores the full overlapping frame for a smoother
  search surface). Hero/Aarambh-tab trust-chip thresholds recalibrated to the
  non-overlapping scale.
- **Intelligence calibration ran (and persisted a profile) on a degenerate
  all-constant convergence signal** when a target's Nirnay basket had little/no
  date overlap with Aarambh — every date got the same neutral default, so
  `convergence_score` was constant and the "calibrated" profile was an arbitrary
  fit to noise. Calibration (and the walk-forward IC) now skip when overlap is
  below a small floor.
- **Analog/precedent "N analogs" could be 1-3 historical episodes counted as N.**
  `find_similar_periods` picked the top-N by raw similarity with no exclusion
  window, so adjacent days from the same episode (near-identical rolling-window
  state) dominated the returned set — inflating the apparent independence of
  `summarize_forward`'s median/positive_pct. Now enforces a Theiler exclusion
  window (Theiler 1986) between accepted analogs; propagated to the research
  analog walkers too.
- **Precedent backtest verdict used a bare `|ρ| > 0.3` cutoff with no
  sample-size awareness** — on the ~20-30-point non-overlapping test split this
  is common under pure noise. Now gated on the Spearman p-value (`p < 0.10`).
- **"Ledoit-Wolf" shrinkage formula was mis-transcribed** (numerator/denominator
  terms swapped relative to the OAS closed form it was meant to implement),
  under-shrinking exactly where shrinkage matters most (near-isotropic state
  covariance). Corrected to match `sklearn.covariance.OAS` exactly.
- **Online HMM regime detector had no state-ordering constraint** — a long
  one-sided regime could drift the Bull emission mean below the Bear mean (label
  switching), after which `HMM_Bull`/`HMM_Bear` silently swapped meaning. Both
  the Numba kernel and the Python class now enforce Bull > Neutral > Bear after
  every emission-parameter update.
- **DFA Hurst exponent used a narrow, linearly-spaced scale range**
  (`min_scale = max(4, n/10)`), giving a noisy slope fit at typical `n`. Now
  `min_scale=8` with `max_scale=n//4`, log-spaced (`np.geomspace`) per standard
  DFA practice — cuts RMSE roughly 4x in simulation at H=0.5.
- **`_process_wf_chunk`'s causal break-point search used unpurged data** near the
  forecast boundary in `forward_signal` mode. Now excludes the last `purge` rows,
  matching the purge already applied to the ensemble's training rows.
- **NSE constituent-list fetch disabled TLS verification** (`verify=False`) with
  no corresponding need — removed; both archive hosts present valid certificate
  chains.
- **Snapshot-backfilled macro columns had no staleness ceiling** — a rate-limited
  ticker was silently refilled from whatever prior snapshot had it, however old.
  Now dropped instead of filled past a staleness threshold, and columns that
  are filled are surfaced in-app (previously console-only).
- **"Refresh Data" didn't clear the convergence tab's per-config normalization
  cache** (`conv_norm_causal::*` — the cleanup still targeted an old
  `conv_norm_params` prefix from before a rename), and that cache key didn't
  account for an intraday last-bar update. Cleanup now targets the live prefix;
  the key folds in row count + latest raw values.
- **Force-refresh window was a single process-global deadline** — on a
  multi-session Streamlit deploy, one user's "Refresh Data" forced every
  concurrent session's next fetch to bypass cache too. Now scoped per session.
- **`lead_lag_indicator`'s AARAMBH_LEADS/NIRNAY_LEADS comparison was degenerate**
  — it compared `abs(sign)` values (always 0 or 1) with a 1.5x margin, which can
  only ever resolve when one side's *direction* is exactly zero, never from a
  genuine magnitude dominance. Now compares the actual normalized magnitudes.
- **A blanket `RuntimeWarning` suppression hid every numeric warning
  process-wide**, not just the one legitimate source it was meant to cover
  (`nanmean`'s "empty slice" on the engine's own warm-up rows). That source is
  now scoped locally at its call site; the global filter is removed. Removing
  it surfaced a second, genuine warning it had been masking (next item).
- **MMR driver selection could be hijacked by a constant/pegged macro
  column.** `rolling().corr()` emits `±inf` (not NaN) on near-zero-variance
  windows — routine at 200+ macro columns (price-pegged ETFs, forward-filled
  holiday runs). `+inf` passed the old `~np.isnan` validity mask and always
  sorted last in the top-N driver selection, so a constant, information-free
  column could permanently occupy a "top driver" slot and its downstream
  `inf/inf` produced the `RuntimeWarning: invalid value encountered in scalar
  divide` at `engines/nirnay.py`'s MMR row loop. Correlations are now
  sanitized (non-finite → NaN, clipped to `[-1, 1]`) at the source, the row
  validity mask uses `np.isfinite`, and the division guard rejects a
  non-finite denominator.
- **MMR "top driver" list emitted integer column positions as the driver
  name**, and reported `|r|` instead of the signed correlation (an inversely
  related driver showed as positively correlated). Both corrected — positions
  now map back to the macro ticker name, and the signed last-bar correlation
  is reported.
- **Analog cards' "Extension (Z)" always read `+0.00`.** `AvgZ` was dropped
  from the analog *matching* feature set in the 2.2 re-tune but the Precedent
  tab's cards still read it from the per-analog dict, which never carried it
  — every card's tier badge/color was keyed off a permanent default. `AvgZ`
  is now carried as a display-only field (not matched on).
- **Analog candidate pool included the engine's own warm-up rows**, whose
  `NetBreadth` is genuinely missing (not neutral) — matching against a
  median-filled fabrication is not a real state match. The pool now excludes
  those rows; the Theiler exclusion gap is measured on the original temporal
  row position (not the post-filter array offset) so it still means "N
  trading days apart" after filtering.
- **`r2_vs_rw`, in forward-return mode, benchmarked against the wrong null.**
  It compared the forecast to "yesterday's realized forward return" as the
  naive baseline — for a *return* forecast the martingale null is zero, not
  the previous label; scored against the previous-label baseline, a
  skill-less (always-zero) forecaster registered `r2_vs_rw ≈ +0.5` on pure
  noise (measured by simulation). Forward mode now benchmarks against the
  zero forecast; level/residual modes are unchanged (last-value RW baseline
  is the correct null there).
- **Regime-distribution stats (`get_regime_stats`) counted the engine's
  warm-up rows** as `NEUTRAL`, diluting the Aarambh tab's "% of history
  classified oversold/overbought" by roughly the warm-up's share of history.
  Now excludes rows with no genuine forecast; the tab's percentage
  denominator was updated to match.
- **The `Actual` display column showed a literal `0.0000`** for the last
  `FWD_HORIZON` rows — those rows' forward-return label doesn't exist yet and
  was zero-filled only so the regression wouldn't choke on it, but the same
  zero-filled array was reused for display. Now masked to NaN for display.
- **DDM warm-up seeding had a look-ahead.** The drift-diffusion filter's
  initial state, when its own leading input is NaN (the engine's warm-up
  region), was seeded from the first *finite* observation — for a series
  whose leading segment is NaN that value can be hundreds of rows in the
  future. Now seeds a neutral 0.0 in that case, matching the filter's own
  per-step NaN handling.
- **Phase-3 terminal log printed hardcoded MSF/ROC/regime-sensitivity/
  base-weight literals** instead of the `core/config.py` constants actually
  passed to the engine — the console would silently disagree with a tuned
  config. Now reads the same `NIRNAY_*` constants the engine call uses; two
  previously-unlogged knobs (MMR top-N, oversold/overbought thresholds) are
  now printed too.
- **The Intelligence-calibration overlap gate decided *after* the "First-Pass
  Conviction Model" console/progress label was already chosen** — a
  low-overlap run that the gate correctly skipped still announced a "first
  pass" that would never have a second. The gate (unchanged logic) now runs
  immediately after the convergence-scoring summary, before any pass label
  is chosen.
- **Two distinct late-pipeline stages ("Detecting Divergences", "Walk-Forward
  Validation") both posted 93% on the progress bar**, reading as a stall.
  Re-sequenced the tail: 93 → 94 → 95 → 96 → 100, one number per stage.
- **`theme.css` could crash the app on startup on non-UTF-8-locale Windows
  systems.** `Path.read_text()` with no explicit encoding falls back to the
  OS locale (commonly cp1252 on Windows), which cannot decode the
  stylesheet's embedded Devanagari string — `UnicodeDecodeError` before
  anything renders. Now reads with `encoding="utf-8"` explicitly.
- **The app required Streamlit ≥1.42 but declared `>=1.30.0`.** `width=`
  on `st.button`/`st.plotly_chart`/`st.dataframe` was introduced in 1.42; on
  the declared minimum the app crashed at first render
  (`TypeError: unexpected keyword 'width'`, reproduced on 1.37.1). Pin raised.

### Added
- **Hero verdict rebuilt as a pure function.** `ui.components.build_hero_verdict`
  now holds 100% of the hero card's interpretation logic — headline-object
  resolution (calibrated model → normalized consensus → Aarambh-only), signal-
  label normalization, trust tiering, agreement tiering, and the precedent
  evidence row — as a side-effect-free function returning a plain dict,
  unit-tested independently of Streamlit. `render_hero_card` renders that
  verdict as a structured, tagged evidence list (MODEL / PRECEDENT /
  INTERNALS / RISK, each confirm/conflict/neutral/info) instead of a single
  run-on interpretation paragraph. The precedent evidence row is gated on a
  minimum of 5 *distinct* (post-Theiler) analogs before claiming agreement or
  divergence — below that it reports "thin sample, not probative" instead of
  a base rate built on 1-2 repeated episodes.

### Changed
- Non-overlapping Val IC changes the hero/Aarambh-tab trust-chip thresholds
  (previously 0.02/0.05, now 0.10/0.20) — same qualitative tiers, recalibrated
  to the less-inflated scale.
- `_RESULTS_CACHE_MAX` (session result cache) raised 3 → 6; the universe has
  grown well past "3 commodities".
- Aarambh-tab and Diagnostics-tab copy is now mode-aware: forward-return
  forecast mode no longer describes itself with relative-value language
  ("cheap/expensive valuation") it doesn't mean, and the OOS R² / ADF / KPSS
  cards no longer grade a magnitude-R²-near-zero forecast as if it were a
  failing level-regression model.
- **UI/UX polish pass** (grid rhythm, motion, focus/a11y — no change to the
  Obsidian Quant Terminal palette, typography, or card anatomy):
  - Two silently-conflicting duplicate `@keyframes` (`pulse`, `shimmer`,
    each defined twice with different motion) resolved by scoping the
    earlier pair (`pulseDot`, `shimmerSkeleton`) to their actual consumers.
  - Every `transition: all` in `theme.css` (21 sites) replaced with explicit
    property lists — `all` was animating unintended properties and, at two
    sites where a later same-selector rule's `transition` silently won the
    whole property outright, had been masking which properties the earlier
    rule's hover state actually needed.
  - The metric-card entrance stagger (`.metric-card:nth-child(N)`) never
    matched in practice — a metric card is always its own Streamlit column's
    only child, so it was permanently `nth-child(1)`. Replaced with a stagger
    keyed off the column's position in the row.
  - Metric-tooltip: dead duplicate `white-space` declaration removed;
    last-column tooltips in a row no longer clip past the viewport edge.
  - Sidebar "CONFIGURE" hint's `onclick` handler removed — Streamlit
    sanitizes inline handlers in markdown HTML, so it never fired; the
    element is now honestly styled as the non-interactive pointer it is.
  - `.stPlotlyChart`'s bottom margin no longer double-stacks with
    `.section-gap` when a chart is the last element before a section
    boundary (was 48px there vs. 32px everywhere else).
  - Content width capped at 1720px on ultra-wide displays (was unbounded
    98%); no visible change ≤1720px.
  - `tabular-nums` applied to the remaining un-covered numeric readouts
    (metric-card values, spec rows, hero score) so ticking values don't
    jitter their container width.
  - `:focus-visible` rings added for buttons/tabs (previously no visible
    keyboard focus indicator anywhere in the app).
  - Mobile: removed a rule that force-clamped every chart to 300px height
    (was crushing the 680px 3-row Unified Signal stack); tab bar now scrolls
    horizontally instead of wrapping; interactive touch targets raised to
    the ≥44px WCAG 2.5.8 floor.
  - z-index stacking order documented inline (-1 decorative glows / 0 ambient
    textures / 1 card content / 10 sticky headers / 100 tooltips / 999 fixed
    hint).

### Removed
- Dead UI components with zero call sites: `render_collapsible_section(_close)`,
  `render_conviction_signal`, `render_signal_card`, `render_system_card`,
  `render_kv_table`, `get_signal_badge`, `render_chart_skeleton`,
  `render_export_button_row`; the theme toggle and keyboard-shortcuts hint
  (rendered inside 0-height component iframes whose scripts targeted the
  iframe's own document, not the app's — inert, and the light-mode CSS they
  gated had accordingly never rendered); the unused `MathUtils` namespace class;
  the `rendered_tabs` session-state set (written every run, never read, under a
  comment claiming lazy loading Streamlit doesn't actually do); dead
  `regime_weak_bull`/`regime_weak_bear` fields (always hardcoded 0, never read).

### Docs
- Corrected "conformal prediction" → "rolling robust quantile z-scores"
  throughout (the module never had a conformal-prediction coverage guarantee)
  and "Andrews (1993)" → "Kendall (1954) / Orcutt & Winokur (1969)" for the
  AR(1) bias correction. DDM "confidence bands" relabeled "uncertainty bands"
  (heuristic width, not a calibrated statistical interval). Diagnostics'
  "Covariance Shrinkage"/"Regime Persistence" cards (which displayed HMM/GARCH
  initial-prior constants mislabeled as measured telemetry) removed rather than
  left misleading. Stale "IC vs forward PE" copy (pre-2.0.0 target) corrected to
  "forward return".

---

## [2.4.0] — 2026-06-23 — *Data-pipeline recovery · forward price projection · UI fidelity, motion & logging*

Restores end-to-end runnability after the leakage hardening (removing a look-ahead
`bfill` had a latent consequence that collapsed datasets), gets **every** asset class
across the walk-forward floor, turns the Aarambh price panel into a genuine forecast,
and runs a full **fidelity pass** so the UI describes the system exactly as it behaves.
Backward compatible — no config or data-format changes.

### Fixed
- **Total dataset collapse to a single row ("Need 1500+ data points").** Removing the
  look-ahead `.bfill()` from the predictor fill (a correctness fix) left near-empty
  columns all-NaN; a target retained for selection but returned ~empty by yfinance
  (e.g. `^CNXSC` / Nifty Smallcap 100) leaked into the predictor set, and
  `dropna(subset=all features)` then wiped every row. Added a **per-feature history
  guard**: after the causal `ffill`, any predictor still NaN within the most recent
  `MIN_DATA_POINTS` target-session rows is dropped (it can't support the walk-forward) —
  without ever re-introducing `bfill`. The window now settles on real data above the floor.
- **India indices and the ETF universe failed the 1500-row floor while US/commodity
  targets passed.** The history guard and `dropna` were measured on the US-weekday spine,
  but the walk-forward runs on the target's exchange sessions — NSE's heavier holiday
  calendar turned ~1582 weekdays into only ~1496 sessions. The Phase-3 `session_mask`
  restriction now runs **first**, so all row-filtering happens in target-session space;
  the guard then drops predictors too young for *that* calendar (e.g. SGOV vs an NSE
  target), extending the usable window back (Nifty 50: 1496 → 1598 sessions).
- **`AttributeError: 'int' object has no attribute 'date'` while building the result
  cache key.** The date-range fingerprint called `.date()` on the frame index, which is a
  `RangeIndex` (integers) after load. It now derives the range from the `DATE` column,
  with a row-count surrogate fallback when no date column is present.
- **Dead macro ticker.** `BUNL.L` (delisted) → `IBGL.L` (iShares € Govt Bond 15–30yr,
  the renamed ISIN-equivalent) — restores the Germany-Bunds/long predictor (history to 2008).
- **CUSUM change-point self-reference (look-ahead).** Both the Numba kernel
  (`analytics/regime.py`) and the Python `CUSUMDetector` included the current observation
  in the running mean/σ used to z-score that same observation. The window now excludes the
  current point.
- **Nirnay MMR warm-up leak.** The per-driver `x_std` warm-up fill used the full-series
  std (`fillna(x.std())`) — a look-ahead; replaced with a neutral `1.0`.
- **Convergence magnitude dimension saturated.** A spurious `×10` on the Nirnay oscillator
  magnitude in `CrossSystemValidator` pinned the magnitude-alignment score at its ceiling;
  removed.
- **OU σ under-estimated near a unit root.** The `a > 0.98` branch dropped the `1/(1−a²)`
  factor; unified to a single formula across all `a`.
- **Convergence tab crash guard.** `None` values in the conviction series are coerced to
  `np.nan` before `np.clip` (previously a `TypeError`).
- **Convergence regime-key naming.** `regime_bull`/`regime_bear` → `regime_bull_pct`/
  `regime_bear_pct` on both writer (`app.py`) and reader (`cross_validator.py`), so the
  percentage scale is explicit.

### Added
- **Forward expected-price projection (Aarambh).** The Price & Forecast panel turns the
  latest expected forward return into a price path — an implied target *h* days out with
  an OOS-RMSE uncertainty cone, anchored at the last close (emerald = bullish, rose =
  bearish). The section is now a genuine forecast, not a history of past leans.
- **Full per-constituent regime stack surfaced (Nirnay).** The engine runs
  Kalman→GARCH→HMM→CUSUM but only HMM reached the UI. The constituent drill-down now also
  shows `Vol_Regime` (GARCH), `Change_Point` (CUSUM) and `Confidence` — making the
  advertised "HMM · GARCH · CUSUM" true at the tab level.
- **Continuous progress bar + data-prep telemetry.** A single main-area progress bar now
  drives the whole run from the first click (fetch → data spine → engines → convergence),
  replacing the sidebar spinners. A "DATA PREPARATION" terminal trace logs the row
  evolution (fetched → session spine → features dropped → final), and every early-exit now
  prints a specific failure reason instead of a silent "Need 1500+".

### Changed
- **Landing/tab copy corrected to the actual system.** Aarambh ensemble shown as
  **PCA-OLS + Huber** (the default; Ridge/ENet/WLS are off); the Nirnay card spec fixed to
  MSF+MMR · Oversold/Overbought % · HMM·GARCH·CUSUM (the OU-90d projection and DFA Hurst it
  had listed are *Aarambh* features); Convergence card now "Fusion: Aarambh + Nirnay".
  Tagline broadened to **Cross-Asset**; generic "commodity" copy → "target" across tabs.
- **Aarambh breadth cards** now read "fraction of **lookback windows**" (not "models" —
  breadth is across windows); the **Nirnay HMM** header is clarified as the basket-average
  of per-constituent states; the **Avg Unified Signal** card's color thresholds align to
  ±2 (matching its label and chart).
- **Unified control-hint typography.** A single `.control-hint` style + `render_control_hint`
  helper replaces ad-hoc `st.caption` sidebar hints, so the sidebar/tab fine-print is one
  coherent tier; a subtle "working" sheen was added to the progress fill.

### Docs
- README: version, and the Aarambh-tab description now notes the forward price projection.
- Refreshed the `_render_fair_value_chart` docstring to describe the new projection.

---

## [2.3.0] — 2026-06-22 — *Per-exchange calendars · global macro universe · leakage & freshness hardening*

Takes data freshness from heuristic to calendar-exact: holiday-aware **per-exchange
trading calendars** now drive the "days-behind" notices, the partial-session gate, and
the per-target model spine. Adds a **preflight data check** to the tuning orchestrator,
and resolves a round of **leakage / data-integrity issues** surfaced by auditing a newly
expanded *global* macro universe (European/Asian/AU indices + bonds). Backward
compatible — `exchange_calendars` is an OPTIONAL dependency that degrades to the prior
Mon–Fri behaviour when absent, so a lib-less deploy is byte-identical to 2.2.0.

### Added
- **Per-exchange trading calendars — holiday-aware data freshness (Phase 1).** New
  `data/calendars.py` resolves each target ticker to its exchange and counts "trading
  days behind" on that exchange's actual session calendar via the `exchange_calendars`
  library. This retires the ~1-day over-count the old Mon–Fri `busday_count` produced
  across market holidays (Diwali, Thanksgiving, Juneteenth, 15 Aug…) — the freshness
  notices no longer flash a premature "behind" across a closed session. Wired into both
  the dataset and per-target freshness notices in `app.py`.
  - **Graceful, optional dependency.** The import is guarded: if `exchange_calendars`
    is absent (or a calendar can't be built / a date is out of bounds), every count
    degrades to the *exact* legacy `busday_count` — never broken, never worse than
    before, only better when the lib is present. Added to `requirements.txt`.
- **Exchange-aware partial-session gate (Phase 2).** The "partial latest session"
  warning previously counted *every* numeric column equally, so a one-region holiday
  (e.g. US Thanksgiving) made the whole row look half-stale and could trip a false
  warning. It now (via `is_session`) judges only the columns whose exchange was actually
  OPEN on the latest date — a closed market's forward-filled value is legitimate, not
  stale. Degrades to the prior all-column weekday check without the lib.
- **Target-exchange session spine (Phase 3).** The fetched matrix is a Mon–Fri spine
  (FX trades every weekday), so each target carried a forward-filled fake "no-change"
  bar on its own market holidays (~1% CME, ~4% US equity, ~6% NSE; 0% FX). The
  per-target model frame is now restricted to the target exchange's real sessions
  (`session_mask`), so the walk-forward trains on genuine bars and the forward-return
  horizon counts true target trading days. Nirnay/Convergence already reindex onto the
  target's dates, so they stay aligned. No-op for FX and under the weekday fallback, and
  a `.any()` guard refuses to blank the frame if a ticker→calendar mapping misfires.
  - *Note:* the `research/` tuning scripts still build on the weekday spine; the 1–6%
    row delta is immaterial to the row-count hyperparameters (`MIN_TRAIN_SIZE` 750 ≈ 3y
    of sessions either way), so the validated configs carry over.
- **Tuning preflight — data sufficiency check (`research/run_tuning.py`).** Every study
  shares the same 9-year `fetch_commodity_dataset` pull, so a thin/rate-limited fetch
  would silently corrupt a multi-hour run. The orchestrator now warms that fetch ONCE
  and asserts it's deep/broad enough (`≥ MIN_DATA_POINTS` rows, `≥ 50` numeric columns,
  `≥ 60%` of targets present) before any tier runs — aborting with a clear rate-limit /
  "Refresh Data" hint instead. Flags: `--skip-preflight`, `--preflight-warn`.

### Fixed
- **Predictor→target leakage from the expanded universe.** Two targets could be
  "explained by themselves", contaminating the Aarambh fair-value residual the whole
  system trades:
  - `USD/INR` now excludes **every INR-leg cross** — `INR/USD` (its exact reciprocal,
    near-perfect collinearity) plus `AUD/NZD/CAD/CHF/CNY/SGD/HKD-INR` (each =
    `X/USD × USD/INR`). Computed from `MACRO_SYMBOLS_YF` so future INR crosses are
    covered automatically. (Previously only `EUR/GBP/JPY-INR`.)
  - `Copper` had **no** exclusion list (the only commodity target without one); now
    excludes `Base Metals (DBB)` (~⅓ copper). DBC/GSG are kept — only a few % copper.
- **Dead tickers silently dropped by the ≥20% coverage filter** removed from
  `GLOBAL_MACRO_MAP`: `^TPX` (TOPIX — yfinance returns nothing; `^N225` covers Japan)
  and `JGBL.L` (Japan Gov Bonds — ~13% coverage). They produced no column, just
  confusion; omitted with a note rather than feigned.
- **Exchange resolution wrong for the new global universe** (`data/calendars.py`). The
  `^`-index heuristic assumed US-or-India, so European/Asian indices resolved to the
  *Indian* calendar (`^GDAXI, ^FCHI, ^STOXX50E, ^FTSE, ^IBEX, ^AEX, ^SSMI, ^N225,
  ^KS11, ^KQ11`) and China/Australia to *US* (`000001.SS, 399001.SZ, VGB.AX`) — skewing
  the Phase-2 gate for those columns. Added a suffix→MIC table (`.DE→XETR, .SS→XSHG,
  .AX→XASX, .HK→XHKG, .T→XTKS, …`) and a foreign-index map; **unknown `^` symbols /
  unmapped suffixes now return the safe weekday fallback instead of a guessed calendar**,
  so a future foreign add can never again be silently mis-dated. Verified against real
  DE/JP/CN/UK closures in `research/test_calendars.py`.
- **Aarambh tab — conviction card vs DDM plot now agree (single source of truth).**
  The DDM-Filtered Conviction chart drew the *unbounded* `ConvictionScore` line/fills
  while its own confidence bands and the interpretation card used the *bounded* series
  (`ConvictionBounded`) — a three-way mismatch on a `[-100,100]` axis, visible at
  extreme conviction. The line/fills now read `ConvictionBounded`, so the plot's last
  point equals the card value and matches the bands and axis.
- **Data-freshness off-by-one across timezones.** "Trading days behind" anchored
  `today` to UTC while the data date is exchange-local, so a UTC-hosted deploy rolling
  past midnight over-counted a current bar as "1 day behind". Now anchored to the
  earlier of UTC and machine-local and clamped `≥ 0` (this is additionally subsumed by
  the per-exchange calendar count above).
- **Convergence — short-history degeneracy.** When the full Aarambh∩Nirnay overlap is
  tiny (new sheet target / freshly-listed constituents), the z-score σ collapsed to its
  `1e-10` floor and the normalized plot flat-lined at zero, misreading as a confident
  "neutral". A guard now suppresses the plot below 10 shared sessions with a calm
  "building convergence history" note; the metric cards still show the raw latest reads.

### Tested
- **Inverse-basket polarity path** (`engines.nirnay.apply_polarity`, `TARGET_POLARITY = -1`)
  execution-verified for the first time via `research/test_polarity.py` — full 27-column
  schema: pair swaps, sign negation, neutral-column preservation, no-op for `+1/0/None`,
  involution (double-flip = identity), breadth-% conservation. No live target sets `-1`
  yet, so the path previously shipped unexercised.
- **Per-exchange calendars** covered by `research/test_calendars.py`: ticker→exchange
  resolution (incl. the global universe + safe fallback), holiday-aware counts vs the
  naive mask, `is_session`/`session_mask` against real foreign closures, and the forced
  no-library path reproducing `busday_count` byte-for-byte.

---

## [2.2.0] — 2026-06-19 — *Signal Horizons · Precedent engine · leakage-free walk-forward*

Adds a two-lens forecast-horizon selector, a new **Precedent** analog-matching tab
(ported from Arthagati and validated across the full 33-target universe), and a
correctness fix that purges future-leakage from the Aarambh walk-forward. The two
horizons and the analog hold grid were chosen by computational study, not by hand.
Backward compatible — no data-format or cache-key breakage (the lens is a new cache
dimension; old profiles simply recalibrate).

### Added
- **"Refresh Data" control — force a live re-pull.** A sidebar button below Reset
  Analysis that force-fetches the whole universe live, then recomputes (Reset =
  re-run on cached data, fast; Refresh = re-fetch + re-run, slower). Implemented
  snapshot-preserving: `Cache.begin_force_refresh()` opens a window in which
  `Cache.get` misses (→ live fetch) **without deleting the disk snapshot**, so a
  failed forced refresh (rate-limit / circuit-open) degrades to last-good data, not
  to an empty app — the safety the naive "clear cache" lacks. Also fixed
  `all_caches()` to include the constituents cache (was missed). The data-freshness
  notices now point users to it. UI matches the existing sidebar button idiom (no
  new visual language).
- **`research/` suite + `run_tuning.py` orchestrator.** All the session's tuning &
  validation harnesses (Aarambh/Nirnay/analog sweeps, marker & hero studies — 11
  scripts) moved out of the repo root into `research/` (path-shimmed so each still
  runs standalone). A single `python3 research/run_tuning.py` re-runs the whole
  suite, tees one consolidated timestamped report to `research/reports/`, and prints
  a **current-vs-validated reference** for every tuned constant. By design it
  *reports only* — config stays applied-by-hand after review (auto-tuning would
  invite overfitting / regime-chasing). `research/README.md` documents the suite.
- **Nifty 50 — PE target (sheet-sourced), under India Indices.** A second
  non-yfinance target after Jeera: its daily P/E series is pulled from a published
  Google Sheet (column `NIFTY50_PE`) via the same `data/sheets.py` contract (cache +
  circuit-breaker + stale fallback) and injected into the model matrix. The sheet
  fetcher/parser were generalized for an arbitrary value column + auto-detected date
  column, and `_fetch_exogenous_targets` now loops every registered `SHEET_SOURCES`
  entry. Registered via a new `SHEET_TARGETS` map (sentinel ticker kept out of the
  yfinance maps; category "India Indices"; ~20y / 4.9k rows of history). It borrows
  the **Nifty 50 constituents** as its Nirnay basket via a new `NIRNAY_BASKET_ALIAS`
  (the PE co-moves with constituent strength, polarity +1), so it runs the FULL
  pipeline — Aarambh forecast + Nirnay breadth + Convergence + Precedent.
- **Signal Horizon lenses (2).** A sidebar selector picks how far ahead the engine
  reads — **Tactical (10d)** for hedging / short-term and **Positional (20d)** for
  positioning — on daily bars throughout (no weekly resampling, which would starve
  the walk-forward / conformal / Optuna machinery: ~9y ≈ 470 weekly rows < the
  500/750 train windows and the 1500-point floor). Each lens sets the forecast
  horizon (`FWD_HORIZON`), the predictor-momentum window, lens-scaled DDM smoothing,
  and its **own** calibrated Intelligence profile (keyed per `(target, lens)` so they
  never clobber). The engine cache keys on the lens, so a Tactical and a Positional
  read coexist in one session — position on the long lens, hedge on the short one.
  Both `d` values were finalized from a 33-target study (see *Changed*), not guessed.
  (`SIGNAL_HORIZONS` in `core/config.py`.)
- **PRECEDENT tab — historical analog matcher.** A non-parametric base rate ported
  from Arthagati: covariance-aware **Mahalanobis** matching (Ledoit-Wolf shrinkage) +
  detrended-trajectory cosine + recency, run over Tattva's own causal state features
  (`AvgZ`, net internal breadth, target momentum/volatility, rolling Hurst). For the
  most statistically-similar historical states it reports what the target *actually
  did next*, at the active lens's hold horizons — an empirical complement to the
  Aarambh forecast, framed as descriptive (the calibrated edge still lives in the
  Diagnostics walk-forward IC). Rendered with the ported Obsidian-Quant analog cards,
  a forward-return base-rate summary, and a state→forward-return backtest.
  (`analytics/analogs.py`, `ui/tabs/tab_precedent.py`; new `analog-*` CSS reusing the
  existing `position-card`/`conviction-bar` system.)
- **Reproducible research harnesses** behind the horizon/engine decisions, all using
  honest **non-overlapping** (stride = horizon) IC to avoid overlap inflation on
  smooth multi-day forward returns: `precedent_study.py` (model-vs-analog at multiple
  horizons on one target), `precedent_universe_sweep.py` (analog potency across all
  33 targets), `precedent_vs_model_sweep.py` (purged model vs analog by asset class).
- **Jeera (NCDEX cumin) target** — the first non-yfinance commodity. Its daily
  price is pulled from a published Google Sheet via a new `data/sheets.py`
  fetcher (same cache + circuit-breaker + stale + committed-CSV-snapshot
  resilience contract as the yfinance path), injected into the Aarambh matrix
  reindexed onto the macro calendar. ~11y of clean daily history.
- **Data-backed Nirnay basket for Jeera.** Curated from an 11-year daily
  return-correlation study (`/tmp/jeera_research.py` methodology) over a ~70-name
  candidate universe (Indian agri/FMCG/agrochem/seed/sugar/farm-equipment
  equities + global ag-soft futures + macro refs). Findings:
  - Jeera is idiosyncratic/domestic/supply-driven → all single-name linkages are
    modest (max daily r ≈ 0.08), but the **equal-weight basket aggregates to
    r ≈ +0.087 daily / +0.082 weekly** — and unlike Nifty (whose +0.076 daily
    decays to +0.010 weekly) it **persists at the weekly horizon**, i.e. genuine
    agri-regime signal rather than market beta. Recent-3y r ≈ +0.111.
  - **Global ag-soft futures are excluded** (the key divergence from Cotton's
    basket): CT=F/ZC=F/ZW=F/CC=F are decoupled from jeera (daily r ≈ 0 to
    negative). Domestic soft-commodity exposure is captured via sugar equities
    instead. True sibling spices (coriander/turmeric/guar) would fit but are
    NCDEX-only → future enhancement via the same sheets pipeline.
  - **International spice/ingredient majors also excluded** (McCormick, Olam/ofi,
    IFF, Symrise, Kerry, ADM, Bunge, Nestlé, Unilever): flat-to-negative vs jeera
    (Olam weekly r = −0.10, McCormick 3y r = −0.08). They are cumin *buyers*, so
    a price spike is a margin headwind (inverse exposure, not co-directional),
    and they trade async non-Indian calendars.
  - Final 17 names span agri-inputs/fertilizer, sugar, FMCG-foods, spice-direct,
    farm equipment, grain processing, and seeds (`COMMODITY_BASKETS["Jeera"]`).
- **Expanded `GLOBAL_MACRO_MAP` by 37 predictors** (≈98 → 135), all verified with
  ~11y yfinance history, filling orthogonal gaps in the Aarambh predictor pool:
  a full **FX complex** (UDN, USDU, FXE/FXY/FXB/FXF/FXA/FXC, CEW), **REITs**
  (VNQ/VNQI/REET — previously no real-estate asset class), **inflation
  expectations** (RINF), the **remaining GICS sectors** (XLU/XLP/XLY/XLK/XLV/
  XLRE/XLC + XHB/IYT/SMH), **equity style factors** (VTV/VUG/MTUM/USMV/SPHB/VYM),
  **regional equity** (EWJ/EZU/EWY/EWW/EWT/EWU), and real assets (WOOD/IGF). The
  universe is PCA-reduced inside each walk-forward window, so added inputs broaden
  factor coverage without destabilising the ensemble. (Cold-fetch verified:
  model matrix 143 → 180 columns.)

### Changed
- **Forecast lenses finalized to two (10d / 20d), data-driven.** A universe-wide
  walk-forward of the analog engine (33 targets, non-overlapping IC;
  `precedent_universe_sweep.py`) showed analog edge peaking at **+20d** (mean rank
  IC 0.162, positive in 28/33 targets) and collapsing beyond it (+40d: 1/33
  significant; +60d: **0/33**). So the prior three-lens set (Tactical 10d / Swing 20d
  / Positional 40d) was **cut to two — Tactical 10d and Positional 20d** (20d being
  the longest horizon the analog actually supports), and the Precedent hold grids
  were trimmed to only the validated horizons: **Tactical reads 5d + 10d**,
  **Positional reads 10d + 20d**. 40/60/90d were dropped as non-predictive. (Honest
  caveat in the code: even 20d's edge is full-sample; recent-half IC has decayed,
  so the precedent is a *fading* base rate strongest as a 10d confirmer.)
- **Precedent (analog) engine re-tuned for Tattva — fixes the recent decay.** Since
  the analog is now the system's primary directional edge (post-purge the Aarambh
  model IC ≈ 0), its ported-from-Arthagati knobs were swept honestly (33-target
  non-overlapping OOS IC, full + recent-half; `analog_tuning_study.py` +
  `analog_confirm.py`). Findings → changes:
  - **Blend → pure Mahalanobis (1/0/0).** Trajectory cosine added nothing and
    recency decay *hurt* the recent regime; dropping both **recovered the decayed
    recent-half IC** (10d −0.010 → +0.079, 20d −0.083 → +0.095) while holding
    full-sample IC. (Their computation is now skipped when weight = 0 — a live
    speedup for the Precedent tab + hero.)
  - **Dropped the `AvgZ` feature** — it degraded the recent regime; `NetBreadth`
    proved critical (kept). **No new feature helped** — ModelSpread, ExtremeBreadth,
    SignalBreadth, ConvictionRaw, MomentumLong all tested, none added lift; so
    "do we need more features?" → no. Similarity-weighting ≈ median (no gain).
    1d horizon is noise (IC ≈ 0) → surfaced on the Precedent tab as an **honorary
    reference tile** (`PRECEDENT_HONORARY_HORIZON`), clearly caveated and excluded
    from calibration so it can't dilute the Val-IC.
  - **Precedent tab backtest IC is now NON-OVERLAPPING** (stride = horizon) — the
    old overlapping daily IC was inflated; the chart now reports the honest OOS number.
  - **Hero reliability gate:** when the analogs are internally split (~coin-flip
    on direction) the hero now says "Precedent is split — low conviction" instead of
    claiming agreement/divergence.
- **Hero card now reads the precedent as a co-equal second opinion.** A 3-model
  non-overlapping study (`hero_study.py`, 8 targets) found the hero's convergence
  signal *does* predict (OOS IC +0.158, 55% hit) but the **analog precedent is the
  stronger directional read** (IC +0.226, 58% hit) and adds genuine independent
  value — while the plot markers add **nothing** (they ARE the convergence's own
  inputs; the +markers model was byte-identical to current). So the hero now
  computes the precedent base rate for the active target/lens and folds it into the
  interpretation: **agreement** confirms the read, **disagreement** is flagged as a
  divergence (the analog being the historically stronger predictor). Markers were
  deliberately NOT added (proven redundant). Cached per (target, lens, length) to
  avoid recompute on rerun.
- **Unified-Signal plot markers re-anchored to the data.** The 3-row plot's
  reference lines + marker-color tiers were hand-set magic numbers that were badly
  mis-scaled (a marker-distribution study across 8 targets / 17.6k days,
  `markers_study.py`, found Row-1 ±0.5 fired only **3%** of days while Row-2 ±20 and
  Row-3 ±2 fired **51% / 41%**). Re-set to each signal's p90 (strong) / p75
  (moderate) quantiles so "strong/moderate" means the same extremeness on every row,
  and lifted into named config constants (`UI_CONSENSUS_*`, `UI_CONVRAW_*`,
  `UI_NIRNAY_AVG_THRESHOLD`): Row 1 ±0.5→**±0.40/±0.25**, Row 2 ±40/±20→**±60/±40**,
  Row 3 ±2→**±2.5**. (The forward-return check showed the conviction rows are
  mean-reverting and Nirnay-avg is flat — these are extremeness guides, not
  actionable thresholds.)
- **DDM smoothing, the Intelligence hold-grid, and the Val-IC are now lens-aware.**
  DDM `leak_rate` scales ~(10 / horizon) so a longer lens turns over slower
  (Tactical 0.10 → Positional 0.05); calibration/durability IC is scored at the
  lens's own hold horizons rather than a fixed grid.
- **Aarambh engine defaults re-tuned post-purge.** Once the walk-forward stopped
  leaking (see *Fixed*), the old leaky-study defaults were re-validated across 33
  targets × both lenses on honest non-overlapping OOS IC (`aarambh_tuning_study.py`,
  `confirm_max_sweep.py`): **`MIN_TRAIN_SIZE` 500 → 750** (the one real gain: combined
  IC −0.004 → +0.019, mostly lifting the 20d lens + India equities) and
  **`REFIT_INTERVAL` 5 → 10** (equal skill at ~2× lower walk-forward cost — the prior
  "more refit = more skill" ladder was a pure leakage artifact). `MAX_TRAIN_SIZE`=750,
  `ENSEMBLE_MODELS`=ols+huber, and PCA=20 were re-confirmed (PCA=30 overfits;
  elasticnet remains worst). Config rationale comments updated to match.
- **USD/INR Nirnay basket refined (data-backed).** An 11y daily+weekly
  return-correlation study confirmed the **co-directional dollar/USD-Asia design**
  (polarity +1) and upgraded its members: now 11 names — UUP, **USDU** (added,
  volume-bearing), **DX-Y.NYB**, the strongest USD/Asia crosses (SGD/KRW/IDR/THB/
  PHP/TWD), plus **CNY=X** (China/EM-Asia anchor) and MYR=X. Equal-weight tracks
  USD/INR at daily r ≈ +0.354 / weekly +0.404 with low intra-basket redundancy
  (0.21), and now carries 2 volume-bearing members (UUP+USDU) for Nirnay's
  microstructure vs 1 before. An inverse India/EM-equity basket (polarity −1) was
  tested and **rejected** — daily signal broken by US-calendar async (r ≈ +0.05),
  redundancy 0.48, and its weekly signal is mostly Nifty beta, not INR.

### Fixed
- **Nirnay basket carried forward onto the target's calendar (cross-calendar fix).**
  The constituents often trade a different calendar than the target (US-listed
  miners vs an Indian target; or a Monday-morning IST run where global EOD bars
  haven't posted). Previously the convergence/breadth signal & plots **truncated to
  the slowest constituent** (e.g. Gold's plots stopped at Jun 18 while Gold itself
  was fresh to Jun 22), so an India-based user couldn't see the latest session. The
  basket is now reindexed onto the target's trading calendar with forward-fill — a
  closed market's last close *is* its current value — so the SIGNAL (CrossValidator),
  cards and plots all reach the target's latest session. Honesty preserved, not
  truncation: a "Breadth carried forward" notice (Convergence tab) states the
  basket's true last-native date and that those trailing bars are provisional, and
  the partial-session gate still flags the row-level staleness. (Verified: Gold
  basket Jun 18 → carried to Jun 22.)
- **Edge-case audit resolutions (verified by execution).** A rigorous pass found and
  fixed several real defects (and refuted a few suspected ones — constant-series
  div-by-zero, single-feature crash, and the MIN_DATA_POINTS pre-warmup failure were
  all proven *non*-issues):
  - **Partial-session gate.** The latest row can be a partial session (e.g. Indian
    markets posted Jun 19 but US hasn't on a publish lag) that ff-fill makes *look*
    complete — measured at **27% native-fresh** on such a day. The forecast, breadth
    and analog then rest on stale predictors. A calendar-agnostic check (native
    coverage = fraction of columns that changed vs the prior row) now flags it
    prominently ("Partial latest session — only N% of inputs posted… provisional");
    full sessions run ~97% so the 0.6 floor separates cleanly.
  - **`conv_norm_params` now target-keyed** — was cached once and reused across
    target switches, silently mis-normalizing every later target's Row-1 plot + card.
  - **Missing-target guard** — a selected target whose source fetch fails no longer
    KeyErrors the run; it fails clean with a message.
  - **Content-aware precedent cache** (keyed on latest price, not just row count) so
    an intraday refresh recomputes. **Non-positive-target guard** (returns-based engine
    needs a strictly positive series — defensive). **`render_info_box` color** is now
    applied (was a dead param). Documented two deliberate limits: the macro calendar
    is the spine (rare cross-calendar sheet dates dropped, ~4/6y), and `busday_count`
    has no holiday table (the partial-session gate is the calendar-agnostic primary).
- **Convergence cards & plot are now a single source of truth.** The "Aarambh
  Conviction" card read `aarambh_ts[...].iloc[-1]` (raw last row) while the plot Row 2
  read the Nirnay-aligned series — two sources, one label, so they could disagree.
  `render_convergence_tab` now aligns Aarambh+Nirnay **once, up front**, and both the
  metric cards and the 3-row plot read those exact arrays → a card can never drift
  from the point it mirrors (Aarambh-only targets fall back gracefully and still
  render their cards).
- **Weekend artifact rows removed from the dataset.** A few weekend-trading tickers
  (FX) created Sat/Sun index dates that the upstream `combined.ffill()` back-filled
  across the other ~180 columns — a fully ff-filled, entirely-stale weekend row that
  *looked* complete but carried Friday's values (which drove the illogical signals
  and exposed the card/plot split above). `fetch_commodity_dataset` now drops
  weekend rows so the latest row is always a real trading day.
- **Per-source, trading-day-aware data-freshness notices.** Staleness is now counted
  in TRADING days (weekends ignored — Friday data on a weekend reads *current*, not
  stale), tiered and design-consistent: a calm info note when 1–2 trading days
  behind, a prominent warning ("Latest data unavailable") once genuinely stale. Plus
  a **per-target** check: the active target can lag the macro universe (sheet behind,
  or its market shut on a holiday) with the gap forward-filled — detected exactly for
  sheet targets (from the source) and via ff-filled-tail detection for the rest — so
  the user is told when *that target's* latest signal is stale even if the dataset
  isn't. Every notice states the as-of date; signals reflect that date, not today.
- **Wired previously-dead `NIRNAY_*` config.** The nine Nirnay constants were
  referenced nowhere — the engine ran on hardcoded literals in `app.py` /
  `engines/nirnay.py`, and `NIRNAY_REGIME_SENSITIVITY = 1.0` actively *disagreed*
  with the `1.5` the engine really used. Now `core/config.py` is the single source
  of truth: `app.py` reads the constants and passes them into `run_full_analysis`
  (which gained `num_vars`/`oversold`/`overbought` params). Corrected the
  sensitivity drift (1.0 → 1.5, behaviour-preserving) and removed the no-op `±7`
  `NIRNAY_STRONG_BUY/SELL` (no code path). Output is byte-identical; the knobs are
  now honest and tunable.
- **Walk-forward label-overlap leakage purged (Aarambh).** Each forward-return label
  spans `(t, t+h]`, so training rows within `h` of the prediction point had targets
  overlapping the forecast window — future leakage that inflated out-of-sample skill,
  worse at longer horizons. `FairValueEngine.fit(…, purge=h)` now drops the last `h`
  training rows per walk-forward chunk (and keeps the ensemble-weighting validation
  slice behind the gap); the live app passes `purge=FWD_HORIZON`. Impact is large and
  measured: on Jeera the honest non-overlapping model IC at +90d fell from **+0.86 →
  +0.04** (it was almost entirely leakage), and short-horizon IC settled near the
  documented ~0.2 Val IC. The displayed **Val IC / walk-forward IC are now
  leakage-free** (lower but honest). A purged universe sweep (`precedent_vs_model_
  sweep.py`) confirmed the de-leaked model's directional edge is modest at 10/20d
  (overall IC +0.03 / −0.05), with the leakage-free **analog leading in 27–29 of 33
  targets**. `purge=0` (default) preserves legacy behaviour for non-forward modes.

---

## [2.1.0] — 2026-06-17 — *Multi-asset universe + robustness*

Minor release. Broadens the target universe well beyond commodities, retunes the
Aarambh ensemble from a study, hardens data fetching against rate limits, and
removes dead code. Backward compatible — no data-format or cache changes.

### Added
- **Equity-index targets** alongside commodities/FX: India broad & sectoral
  (Nifty 50/Next 50/100, Midcap 50, Smallcap 100, Bank, IT, Auto, FMCG, Pharma,
  Metal, Energy, Fin Services, Pvt/PSU Bank, Realty, Media, Infra, PSE, Consumption,
  Commodities, MNC, Services), US benchmarks (S&P 500, Nasdaq 100, Dow Jones), and an
  India sector-ETF universe. Each is its own Aarambh target with the index's own
  constituents as the Nirnay basket. (`INDEX_TARGETS` in `data/universe.py`.)
- **Snapshot fallbacks for S&P 500 and Nasdaq 100** — previously only Dow Jones had one,
  so the other two broke whenever the Wikipedia scrape was blocked.
- `lxml` and `html5lib` pinned in `requirements.txt` (parsers for the constituent scrape;
  `lxml` was previously only an implicit transitive dependency).

### Changed
- **Default ensemble `("ridge", "ols")` → `("ols", "huber")`.** An offline study across
  all six headline targets (Cotton/USD-INR/Nifty 50/Gold/Silver/Copper), scored by OOS
  rank-IC of the 10-day-forward forecast, found `ols+huber` best on both mean IC and
  worst-target robustness; the old `ridge+ols` ranked last (Ridge ≈ OLS on PCA-20).
- **No constituent cap by default** (`_DEFAULT_CAP` 40 → 0). Indices now use their full
  constituent set — capping a "Nifty 50" to 40 dropped real members. Re-enable by setting
  a positive cap.

### Fixed
- **Macro fetch column backfill.** yfinance rate-limits a few tickers per batch (e.g.
  `GC=F`, `BUNL.L`); the partial frame bypassed the all-or-nothing stale fallback and got
  cached, silently dropping a target column (Gold = `GC=F`) and failing the run with
  "Need 1500+ data points." Missing/all-NaN columns are now refilled from the most recent
  prior snapshot (scanning newest→oldest), re-healing the cache.

### Removed
- Dead code: `analytics/signals.py` (unused `MSFCalculator`/`MMRCalculator`, superseded by
  Nirnay's functional `calculate_msf`/`calculate_mmr`), `data/schema.py` +
  `build_unified_dataset` (uncalled Google-Sheet-era plumbing), and the unused
  `DEFAULT_PREDICTORS` / `DEFAULT_SHEET_URL` config constants.

### Docs
- **Single source of truth for the version.** `VERSION`/`PRODUCT_NAME`/`COMPANY` now live
  only in `core/config.py`; `ui/theme.py` re-exports them (ends the recurring config↔theme
  drift). Removed the duplicated `vX.Y.Z` token from every module-header docstring.
- README and docstrings corrected from "commodity-only" to the multi-asset reality, and
  the ensemble description updated to the configurable default; stale Google-Sheet /
  "Nifty 50 PE" references removed.

---

## [2.0.0] — 2026-06-11 — *Tattva — Commodity Convergence*

Major release. The system pivots from a Sheets-fed Nifty 50 PE valuation tool to
a **single-source (yfinance) commodity convergence engine** for **Gold, Silver,
and Copper**, and is renamed **Nishkarsh → Tattva** (तत्त्व, "principle/essence").
This is a breaking change: data source, target universe, model formulation, on-disk
cache/profile location, and product identity all change.

### Added
- **User-selectable commodity target** (Gold / Silver / Copper) in the sidebar; each
  keys its own calibrated intelligence profile.
- **Predictive Aarambh engine.** Forecasts the forward 10-day return from trailing
  20-day macro momentum (ex-ante), driving a directional conviction signal.
- **Causal per-window PCA** inside the walk-forward ensemble (≈20 components) — keeps
  all ~112 inputs "on" while stabilising the ensemble; fit per training window so it
  never repaints.
- **Walk-forward validation** (purged, expanding-window, re-calibrated per window) that
  runs automatically each analysis and renders in the Diagnostics tab — a durability
  grade distinguishing real edge from a lucky regime.
- **Per-commodity Nirnay baskets** of related miners/streamers (pure single names).
- Curated macro universe expansion (equities, volatility, EM/China, sector and
  real-asset ETFs) usable as predictors.

### Changed
- **Renamed the product Nishkarsh → Tattva** across UI, console, docstrings, cache dir
  (`~/.cache/tattva`), and profile version (`v1-tattva-convergence`).
- **Directional convergence score.** The cross-validator score now carries the consensus
  direction, so the hero card and DDM no longer contradict each other in sign.
- **Robustified Intelligence calibration:** purged **k-fold CV objective** + a held-out
  tail (replaces the single 70/30 split), stronger L2 — eliminates single-slice overfit.
- Aarambh now models **log-returns**, not price levels (ends the spurious levels regression).
- Diagnostics tab reordered by decision priority (edge metrics first); Feature Impact
  compacted to top-15.

### Removed
- **Google Sheets ingestion** and all sheet/secret plumbing — the system is now pure yfinance.
- Predictive-mode metrics that were misleading (R²-vs-RW, OU/Hurst on the forecast series)
  removed from the cards/console in favour of Val IC.

### Performance
- Aarambh phase ~**4× faster** (≈3.5 min → ≈50 s) via the causal PCA dimensionality cut.

---

## [1.4.0] — 2026-05-27 — *Self-Calibrating Convergence*

Headline release: **Intelligence Mode** is now the default pipeline path —
auto-calibrated profiles applied on every Run Analysis in a single flow, with
the progress bar and sidebar rewritten to expose the new behaviour clearly.

### Added
- **Intelligence-aware progress bar.** The CONVERGENCE phase now surfaces its
  sub-stages explicitly so users can see what the calibration loop is doing:
  - `83%` First-Pass Conviction Model (DDM filter · prior weights)
  - `84%` Intelligence Mode · Setup (tuner build · 70/30 split · N trials)
  - `84 → 90%` Intelligence Mode · Calibrating (live Optuna trial counter
    and best score)
  - `90%` Intelligence Mode · Profile Saved (Train IC · Val IC)
  - `91%` Applying Calibrated Profile (vectorized re-weight)
  - `92%` Re-Fitting Conviction Model (post-calibration DDM pass)
  - `93%` Detecting Divergences
  - `94%` Convergence Phase Complete (with `calibrated profile applied`
    or `factory defaults` suffix so the user can see which path ran)
  - `95%` Storing Results · `100%` Analysis Complete
  When Intelligence Mode is OFF, the `84–92%` band is skipped end-to-end.

### Changed
- **Progress bar typography** — every progress label and subtitle migrated
  to Title Case for consistency across the pipeline.
- **Sidebar rhythm tightened.** The vertical gap between consecutive setting
  groups (Data Source ↔ Model Configuration ↔ Model Passport ↔ System Spec)
  reduced from `1.5rem` / `3rem` to `0.5–0.75rem` so the right rail reads
  as a compact toolset rather than three scattered panels:
  - `.section-divider` margin: `var(--sp-6)` → `var(--sp-3)` (globally);
    `var(--sp-2)` inside `[data-testid="stSidebar"]`.
  - `.sidebar-title` margin: `var(--sp-6) 0 var(--sp-3) 0` →
    `var(--sp-3) 0 var(--sp-2) 0`.
  - Pre-`system-spec` `<hr>` margin: `3.00rem 0` → `1rem 0 0.75rem 0`.
- **Reset Analysis** button uses `use_container_width=True` — full-width like
  Export Profile and Reset to Defaults below it in the Model Passport.

### Docs
- README now reflects the Intelligence Mode pipeline as the default flow:
  new `Intelligence Mode` section explaining what gets calibrated, the
  Optuna-TPE objective, and the per-universe profile persistence path.
- Pipeline-flow diagram updated to include the **Phase 4 calibration loop**
  (first-pass → tuner → apply → re-fit).
- `What You See` table now lists the Intelligence Center and Model Passport.
- Configuration table notes the Intelligence Mode toggle and trial count.
- Module headers and version constants unified at **`v1.4.0`** across all
  Python files, `requirements.txt`, `README.md`, `LICENSE.md`, and CHANGELOG.

---

## [1.3.0] — 2026-05-26 — *Resilient Convergence*

Production-grade data layer, refactored convergence wiring, self-calibrating
**Intelligence Mode**, and full UI parity with the sibling **Pragyam** terminal.

### Added (Intelligence Mode — new in this release)
- **Self-calibrating convergence profile.** New module `convergence/intelligence.py`
  ports Sanket's Bayesian-TPE calibration pattern to Nishkarsh's convergence
  layer. An Optuna search finds the per-universe optimum for:
  - Four dimension weights (`w_direction`, `w_breadth`, `w_magnitude`, `w_regime`)
    used inside `CrossValidator.compute_convergence`, replacing the static
    `0.30 / 0.25 / 0.25 / 0.20` defaults and the ±10% adaptive shift heuristic.
  - Four asymmetric classification thresholds (`buy_strong`, `buy_moderate`,
    `sell_moderate`, `sell_strong`) used inside `convergence/normalization.py`
    `classify_normalized_signal`, replacing the symmetric ±0.3 / ±0.5 defaults.
- **Calibration objective:** maximize the Spearman Information Ratio of the
  composite convergence signal against forward NIFTY-50-PE returns at
  horizons `[3, 5, 10, 20]` trading days, with L2 regularization toward
  uniform weights to discourage overfit. Validates via a chronological
  70/30 train/val split (no shuffling — preserves causality).
- **Disk persistence** at `~/.cache/nishkarsh/intelligence/profiles.json`,
  one profile per `(universe · selected_index)` key, with versioning
  (`PROFILE_VERSION = "v1-nishkarsh-convergence"`).
- **Sidebar "Model Passport" card** ported faithfully from Sanket
  (`_render_model_passport_sidebar` in `app.py`). Shows Default / Calibrated
  / Calibrated · ⚠ profile state, Trained-on label, Train IC, Val IC, last
  updated timestamp, plus universe-mismatch warnings, an Import / Export /
  Reset control group, and an **Intelligence Mode toggle** (default ON).
- **Intelligence Center** section in the Diagnostics tab — read-only
  diagnostic dashboard surfacing Train IC, Val IC, Stability %, Trials,
  learned-weights bar chart (calibrated vs default), threshold values,
  Optuna fANOVA factor sensitivity, and a list of all saved profiles
  on disk. No calibrate button — calibration is auto-triggered by
  Run Analysis (see below).
- **Single-flow auto-calibration.** The `CONVERGENCE` phase of every
  Run Analysis now runs the full calibration loop end-to-end with no
  manual user input:
  1. First-pass `CrossValidator` with the **prior profile** (loaded from
     disk for this universe, or factory defaults if none exists).
  2. Initial `UnifiedConvictionModel` fit to populate the convergence
     time-series (which the calibrator needs as its input).
  3. **Auto-calibration** — `ConvergenceTuner` runs Optuna TPE on the
     fresh `convergence_df` + `aarambh_ts`, with live progress on the
     pipeline progress bar (85% → 90%) and per-trial console output.
  4. **Apply in same run** — `intelligence.apply_calibrated_weights()`
     does vectorized recomputation of `convergence_score` and
     `convergence_zone` from the existing `dim_*` columns and the
     newly-learned weights (no need to re-loop CrossValidator).
  5. **Conviction model re-fit** on the recomputed scores, so the
     final DDM-filtered conviction reflects the calibrated state.
  6. **Normalized convergence** classified with the calibrated
     asymmetric thresholds.
  7. **Profile persisted** to disk so the next run starts from this
     calibration (warm path), and the **Passport sidebar updates** on
     the post-analysis rerun to show the freshly-saved profile.

  When the Intelligence Mode toggle is OFF, steps 3–5 are skipped —
  the system runs on factory defaults end-to-end (this is also the
  fall-back if calibration raises an exception).

### Dependencies
- Added `optuna>=3.5.0` to `requirements.txt` for the Bayesian TPE search.

### Added
- **Smart data layer.** Three production-grade primitives now sit between the
  app and every external API:
  - **Circuit breaker** (`data/circuit_breaker.py`) — `CLOSED → OPEN → HALF_OPEN`
    state machine per service, thread-safe, with two module-level breakers
    (`yfinance_circuit`, `sheets_circuit`) and a shared `all_circuits()` helper.
  - **Retry-with-backoff** — exponential decorator (1s → 2s → 4s, capped at 60s,
    max 3 retries), `@yfinance_circuit.protect` / `@RetryWithBackoff` stack.
  - **Two-tier cache** (`data/cache.py`, revived from dead code) — memory + disk,
    TTL expiry, **versioned keys** (`version="v1"` bump invalidates a namespace
    atomically), `get_stale()` last-good-snapshot fallback used automatically
    when a fetch fails *and* the circuit is open, full `stats()` snapshot
    (hits / misses / stale_hits / writes / hit_rate / namespace / TTL).
- **Data Layer Health diagnostics** — new section in the Diagnostics tab
  showing per-namespace cache hit rate, disk entry count, last-fetch
  timestamp, and per-service circuit-breaker state (CLOSED / HALF-OPEN / OPEN).
- **Global Macro bond-ETF universe.** Ported from the sibling **Sanket**
  project — 66 yfinance-available bond ETF tickers covering US Treasuries
  (full curve + raw yields ^IRX / ^FVX / ^TNX / ^TYX), TIPS, aggregate
  bonds, corporate IG / HY, mortgage-backed, municipals, developed-markets
  sovereign (Europe + Asia-Pacific), India fixed income, and emerging
  markets. Replaces the broken Stooq endpoints.
- **Shared normalisation module** (`convergence/normalization.py`) — single
  source of truth for the math behind the Convergence Analysis cards *and*
  the Unified Signal plot. Five small pure functions:
  `align_aarambh_nirnay`, `compute_norm_params`, `zscore_clip`,
  `classify_normalized_signal`, `compute_normalized_convergence`.
- **Pragyam-style UI uplift.** Full port of the *Obsidian Quant Terminal*
  design system from Pragyam:
  - `ui/theme.css` expanded from 47KB to 114KB — adds backdrop-filter glass,
    SVG noise + grid underlays, 11+ entrance / shimmer / gradient-shift
    keyframes, premium springy easing `cubic-bezier(0.16, 1, 0.3, 1)`,
    expanded palette (`--orange`, `--slate-warm`, `--card-base` DRY tokens).
  - `ui/components.py` expanded from 18KB to 27KB — new helpers
    `get_icon(name, size, stroke_width)` (dynamic-sized SVG), `get_signal_badge`
    (5-tier conviction badge), `render_conviction_signal`, `render_system_card`,
    `render_kv_table`. Icon library grew from 18 → 34.
  - Signal card design language unified with metric cards: corner accent dot
    + bottom gradient sweep + tinted background gradients per variant.
  - **Equal-height metric cards** — replaced the brittle `height: 100%` cascade
    with a `flex: 1 1 auto` propagation that's robust against Streamlit DOM
    changes (e.g. inserted `stVerticalBlock` wrappers).
- **System info card** in the sidebar — adopts Pragyam's `system-spec` markup
  with `.spec-row` / `.spec-label` / `.spec-value` flex layout (replaces the
  earlier `info-box` paragraph version).

### Changed
- **Convergence Analysis cards re-wired to the Unified Signal plot.** The four
  metric cards now show *exactly* what the Unified Signal plot rows display:
  - **NISHKARSH CONVICTION** ← normalized convergence (`norm_avg[-1]` in
    `[−1, +1]`), formatted `+0.42`. Signal classification re-thresholded for
    the new scale (`±0.3` moderate, `±0.5` strong).
  - **Aarambh CONVICTION** ← `aarambh_ts["ConvictionRaw"]` (was
    `ConvictionBounded`), formatted `+0.42`.
  - **NIRNAY AVG SIGNAL** ← unchanged source, format upgraded from 1 to
    2 decimal places.
  - **AGREEMENT** ← unchanged.
- **Hero signal card** (`_render_primary_signal` in `app.py`) now reads the
  normalized value too. Interpretation paragraph rewritten to surface
  Aarambh and Nirnay contributions independently.
- **`render_nishkarsh_signal_card`** conviction format changed from `:+.0f`
  to `:+.2f` to render the new `[−1, +1]` scale meaningfully.
- **Sidebar masthead** typography tightened to match Pragyam exactly
  (`1.35rem` brand size, `0.04em` letter-spacing, `<hr>` divider instead of
  `.section-divider`).

### Removed
- **Stooq direct-yield endpoints.** Stooq started returning HTML error pages
  instead of CSV in late 2025, causing a cascade of `ParserError` retry
  loops. Replaced wholesale with the Global Macro yfinance universe.
- **`MACRO_SYMBOLS_STOOQ`** and dead **`MACRO_COLUMN_MAP`** removed from
  `core/config.py`.
- **`stooq_circuit`** breaker removed — no longer reachable.

### Fixed
- **DataFrame fragmentation `PerformanceWarning`** in `engines/nirnay.py` —
  two batches of column-by-column assignments (12 + 6 columns) collapsed into
  single `df.assign(...)` calls. `Series.shift(1)` replaced with
  `np.concatenate(([nan], arr[:-1]))` to keep behaviour byte-identical
  (verified on a 5-element test sequence).
- **Metric tooltip ring/dot misalignment** — the `::before` glow dot and the
  `.metric-tooltip` help-circle were both anchored at `top: var(--sp-3); right:
  var(--sp-3)`, but their centres differed by 3px each axis. Tooltip now has
  explicit `width/height: 12px` and adjusted position so the ring is
  concentric with the dot.
- **Header text alignment** inside metric cards — the equal-height flex rule
  was inadvertently forcing `flex-direction: column` on `<h4>`, which combined
  with the inherited `align-items: center` to horizontally centre the label.
  Narrowed the flex propagation selector to `div`-only descendants.
- **Sanskrit name on the landing page** — `.premium-header h1::after` content
  was still "प्रज्ञम" (left over from the Pragyam CSS port); corrected to
  "निष्कर्ष".

### Performance
- **Macro fetch concurrency** is now driven by yfinance's internal `threads=True`
  pool — one batch call for all 84 unique macro tickers (66 Global Macro +
  18 commodities/FX), one circuit hit, no manual `ThreadPoolExecutor` loop.

### Docs
- Module headers and version constants unified at **`v1.3.0`** across all
  35 Python files, `requirements.txt`, `README.md`, `LICENSE.md`, and the
  CHANGELOG.
- `data/cache.py`, `data/circuit_breaker.py`, and `convergence/normalization.py`
  carry full module-level docstrings explaining the lifecycle, state machine,
  and pipeline respectively.

---

## [1.2.0] — 2026-04-13 — *Obsidian Quant Terminal*

Full standardisation pass: module headers, documentation, and system integrity fixes.

### Added
- **Standardised module headers** across all 33 Python files. Every module now carries
  the `Nishkarsh v1.2.0` header with the निष्कर्ष tagline and a system-level description
  (Aarambh, NIRNAY, CONVERGENCE, DATA, ANALYTICS, UI, CORE).
- **Structural break fallback** — `BaiPerronTest` is only in unreleased statsmodels 0.15+.
  A rolling-mean change-point heuristic is now used as a fallback when the native
  implementation is unavailable.

### Changed
- **UI aesthetic** rewritten as *"Obsidian Quant Terminal"* design language:
  - **Typography:** Syne (geometric, authoritative) for display, JetBrains Mono for data.
  - **Palette:** Obsidian (#0A0E17 → #050810), Amber Gold (#D4A853),
    Cyan (#22D3EE), Emerald (#34D399), Rose (#FB7185).
  - **Surfaces:** Frameless glass panels with thin border strokes.
  - **Plotly defaults** centralised in `ui/theme.py` — single source of truth for
    font, grid, hover, legend, and margin config across all tab renderers.
- **`VERSION` unified** — `ui/theme.py` VERSION corrected from `3.1.0` to `1.2.0`
  to match `core/config.py`. All module headers now reference `v1.2.0`.
- **`README.md`** rewritten from scratch with Obsidian Quant Terminal branding,
  full architecture diagram, pipeline flow, and troubleshooting section.
- **`CHANGELOG.md`** restructured — removed legacy Aarambh-only version entries
  that predate the Nishkarsh unification.

### Fixed
- **statsmodels compatibility** — `BaiPerronTest` import no longer crashes on
  statsmodels 0.14.x. Graceful fallback to heuristic detection.
- **VERSION consistency** — `core/config.py` (`1.2.0`) and `ui/theme.py` (`3.1.0`)
  now both report `1.2.0`.

---

## [1.1.0] — 2026-04-07 — *Nishkarsh Production Release*

The first release under the **Nishkarsh** name. Replaces the prior
"Samyoga" branding and ships the unified two-system convergence engine
end-to-end.

### Added
- **Unified Convergence Engine.** Two orthogonal systems (Aarambh top-down +
  Nirnay bottom-up) merged into a single convergence pipeline with adaptive
  4-dimension scoring (Direction 30% · Breadth 25% · Magnitude 25% · Regime 20%).
- **Cross-system divergence detection.** Three event types:
  - `AARAMBH_LEADS` — valuation extreme, constituents lagging (early warning).
  - `NIRNAY_LEADS` — momentum-first move (breadth turning before valuation).
  - `CONTRADICTION` — persistent disagreement (uncertain regime).
- **Terminal logging system** — direct console output with timed phases,
  per-constituent analysis logs, and formatted run summaries.
- **Progressive UI** — animated pulse-dot progress cards with gradient bar
  and real-time status during pipeline execution.
- **Nifty 50 constituent analysis.** All 50 symbols processed through
  MSF + MMR + the four-method regime ensemble (Adaptive Kalman / 3-state HMM /
  GARCH-like / CUSUM), aggregated to daily breadth statistics.
- **Macro data integration.** 18 yfinance commodities/FX symbols + 6 bond
  yields from Google Sheets = 24 macro indicators feeding the MMR regression.
- **Timeframe filtering.** 3M / 6M / 1Y / 2Y / ALL buttons with synchronised
  x-axis zoom across all convergence charts.
- **Hover templates.** All Plotly charts show date + value tooltips.

### Changed
- **System renamed** from *Samyoga* to **Nishkarsh** (निष्कर्ष — *"Conclusion"*).
  Complete branding update across every file.
- **Default timeframe** is now 6M (was 1Y); 3M added (replacing 1M).
- **Sigmoid formula** corrected to the original Nirnay form
  `2 / (1 + exp(−x / scale)) − 1` (was `2 / (1 + exp(−scale·x)) − 1`).
- **Market markers** on the unified signal plot now use conviction-plot-style
  markers (size 7/8/10 by signal strength, colour-coded green/red/grey).
- **Nirnay tab** completely rewritten to match the original Nirnay charts:
  oversold/overbought distribution, raw counts, buy/sell signal counts,
  HMM regime probabilities.

### Fixed
- **Stooq bond yields fallback.** Integrated Google Sheets bond yields
  (IN10Y / IN02Y / IN30Y / US10Y / US30Y / US02Y) when Stooq blocks
  automated access.
- **Column-name normalisation.** All Nirnay aggregation outputs use exact
  original column names (`Oversold_Pct`, `Overbought_Pct`, `Buy_Signals`, …).
- **Convergence date alignment.** Proper inner-join between Aarambh
  calendar dates and Nirnay trading dates.
- **Warning suppression.** Silenced yfinance, urllib3, pandas, and numpy
  warnings for clean terminal output.

### Removed
- All `Samyoga` branding references (sidebar, headers, signal cards,
  console output, metric cards).
- Progress-bar jargon — replaced with clean progress cards.
- Dead code paths from multi-phase development iterations.

---

## [1.0.0] — 2026-04-05 — *Initial Nishkarsh Release*

The first unified Nishkarsh release, inheriting the Aarambh-only lineage.

### Added
- **Aarambh FairValueEngine** — walk-forward ensemble regression (Ridge / Huber /
  OLS / ElasticNet / PCA-WLS) on Nifty 50 PE ratio with conformal prediction
  intervals and DDM smoothing.
- **Nirnay constituent engine** — per-stock MSF + MMR with four-method regime
  ensemble (Adaptive Kalman / 3-state HMM / GARCH-like / CUSUM).
- **Convergence cross-validator** — 4-dimension adaptive scoring with
  Drift-Diffusion filtering and divergence classification.
- **Streamlit UI** — five-tab interface with Obsidian Quant Terminal styling,
  timeframe filtering, and CSV export.
- **Google Sheets + yfinance data pipeline** — unified fetcher with TTL caching.
- **Nifty 50 live constituent fetching** from niftyindices.com with Wikipedia fallback.

### Inherited from Aarambh lineage (pre-unification)

The following mathematical foundations were hardened during the Aarambh-only
development cycle (versions 2.0.0–3.2.2) and carried forward:

- **True conformal quantiles** — empirical `compute_conformal_zscores` replacing
  pseudo-Gaussian z-scores.
- **Bai-Perron regime binding** — expanding windows bound to the most recent
  structural break.
- **DDM variance capping** — geometric variance scaling to prevent ballooning
  standard errors during prolonged regimes.
- **Andrews (1993) median-unbiased AR(1)** — jackknife correction for near-unit-root.
- **DFA Hurst exponent** — Peng et al. (1994) replacing biased R/S estimator.
- **Look-ahead bias elimination** — rolling mean/std with `shift(1)`.
- **Conviction soft bounds** — `tanh` transformation to `[−100, +100]`.
- **Thread-safe walk-forward** — lock-protected sequential execution.

---

© 2026 Nishkarsh · [@thebullishvalue](https://twitter.com/thebullishvalue)

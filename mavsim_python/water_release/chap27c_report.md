# Chapter 27c: three numerical faults and one wrong sentence

A second outside review found four more points. All four were confirmed
in the code before anything was changed (`chap27c_plan.json`, committed
first). Chapter 27 is the only user of the faulty code; it was run again
against its original pass marks. **No verdict changed.**

## What was wrong and what was done

| point | cause | repair |
|---|---|---|
| Uneven time steps | `deposit()` used the first time step for the whole record. On a record with uneven steps the litres are wrong: a test record of 120 steps between 0.05 and 0.8 s, meant to release 1.00 L, gave 2.62 L (the reviewer's own case gave 1.60 L) | Each step is integrated with its own length |
| Half-cell offset | The throw was binned on cells centred at −39.75, −39.25, ... m and laid down as if centred at −40.0, −39.5, ... Every deposit sat 0.25 m behind its place | The throw is binned on cells centred on whole multiples of the cell; `deposit()` also places any kernel exactly, whatever its offsets |
| Recorder logs | Nothing handled repeated times, blank spray states or gaps | A reader, `water_release/flight_log.py`: a repeated time has zero length; nothing is integrated across a gap of more than 2 s; a blank state is unknown, with carry-forward as a stated alternative |
| The 27b report | It gave the AT-802 mark of 24h as "within 10 points" of AGDISP's efficiency. The frozen mark is downwind deposition within a factor of two of AGDISP | The table row is corrected. The verdict was computed with the right mark all along: 42.2 % against 8.0 to 32.0 %, and 38.6 % against 5.4 to 21.6 %, not met |

## Chapter 27 run again

| check | mark | before (27b) | after | verdict |
|---|---|---|---|---|
| A flow lag on the pass held back | RMS 10 % | 12.9 % | 12.9 % | not met, unchanged |
| B rate-change timing | 3.5 % | 0.9 % | 0.9 % | not met, unchanged |
| C1 onset, nothing fitted | −3.8 / −2.8 m | 26.85 / 14.65 m early | 26.6 / 14.5 m early | not met, unchanged |
| C2 onset after one fitted delay | second day −2.8 m | delay 0.41 s; −3.9 m | delay 0.40 s; −3.4 m | met, unchanged |
| D zones of the 2008 test | as planned | met | met | unchanged |

The deposit moved forward by a quarter of a metre, as it should. Share of
the field within 10 % of the prescription: 88.4 to 88.3 % at 5 Hz, 93.2 to
93.4 % with dead reckoning; no what-if number moved by more than half a
point. The simulated flights have even steps, so the time-step fault had
no effect on any reported number; it would have been wrong on the first
real log.

## The reader against the data package

For the two AT-502B flow logs of the chapter 28 package the reader
reproduces every published count:

| record | rows | blocks | repeated times | longest step | blank states | spray-on intervals | on rows | on rows with zero applied flow |
|---|---|---|---|---|---|---|---|---|
| 2024 | 15,966 | 4 | 109 | 306.2 s | 69 | 69 | 4,916 | 334 |
| 2018 | 514 | 1 | 16 | 0.8 s | 0 | 10 | 282 | 0 |

The logs are stored in `water_release/agri/chap28/` without positions.

## Tests

`python3 -m pytest -q tests/test_spray_regression.py`: 23 tests, a few
seconds. The nine new ones: one litre on uneven steps is one litre on the
ground; a point release lands where the throw puts it, to a hundredth of
a cell, for three kernel alignments; the throw's cells sit on whole
multiples; the reader reproduces the published counts for both logs; a
repeated time adds no volume and a gap is not integrated; blank states
are unknown unless carried.

## Expectations recorded beforehand

All held: verdicts unchanged; onset errors moved by less than 1 m
(0.15 to 0.5 m); zone accuracy by less than 1 point.

## Limits

- The reader's rules (2 s gap, blank is unknown, trapezoid between rows)
  are choices. They are fixed here so that later chapters cannot adjust
  them after seeing results.
- A repeated row that carries a different value still enters the
  trapezoid to the next row; only its zero length is guaranteed.

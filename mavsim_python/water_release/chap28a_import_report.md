# Chapter 28a, first part: seven real recorder tables imported and checked

All seven recorder tables of the chapter 28 data package (public NTSB
docket exhibits) were read with the reader of chapter 27c and checked for
consistency. Plan: `chap28a_plan.json`, committed first. This step covers
import and numerical consistency only. **The replay, the 3D view and the
video are not done yet** (see the end).

Positions are read from the package where it sits on disk; none are in
the repository. Only the summary numbers below are stored
(`chap28a_import_checks.json`).

## Results

| check | result | verdict |
|---|---|---|
| I1 every published count reproduced, 83,849 rows in all | all seven tables match | met |
| I2 distance between positions against speed x time, median within 2 % | six of seven | **not met for one table** |
| I3 track bearing against logged direction, median under 3 degrees | six of seven | **not met for the same table** |
| I4 application map (no mark) | see below | reported |

| table | rows | spray-on rows | intervals | distance / (speed x time) | direction difference | distance flown | of which spraying |
|---|---|---|---|---|---|---|---|
| AT-502B 2024 (flow log) | 15,966 | 4,916 | 69 | 0.998 | 1.0 deg | 271 km | 59 km |
| AT-502B 2018 (flow log) | 514 | 282 | 10 | 0.998 | 2.1 deg | 14 km | 7 km |
| AT-402B 2023 | 3,328 | 577 | 50 | 0.999 | 0.9 deg | 189 km | 34 km |
| AT-802 2024 | 6,865 | 991 | 112 | 0.999 | 1.0 deg | 411 km | 61 km |
| Cessna A188B 2021 | 11,101 | 4,363 | 495 | 0.999 | 0.4 deg | 308 km | 39 km |
| AT-502B 2024, table A | 44,138 | no flag | | **0.05** | **3.4 deg** | 132 km | |
| AT-502B 2024, table B | 1,937 | no flag | | 0.989 | 0.4 deg | 102 km | |

## The table that fails

Table A stamps whole seconds on rows recorded about twenty times a
second (2,222 stamped seconds, a median of 20 rows each; 41,916 repeated
times). Under the reader's rule a repeated time has zero length, so only
one step per second counts, and that step covers a twentieth of a
second of flight: hence 0.05.

The reader is behaving as designed; the clock of this table cannot time
individual rows. Afterwards, outside the plan, the rows were spread
evenly within each stamped second: the ratio becomes 0.998 (5th to 95th
percentile 0.87 to 1.14). That is a reconstruction, not a measurement,
and anything timed from this table inherits it. The table has no spray
flag, so nothing in chapter 28b depends on it.

The Cessna table's ratio has a wide spread (0.50 to 1.10 for the 5th to
95th percentile) around a good median: its device had clock faults that
the package documents.

## The application map

The AT-802 package includes the application map the aircraft's own
system drew: 102 polygons, 160 ha in all, median width 24.4 m.

- 91 % of the table's spray-on fixes lie inside a polygon; 2 % of its
  spray-off fixes do.
- Spray-on distance in the table x the polygon width gives 149 ha
  against the map's 160 ha.

The package says the map and the table cover different recording
windows, so they are not expected to match exactly. The map is the
system's own drawing of where it sprayed, not a measurement of dose.

## Expectations recorded beforehand

I1 exact: right. I2 doubtful for the two whole-second tables: right for
A, wrong for B (B passes, with 135 repeated times against 41,916). I3
met except where direction is a heading: it failed only on table A, for
the clock reason above.

## Not done yet: replay and video

A replay shows where and how these aircraft flew. Two things about that
are the owner's call and are left open:

- The package asks that raw tracks and identifiable locations be kept
  out of public demonstrations until reuse rights are reviewed.
- The records come from accident investigations, several of them fatal.

## Reproduce

    python3 tools/check_flight_import.py /path/to/Chapter28_public_data

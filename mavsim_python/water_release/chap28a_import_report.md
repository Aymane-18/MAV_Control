# Chapter 28a: seven real recorder tables imported, checked and replayed

All seven recorder tables of the chapter 28 data package (public NTSB
docket exhibits) were read with the reader of chapter 27c and checked for
consistency. Plan: `chap28a_plan.json`, committed first. This step covers
import and numerical consistency first, then a replay of three of the
records.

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

## The replay

Three records are replayed: the AT-802 (with its application map), the
AT-402B and the AT-502B of the 2024 flow log. Rules, set beforehand in
the plan:

- Only spraying work: blocks that contain spraying, from 30 s before the
  first spray-on to 30 s after the last spray-off.
- The last spraying block of every record is left out whole.
- Positions are stored as metres from the middle of the kept track. No
  latitude, longitude, date, clock time or registration is stored.
- Altitude is relative to the median while spraying. Height above ground
  was not recorded; the replay puts the ground 3 m under the lowest
  spraying and says so on screen.

| | AT-802 | AT-402B | AT-502B |
|---|---|---|---|
| rows kept / total | 3,930 / 6,865 | 1,314 / 3,328 | 10,810 / 15,966 |
| spray runs kept | 76 | 24 | 65 |
| speed while spraying | 72 m/s | 66 m/s | 61 m/s |
| typical run length | 819 m | 816 m | 755 m |
| R1 track rebuilt from speed and direction, median error per run (limit 2 %) | **4.1 %, not met** | 0.3 %, met | 1.2 %, met |
| R2 lane spacing, median | 23.4 m against 24.4 m on the map, met | 19.1 m | 18.4 m |
| altitude while spraying, 5th to 95th percentile | -7 to +13 m | -3 to +5 m | -7 to +6 m |

The 2018 AT-502B was added afterwards so that chapter 28b can be shown in
the same 3D world. It is a single block, so its last spray run and
everything after it are left out instead (rule added to the plan before
the track was built). Nine runs kept; track rebuilt to 3.0 % of a run
(rows 0.4 s apart), reported without a mark.

**R1 fails on the AT-802.** Its log has one fix a second and whole-second
times, so the start and end of each 10-second run are each uncertain by
up to a second of flight (about 70 m in 800 m). The 5 Hz logs rebuild
their runs to about 1 %. The expectation recorded beforehand (met for
all three) was wrong for this log.

**R3, footprint of the AT-802 (no mark).** Sweeping the map's 24.4 m
width along the spray-on track covers 96 ha; the 71 map
polygons that touch the kept blocks cover 104 ha. 99 % of the
rebuilt area lies inside the map and 92 % of the map inside the
rebuilt area. The rebuilt area is 8 % smaller, within the 15 % expected;
the shortfall is at the ends of runs, where one fix a second cuts each
run short.

The altitude spread while spraying is terrain plus GPS altitude error
plus pilot; without ground elevation it cannot be turned into a height
above the crop, which is what the spray model needs.

## What this does and does not validate

Validated: the importer, the clock rules, the coordinate conversion, and
that flag, track and application map tell the same story. Not validated:
the aircraft dynamics (nothing is simulated here), release height, flow
calibration, or anything on the ground.

The records come from accident investigations. Nothing here concerns or
shows those events: the last spraying block of each record is excluded.

## Reproduce

    python3 tools/check_flight_import.py /path/to/Chapter28_public_data
    python3 tools/build_replay_tracks.py /path/to/Chapter28_public_data
    python launch_files/chap28a/mavsim_chap28a.py

# Chapter 27: a variable-rate pass, from the flight to the deposit

A variable-rate aircraft changes its spray rate as it crosses the zones of
a prescription map. At 65 m/s a zone of 81 m lasts 1.2 s, so where the new
rate lands depends on every delay between the aircraft's true position and
the drops reaching the ground. This chapter builds that chain and tests
the parts of it for which measurements exist.

- Code: `water_release/variable_rate.py`
- Plan, frozen before any run: `water_release/chap27_plan.json`
- Data: `water_release/agri/thomson_at402b_variable_rate.json`
- Test: `tools/test_variable_rate.py`; results `chap27_results.json`,
  figure `chap27_variable_rate.png`
- Demo and video: `launch_files/chap27/`

## What was built

| stage | what it does |
|---|---|
| flight | a point-mass aircraft at constant thrust with a height hold, through a wind that may change along the track; gives position, ground speed and height |
| receiver | position fixes at a fixed rate, each late by a latency |
| controller | at each fix, looks ahead by the lead time, reads the prescription, commands flow = rate x swath x ground speed |
| boom flow | follows the command after a delay with a first-order lag; a zero command shuts it off |
| spray | each bit of flow lands along the track by a throw distribution from the spray model of chapters 24 and 25 |

The spray model is the one fixed at the end of chapter 24, with the mixed
boom of chapter 25. Nothing in it was changed.

## The data, and what it cannot show

Thomson, Smith and Hanks (2009) and Thomson et al. (2010) tested a
variable-rate system on an Air Tractor 402B. The extracts hold flow
against time for two passes, integrals for six passes, the position of
spray onset for fifteen passes, and zone integrals from a later test.

They hold nothing about the flight: no trajectory, attitude, height or
wind speed. They hold no deposit amounts. **The flight model and the
amount laid on the ground are therefore not validated in this chapter.**
The roadmap called it flight-dynamics-coupled prediction; the coupling is
built and exercised, but only the controller, the flow and the onset
position are compared with measurements.

## Results against the pass marks

| check | pass mark | result | |
|---|---|---|---|
| A, flow response, fitted on one pass and tested on the other | RMS error at most 10 % of the mean command; area ratio within 2 points | RMS 12.9 %; area ratio 0.996 against 1.017 measured (2.1 points) | not met |
| B, rate-change timing from 5 Hz fixes alone | mean absolute error within a factor of two of 3.50 % | 0.93 % | not met |
| C1, spray onset with the quoted receiver latency, nothing fitted | mean within 6.4 m of measured, both directions | 26.9 m early against 3.8 m late (east-west); 14.7 m early against 2.8 m late (north-south) | not met |
| C2, one delay fitted on the east-west day, north-south day predicted | within 6.4 m of -2.8 m | -3.9 m | met |
| D, zone errors of the 2008 test with the lag of A (not blind) | sign right in 6 of 8, mean difference at most 4 points | 8 of 8; 3.4 points | met |

The flight model passed its own checks with known answers (it holds trim
exactly; a step headwind of 5 m/s leaves the ground speed unchanged at
first and raises the airspeed by 5 m/s, which then bleeds off).

## What each result means

**A.** The fit on the first pass gives a delay of 0.01 s and a time
constant of 0.065 s. On the second pass the model is too slow and too low
in the first zone (RMS there 73 L/min): the measured flow overshoots its
command, which a simple lag cannot do. The paper notes the same
difference between the two passes and puts it down to the pump starting
from rest. Both parts of the pass mark are missed narrowly. The
expectation recorded beforehand (pass, with the misfit at the start) was
wrong about the verdict and right about the place.

**B.** Fixes five times a second, with nothing else, give a timing error
of 0.9 % on average, centred on zero, with a range of -5.0 to +1.4 %. The
six measured passes average 3.5 %, with a mean of -3.0 % and a range of
-9.1 to +1.4 %. So the fix interval explains about a quarter of the
timing error and none of its bias. This was expected. The logged commands
show zones lasting 1.0 to 1.4 s where 1.2 s was due; something beyond
regular 5 Hz sampling makes the rate changes irregular, and the data do
not say what.

**C1.** With the lead of 0.5 s the authors set, and only the delays that
can be accounted for, the model starts the spray 15 to 27 m before the
boundary. In the field it started 3 to 4 m after. This was expected. The
budget, in seconds:

| | |
|---|---|
| lead set by the authors | 0.50 |
| mean wait for the next fix | 0.10 |
| flow delay and rise to a visible deposit | about 0.04 |
| throw of the spray (0.5 m at the leading edge) | about 0.01 |
| delay still needed to match the field, fitted in C2 | 0.41 |
| of which the latency quoted for this receiver could cover | -0.07 (east-west), +0.12 (north-south) |

The throw is small: the model's drops land a median 1.8 m ahead of where
they left the boom. Height (2 to 4.6 m) and crosswind (1 to 5 m/s) move
the result by less than half a metre.

**C2.** One delay of 0.41 s, fitted to the ten east-west passes, puts the
north-south passes at -3.9 m against -2.8 m measured. This says little:
the two days differ by 1 m, and the paper already found no difference
between directions. The model's spread from pass to pass is 3.7 m, from
the fix interval alone, against 6.9 and 5.4 m measured.

**D.** Zone by zone, a lag makes the first zone come up short and the zone
after a step down come out over. The published errors show that pattern
and the model reproduces its signs in all eight zones, at about half the
size in the first zone (-7 % against -17 %, -5 % against -8 %). This check
was not blind: the pattern had been estimated by hand while designing it.

## What-if runs (not compared with data)

Share of the prescribed length within 10 % of its rate, four zones at
65 m/s, with the delay of C2:

| | |
|---|---|
| fixes at 5, 10, 20 Hz | 88, 92, 93 % |
| dead reckoning between 5 Hz fixes | 93 % |
| lead 0.3, 0.4, 0.5, 0.6, 0.7 s | 73, 81, 88, 92, 88 % |
| zones of 40, 81, 162 m | 76, 88, 94 % |

- A lead of 0.6 s does better than 0.5 s in the model, which matches the
  spray being 3 to 4 m late in the field.
- Flying into a 5 m/s headwind or tailwind part way along a pass changes
  the ground speed by only 1.5 m/s over the next kilometre, because the
  aircraft keeps its momentum. Holding the flow instead of following
  ground speed then costs 1 to 2 % of rate. The larger effect of wind is
  between passes flown upwind and downwind, where ground speed differs by
  twice the wind.
- A steady 3 m/s wind along the track moves the median landing point from
  1.8 m ahead of the release to 2.4 m behind it (headwind) or 6.6 m ahead
  (tailwind).

## Corrections made during the work

Both are recorded in the plan file.

1. The first launch stopped in the spray runs on a missing field. No spray
   result had been produced; A, B and D had run and stand.
2. The first complete run showed an 8 % ripple in the deposit along the
   track. It was numerical (each time step dropped whole into one cell)
   and was removed. C1 and C2 moved by 0.2 m or less and their verdicts
   did not change. The what-if numbers above are from the corrected run.

## Limits

- No measurement of the flight or of the amount on the ground.
- The 0.41 s delay is fitted, not explained. It stands for whatever lies
  between the true position and the logged command.
- The flow model is a lag. It cannot overshoot, and it treats a start from
  rest like any other step.
- Rate changes in the field are more irregular than regular 5 Hz fixes
  make them.
- Drop size is held fixed while the boom pressure changes with rate
  (67 to 268 kPa between 28 and 56 L/ha).
- Aircraft mass, boom length, height and wind are assumed.

## Follow-up

Chapter 27b (`chap27b_report.md`) repaired the dead-reckoning extrapolation
(no reported number changed), looked into the flow miss (mostly timestamp
resolution: 5.2 % without the samples where the command changes) and into
the 0.41 s delay (direction-independent, upstream of the logged command,
still fitted).

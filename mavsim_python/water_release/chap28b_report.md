# Chapter 28b: a flow model built on one aircraft and tested on another

Two Air Tractor 502B spray recorders, six years apart, each logging the
flow the controller asks for, the flow it reports, and a spray flag. A
model of the reported flow was built on the 2024 aircraft, frozen in a
commit (`chap28b_plan.json`), and then run once on the 2018 aircraft.

**Result on the 2018 aircraft: three of four marks met.** The model beats
both simpler models and gets volume and steady flow right. Its overall
error (14.3 %) is above the limit set beforehand (12.1 %): the second
aircraft's flow comes up more slowly than the model expects.

## The data, and what it cannot show

| | 2024 aircraft | 2018 aircraft |
|---|---|---|
| role | development | test |
| rows | 15,966 | 514 |
| spray-on intervals | 69 | 10 |
| rows while spraying | every 0.2 s | every 0.2 to 0.8 s, mostly 0.4 s |
| steady flow | 370 L/min | 320 L/min |
| required litres per metre, variation | 0.93 % | 0.43 % |

Public NTSB docket exhibits, as packaged in the chapter 28 data set. They
are convenience samples from incident investigations; nothing is inferred
about the incidents. Stored in the repository without positions.

What these logs cannot show:

- **The meter.** "Applied" is the recorder's own channel, without a
  calibration. Agreement with it is agreement with the recorder.
- **A prescription change.** Required litres per metre vary by under 1 %
  in both logs: the flow follows ground speed at a constant rate per
  hectare. Nothing here tests a variable-rate map.
- **The 0.41 s of chapter 27.** That delay sits between position and
  command; these logs start at the command.
- **Anything on the ground.**

This is a retrospective test. Both files were visible, and before the
plan existed three summary facts about the 2018 log had been printed
while testing the reader (listed in the plan under "disclosure"). No
model was run on it before the freeze, and the marks were set from the
2024 results.

## The model

Target flow = gain x required flow while the valve is open. The valve
opens a short delay after the flag goes on and closes a short delay
after it goes off. At opening the target is raised by a surge that dies
away. The flow follows the target with a first-order lag. The recorder
reports the mean flow since its previous row.

Frozen values: gain 0.997, opening delay 0.03 s, closing delay −0.01 s,
lag 0.07 s, surge 59 % dying away over 0.14 s.

Four structures were compared within the 2024 log (blocks 1-2 to fit,
3-4 to check). They differ by less than 0.3 points on the check blocks
(7.0 to 7.3 %), so the choice among them is weakly supported.

Two simpler models for comparison, neither fitted here:

- **Required while on:** the required flow whenever the flag is on.
- **Chapter 27 lag:** delay 0.01 s, lag 0.065 s, from the AT-402B trace.

## Results on the 2018 aircraft

| mark, set beforehand | result | verdict |
|---|---|---|
| P1 RMS error lower than both simpler models | 14.3 % against 17.9 % (chapter 27 lag) and 26.3 % (required while on) | met |
| P2 RMS error at most 1.5 x the 2024 value (12.1 %) | 14.3 % | **not met** |
| P3 total volume within 2 %; per window at most 3 % on average | −1.3 %; 1.3 % | met |
| P4 steady spraying within 3 % on average | 1.1 % | met |

RMS errors are a share of the steady flow, over all rows from 1 s before
each flag-on to 2 s after each flag-off (336 rows in 10 windows).

| | 2024 (built on) | 2018 (test) | 2018, 90 % interval |
|---|---|---|---|
| this model | 8.1 % | 14.3 % | 13.8 to 14.9 |
| chapter 27 lag | 9.1 % | 17.9 % | 17.2 to 18.6 |
| required while on | 12.9 % | 26.3 % | 25.1 to 27.5 |
| start-up only, this model | 20.1 % | 28.3 % | |
| shut-off only, this model | 14.4 % | 25.4 % | |
| steady spraying, this model | 2.0 % | 1.1 % | |
| total volume, this model | −0.1 % | −1.3 % | |

Intervals come from resampling the ten windows 2000 times. The gain over
the chapter 27 lag is 3.1 to 4.1 points and over required-while-on 10.8
to 13.1 points; neither interval includes zero. Ten windows from one
flight are not ten independent trials, so the intervals are narrower
than the truth.

![flow on the 2018 aircraft](chap28b_flow.png)

## What each result means

**Volume and steady flow carry over.** In steady spraying the reported
flow sits within about 1 % of the required flow on both aircraft, and
the sprayed volume per run is predicted to within 3 % in every one of
the ten windows (−0.2 to −2.9 %). All ten are slightly low: the model
under-predicts by about 1 % in steady flow on this aircraft, where it
over-predicted by 0.3 % on the first.

**Start-up does not carry over.** On the 2024 aircraft the flow is at
full value within 0.3 s and overshoots. On the 2018 aircraft it takes
about 0.6 to 1 s and does not overshoot. The frozen model, with its fast
rise and surge, is wrong for the first two or three rows of every
window. Fitting the same structure to the 2018 log itself gives 4.3 %
with a lag of 0.17 s and almost no surge. So about 10 of the 14.3 points
are the cost of carrying the valve behaviour from one aircraft to the
other; the structure itself is adequate.

**Why P2 failed.** Partly the slower valve, partly the rows: the 2018
log has rows 0.4 s apart, so each start and stop is a larger share of
the scored rows than in 2024. The mark did not allow for that; it stays
as set.

**The gain over the simpler models is real but is mostly the meter
rule.** All three models have the same steady flow. The difference is in
the rows at start and stop, where reporting the mean since the previous
row matters more than the valve constants.

## Also reported, without a mark

- **Thomson AT-402B traces (chapter 27, Figs 6 and 7).** RMS as a share
  of mean flow: this model 9.5 and 13.3 %; chapter 27 lag 7.4 and 11.1 %;
  required-while-on 9.2 and 7.8 %. The frozen model is the worst of the
  three on that aircraft, and on Fig 7 no lag at all does best. This
  agrees with chapter 27b: those traces are limited by where the command
  change falls within a 0.1 s sample, not by valve dynamics. (Fig 6 is
  what the chapter 27 lag was fitted to. The normalisation here differs
  from chapter 27's, so 11.1 % here is the 12.9 % there.)
- **Zero-flow windows in 2024.** Two windows holding three intervals at
  the start of block 3 report no flow at all with the flag on. They were
  excluded by the rule in the plan. With them included the 2024 error is
  23.9 % and the volume error +5.1 %. The model cannot know the boom was
  not delivering; neither can any model that sees only the flag.
- **Blank states.** The 2018 log has none; carrying them forward in the
  2024 log changes its RMS from 8.1 to 8.2 %.

## Expectations recorded beforehand

| expectation | outcome |
|---|---|
| P3 and P4 met | right |
| P2 met | **wrong**: 14.3 % against 12.1 % |
| P1: clearly better than required-while-on | right |
| P1: against the chapter 27 lag, probably not distinguishable | **wrong**: better by 3.1 to 4.1 points |
| Start-up and shut-off errors larger than in 2024 | right |

## Limits

- One flight each. The valve constants of one aircraft do not describe
  another; a start-up model needs per-aircraft constants or a measured
  valve.
- The reported flow is not an independent measurement.
- Rows 0.2 to 0.4 s apart cannot resolve a lag of 0.07 s; the frozen lag
  and surge are what best fit the 2024 rows, not measured valve
  properties.
- Nothing here bears on variable-rate accuracy or on where spray lands.

## Reproduce

    python3 tools/fit_flow_2024.py
    python3 tools/test_flow_transfer.py
    python3 launch_files/chap28b/mavsim_chap28b.py

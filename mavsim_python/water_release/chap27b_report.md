# Chapter 27b: four repairs, and every affected benchmark run again

An outside review of the repository found four faults. All four were real.
This chapter repairs them, runs the affected benchmarks again against
their original pass marks, and adds automated tests so the faults cannot
come back unnoticed. The plan (`chap27b_plan.json`) was committed before
any rerun. Nothing in the spray model was retuned.

**Outcome: no verdict changed.** Every check that was met is still met and
every check that was not met is still not met. One what-if result of
chapter 26 was an artefact and is withdrawn.

## The four faults and what was done

| fault | cause | repair |
|---|---|---|
| Airborne share of −0.196 % in chapter 24h (impossible) | The release step was not stretched to fit the pass, so a nominal 100 m pass released over 98.6 m; and "airborne" was worked out as a remainder from ground strips that also collect drops released outside the strip being counted | The release step now divides the pass exactly. A second accounting follows the same drops from release to where they end (`fate_by_release`): landed in the swath, landed elsewhere, not landed. The shares sum to one by construction |
| Back-and-forth passes in a crosswind (chapter 26) | The pattern of every other pass was mirrored whole, wind displacement included, as if the wind turned round with the aircraft | The reversed pass is simulated with the wind fixed over the ground. `overlap` refuses a back-and-forth request without a reversed-pass pattern |
| Flow response at 12.9 % against a 10 % mark (chapter 27) | Not a fault in the code; investigated before any more fitting, see below | No parameter added. The 10 % mark stands as not met |
| Dead reckoning read positions it could not have had (chapter 27) | Between fixes the controller's extrapolation used the simulated position at the present instant | It now carries the last fix forward at the last measured ground speed and reads nothing newer |

## Reruns against the original pass marks

Before and after, same scripts, same marks. Reruns are kept apart in
`water_release/chap27b/`; the original result files are untouched.

| chapter | check | mark | before | after | verdict |
|---|---|---|---|---|---|
| 24f (vortex decay only) | seven marks | each as in 24f | 4 of 7; Fritz reduction 43.0 % downwind, 93.3 % on the tower | 4 of 7; 43.3 %, 93.3 % | unchanged |
| 24g | 2009 markers within a factor of two | 4 of 5 | 3 of 5 | 3 of 5 | not met, unchanged |
| 24g | 2008 card diameters within one sd | as planned | 8 of 9 | 8 of 9 | met, unchanged |
| 24h | AT-802 downwind deposition against AGDISP | within a factor of two (8.0-32.0 % and 5.4-21.6 %) | 42.3 % and 38.8 % | 42.2 % and 38.6 % | not met, unchanged |
| 24h | fall in downwind deposit, boom 75 to 65 % | AGDISP 32.6 % | 8.5 % | 8.5 % | not met, unchanged |
| 24h | Fritz downwind level and reduction | as planned | 35.0 and 11.1 %; reduction 68.3 % | 34.6 and 11.0 %; 68.3 % | met, unchanged |
| 25 | A flow shares, B composite spectrum | as planned | met | met | unchanged |
| 25 | C field stations within a factor of two | as planned | 6 of 9 | 6 of 9 | met, unchanged |
| 25 | D far/near shape | as planned | 0.147 (field 0.157) | 0.147 | met, unchanged |
| 26 | A overlap algorithm | exact cases | met | met | unchanged |
| 26 | B survey of five aircraft | within 25 % | 5 of 5 | 5 of 5 (same swaths) | met, unchanged |
| 26 | C boom pair ratio | 0.625 measured | 0.68 | 0.68 | met, unchanged |
| 27 | A flow lag on the pass held back | RMS 10 % | 12.9 % | 12.9 % | not met, unchanged |
| 27 | B rate-change timing | 3.5 % | 0.9 % | 0.9 % | not met, unchanged |
| 27 | C1 onset, nothing fitted | −3.8 / −2.8 m | 26.9 / 14.7 m early | same | not met, unchanged |
| 27 | C2 onset after one fitted delay | second day | −3.9 against −2.8 m | same | met, unchanged |
| 27 | D zones of the 2008 test | as planned | met | met | unchanged |

Not rerun, as the plan states: chapters 24a to 24e and the rejected
variants of 24f (model stages that were superseded), and 24i (a diagnosis
without pass marks).

Corrected in chapter 27c: the AT-802 row first described the mark as
"within 10 points" of efficiency. The frozen mark is the factor of two on
downwind deposition shown above; the verdict was always computed with it.

## Mass accounting (24h)

The negative airborne share is gone. The largest change is where the
fault was found:

| case | airborne before | after (original definition) | after (same drops followed) |
|---|---|---|---|
| Fritz, drift-reducing nozzle | −0.196 % | 1.18 % | 1.16 % |
| Fritz, reference nozzle | 21.99 % | 23.04 % | 23.09 % |
| AT-802, boom 75 % | 1.56 % | 1.96 % | 2.07 % |
| AT-802, boom 65 % | 1.31 % | 1.71 % | 1.82 % |

The two accountings agree to about 0.1 point, and efficiencies moved by
0.2 to 1.2 points. The disagreement with AGDISP on the AT-802 cases
(56 % against 83 % in the swath) is not an accounting effect.

## Crosswind and flying pattern (26)

Withdrawn: "back-and-forth drops to 12.3, 11.5, 11.3 m in a crosswind of
1, 2, 3.6 m/s". With the wind fixed over the ground the reversed pass
lays the same pattern, displaced the same way, as the forward pass:

| crosswind | racetrack | back-and-forth, before | back-and-forth, corrected |
|---|---|---|---|
| 1 m/s | 21.75 m | 12.25 m | 21.75 m |
| 2 m/s | 21.75 m | 11.5 m | 21.75 m |
| 3.6 m/s | 21.75 m | 11.25 m | 21.75 m |

The reversed pass is a separate simulation with its own random draw; its
pattern correlates 0.998 with the forward one. A steady crosswind
therefore moves the whole field's deposit downwind (3.0, 5.8, 9.9 m) but
does not by itself make back-and-forth flying less even than racetrack.
This holds for a symmetric aircraft and a steady wind; propeller swirl or
a changing wind would break it and neither is tested. The three checks of
chapter 26 never used a crosswind in back-and-forth mode and are
unaffected. The chapter 26 video shows no crosswind and stands.

## Flow response (27, check A)

The traces are sampled every 0.1 s and the command changes somewhere
inside a sample. That alone explains most of the miss:

- At the samples where the command changes, the measured flow has already
  moved between 7 % and 82 % of the way. A valve cannot do both with one
  lag; the command changed at different instants within those samples.
- One sample, the start-up at 0.4 s, carries 70.5 % of the squared error
  (the reviewer's figure, reproduced).
- Leaving out the five change samples, the RMS error is 5.2 %.
- If each change is allowed its own time within its sample (up to 0.1 s
  earlier), the RMS error is 4.0 %. This is a bound, not a model: it uses
  five free numbers.
- The best single lag fitted to the held-back pass itself gives 4.7 %, with
  a delay of −0.05 s. A negative delay is a timestamp offset, not a valve.
- Start-up is not consistent between the two passes: after settling, the
  first zone sits 2.6 % under the command on one and 8.6 % over on the
  other. That is pump and regulator behaviour the data cannot pin down
  with two traces.

Conclusion: the 10 % mark is still not met and stays reported so. The
miss is mostly timestamp resolution, not valve dynamics, and two traces
at 0.1 s cannot support a start-up model. No parameter was added.
Needed to settle it: flow and command logged on one clock at 20 Hz or
better, with pressure.

## Dead reckoning (27)

After the repair the share of the field within 10 % of the prescribed
rate with dead reckoning is 93.2 %, the same as before to the digit
shown. At a steady ground speed the present position and the position
carried forward from the last fix are the same thing, so the fault had no
effect on these runs. It would matter wherever ground speed changes
between fixes.

## The 0.41 s delay

What the data allow (`chap27b/delay_investigation.json`):

- The command leads by 0.5 s and the spray still starts 3.5 m late on
  average over the 15 passes. The whole chain therefore lags by 0.55 s.
- The model already contains 0.17 s of that (flow lag, throw, fix
  interval, onset threshold). About 0.4 s is left over.
- The flow traces are timed against the logged command and show 0.01 to
  0.1 s. So the remainder lies before the logged command: receiver
  latency and controller processing.
- The papers quote a position latency of 7.9 m on one heading and −4.5 m
  on the other for this receiver. That predicts a 12 m difference in
  mean onset error between the two days. The measured difference is 1.0 m
  the other way, with a standard error of 3.3 m: 3.4 to 4.1 standard
  errors away, whichever sign convention is used. The quoted
  direction-dependent latency is not seen in these passes.

So: a direction-independent delay of about 0.4 s upstream of the command
fits both days; the published latency figures do not. Which part is
receiver and which is controller cannot be separated without position
against time. The source of the quoted latency (Smith and Thomson, 2005)
has not been read. The 0.41 s remains a fitted number.

## Regression tests

`python3 -m pytest -q tests/test_spray_regression.py` (14 tests, a
few seconds). They cover: the release spans the pass and each step
carries the same volume; shares by release sum to one and none is
negative; back-and-forth is refused without a reversed pattern; a wind
displacement is not mirrored on the return pass; dead reckoning reads
nothing newer than the last fix and equals the true position at constant
speed; the lag fit recovers a known lag; the deposit has no ripple and
conserves volume; a zero command leaves no tail.

## Expectations recorded beforehand

| expectation | outcome |
|---|---|
| No verdict changes | right |
| Airborne by release small and positive | right (1.2 %) |
| Back-and-forth within 1.5 m of racetrack in a crosswind | right (equal) |
| Check A still not met; well under 10 % without the change samples | right (12.9 %; 5.2 %) |
| Dead reckoning unchanged at 93 % | right |
| The delay not resolved | right |

## Limits

- The reruns confirm the faults did not change any verdict. They do not
  make any failed check pass: the AT-802 disagreement with AGDISP, the
  2009 markers, the flow mark and the uncalibrated onset all stand.
- The crosswind result is for a steady, uniform wind and a symmetric
  aircraft.
- The flow and delay questions end at what two 0.1 s traces and 15 onset
  distances can show.

## Reproduce

    python3 tools/rerun_27b.py        # about 3 hours on 4 cores
    python3 tools/delay_27b.py
    python3 -m pytest -q tests/test_spray_regression.py

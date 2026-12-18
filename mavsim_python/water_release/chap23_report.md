# Chapter 23: predicting the cloud

> **Correction.** The evaporation rate in the model was twice the correct
> value when this report was written. Everything was re-run after the fix.
> Where a number here differs from `evaporation_correction.md`, that file is
> right. In short: the ground pattern is unchanged, the model now loses even
> less liquid than measured, and two spectra in the 23.3 sweep now pass.

Chapter 22 asked how long a line a drop lays, and answered it by fitting models to the drop tests. This chapter asks a
different question with a different method: can the cloud, and the pattern it leaves, be predicted from published physics
alone? It depends on chapter 22 only for its data (the drop tests) and for the fitted model it is measured against.

## 23.1 The cloud from first principles

Plan: water_release/chap23_cloud_plan.json (frozen in commit 99d5196 before the model was run on any drop; the whole-load
variant used here added in caf7594 before it was scored). The model follows the load from the tank to the ground: it leaves
at the measured flow as a liquid mass, is decelerated and flattened by drag, breaks when the Bond-number clock of Simpkins &
Bales (1972) runs out, becomes drops drawn from the gamma distributions Legendre (2024) measured for ligament, bag-rim and
bag-film breakup, and those drops fall with Clift-Gauvin drag through the wind, evaporating as they go. **No constant in it
is fitted to any ground-pattern data**; they come from the papers listed at the end.

Two checks it had to pass before it saw a drop. Terminal speeds against Gunn & Kinzer: within 3 % on average over 0.5-3 mm,
which is why the Liu deformation factor Denner adds was dropped (21 % low in free fall, being calibrated for spray just after
breakup). And breakup times, which come out at 0.6-0.9 s, against the B-17 and PB4Y2 film studies
Honeywell (1973) reports.

What the model says happens over the 24 drops: the mass breaks 0.8 s after release, 218 ft above the
ground, and the drops land over a strip 480 ft wide on average.

| on the 24 low-viscosity gum-study drops (247 line lengths) | RMS log error | within a factor of 2 | thin lines (<= 1) | dense lines (2-4) |
|---|---|---|---|---|
| cloud model, coverage on 5 ft cells (nothing fitted) | 0.40 | 92 % | 0.30 (bias -0.09) | 0.71 (bias -0.19) |
| cloud model, coverage on 15 ft cells (nothing fitted) | 1.15 | 81 % | 1.31 (bias -0.79) | 1.90 (bias -1.31) |
| chapter 22d, fitted on 75 table rows and 21 maps | 0.66 | 85 % | 0.28 (bias +0.16) | 1.19 (bias +0.72) |

On 5 ft cells the first-principles model is **better than the fitted one** (0.40 against 0.66, 92 % against 85 % within a factor of 2), having been told nothing about drop tests. The pre-registered bar (no worse than 1.2 x the fitted
model) is met.

**Three things to read with care.**

1. *Resolution matters as much as the physics.* A "line length" is the length where coverage reaches a level, and coverage
depends on the area you average over. On the 15 ft cells that match the study's own 4.6 m cup spacing the same model scores
1.15, and its dense lines come out 1.3 in the log too short.
The 5 ft cell was fixed earlier, for reading the report maps in chapter 22c, so it was not chosen to flatter this result; but
the gap between the two is as large as the gap between models, and a line length is not a resolution-free quantity.

2. *An earlier version of this section reported the dense lines as twelve times too long.* That was Monte-Carlo noise: with
9 000 simulated drops the few drops per cell made spurious dense cells, and taking the maximum across the track picked them
up. The number of drops was raised until the answer stopped moving (100000 per drop).

3. *A second correction.* The drop radii were being drawn mode by mode, so each 0.05 s slice of the release was given drops
from a single breakup mode instead of a mixture (fixed in commit 5a11eb2). The numbers above are after the fix; before it
the model scored 0.47 on 5 ft cells instead of 0.40, and the patterns were wider.

Share reaching the ground: measured 37-79 %, model 67-87 %, RMS 17 points, and the model
evaporates 26 % on average. That is already an upper bound, since it treats every drop as isolated while
Denner notes the spray core sits near saturation, and it still cannot reach the big measured losses. Denner found the same on
an AG600 test: 41 % recovered, 4-18 % explained by evaporation, the rest left to wake entrainment. **How much of a load
reaches the ground is the one thing none of these models predicts.** Sections 23.2 and 23.3 go after it.

## 23.2 Where the rest of the load goes: the wake and the finite grid

Plan: water_release/chap23_wake_plan.json (commit 3a206ee, frozen before either stage was run). Neither stage is fitted: the
grid is documented, the vortex model is classical lifting-line theory, the aircraft figures are published specifications.

**Stage A, the grid only catches part of the pattern.** The cups cover 2,010 x 225 ft, and the model's patterns are
223 to 728 ft wide, so
some liquid lands beyond them and is counted as lost. Counting only what falls inside that rectangle:

| predicted share reaching the ground | RMS error (points) | bias (points) |
|---|---|---|
| everything that lands (23.1) | 17.0 | +11.6 |
| only what lands on the cup grid | 26.3 | -16.5 |
| with the wake, everything that lands | 17.9 | +13.0 |
| with the wake, on the cup grid | 25.1 | -16.2 |

The grid cut swings the error from too much landing to too little: it overshoots. What sits between the two is the width of
the pattern, and the model throws too much liquid too far sideways in a crosswind.

**Stage B, the wing-tip vortices.** For this aircraft at this weight and speed the trailing pair carries a circulation of
about 88 m2/s, sits 17 m apart and sinks at 0.8 m/s, giving about 1.4 m/s of downwash on the centreline. Adding it changes
almost nothing:

| line lengths | RMS log error | within a factor of 2 |
|---|---|---|
| 23.1 model, 5 ft cells | 0.402 | 92 % |
| with the wake, 5 ft cells | 0.467 | 89 % |
| 23.1 model, 15 ft cells | 1.151 | 81 % |
| with the wake, 15 ft cells | 1.279 | 80 % |

A timing error in the wake was found and fixed after this section was first written (the vortex age was counted from the
start of the release instead of from when each part of the load left the aircraft, so later parts met the wake up to 4 s
late). The table above is after the fix; the numbers moved in the second decimal and the conclusion did not.

**Both stages fail their pre-registered bar** (recovered-share error under 10 points with the line lengths no worse than
0.47). The useful conclusion is a negative one: for an airtanker this size the wake vortices are too weak to lose a third of
a load. Their induced speeds are around 1 m/s against fall speeds of 4-8 m/s for the drops that carry the volume.

## 23.3 What spectrum would the breakup have to produce?

Plan: water_release/chap23c_spectrum_plan.json (commit 7a4eb11). This is a diagnostic, not a test: it asks the inverse
question, what the breakup would have to produce for the model to match, and it is swept against data already seen.

The tension it was built to resolve: finer spray loses more liquid (the model lands too much) but drifts further and widens
the pattern (the model is already too wide). A plain change of scale cannot help both.

| spectrum | measured share bracketed | mean width (ft) | bias, all that lands | bias, on the grid | RMS log (5 ft) |
|---|---|---|---|---|---|
| scaled x0.5 | 1/24 | 409 | -26.6 | -43.9 | 1.19 |
| scaled x0.7 | 7/24 | 434 | -7.6 | -31.7 | 1.37 |
| scaled x1.0 | 17/24 | 461 | +11.6 | -16.5 | 1.53 |
| scaled x1.4 | 15/24 | 480 | +23.6 | -2.9 | 1.61 |
| scaled x2.0 | 10/24 | 497 | +30.5 | +7.6 | 1.62 |
| scaled x3.0 | 4/24 | 503 | +34.3 | +12.8 | 1.57 |
| mist 0.10 + scaled x1.0 | 12/24 | 454 | +4.2 | -21.1 | 1.58 |
| mist 0.10 + scaled x2.0 | 13/24 | 483 | +21.2 | +0.4 | 1.68 |
| mist 0.20 + scaled x1.0 | 8/24 | 454 | -3.1 | -25.6 | 1.37 |
| mist 0.20 + scaled x2.0 | 16/24 | 483 | +12.0 | -6.6 | 1.46 |
| mist 0.35 + scaled x1.0 | 5/24 | 454 | -14.0 | -32.4 | 1.03 |
| mist 0.35 + scaled x2.0 | 7/24 | 483 | -1.8 | -16.9 | 1.10 |
| mist 0.50 + scaled x1.0 | 1/24 | 454 | -24.9 | -39.1 | 0.68 |
| mist 0.50 + scaled x2.0 | 4/24 | 483 | -15.4 | -27.1 | 0.73 |

Pass mark: bracketed >= 18/24 in the sweep, then RMS log (5 ft) <= 0.60 at 100 000 drops. Passing: **none**. No spectrum reached
18/24, so nothing went forward to the 100 000-drop stage. (The 5 ft errors in that table are inflated by the sweep's
lower sampling: the chapter 23.1 spectrum scores 1.53 there against 0.40 at full sampling, so read the table's columns
against each other, not against 23.1.)

The sweep does what it was built to do: it shows the trade is real and that no single spectrum escapes it. Making the
spray finer (x0.5, x0.7) brings the landed share down to the measured level but pushes the share caught by the cups far
too low, because the extra fine drops drift off the grid. Making it coarser (x1.4 to x3) fixes the grid but lands far too
much. A fine mist helps, because mist evaporates without widening the landed pattern, but not enough: the best balance of
the two biases, mist 0.20 + scaled x2.0, still misses on both sides, and the best bracketing of all fourteen is the
**published spectrum itself** (scaled x1.0, 17/24).

That is the result, and the plan said in advance what to conclude from it: the drop-size distribution is not the missing
piece on its own. Three sections have now each removed a candidate (the wake, the grid, the spectrum), which leaves the
crosswind behaviour of the fine fraction: the model puts far too much liquid far downwind, and a spectrum change cannot
fix that without breaking the volume balance. Settling it needs a measurement nobody has published, of drop sizes in a
full-scale release.

## 23.4 From the flown trajectory to the ground

Plan: water_release/chap23d_trajectory_plan.json (commit 4fad555). **A simulation study: no measurements exist of where a
small UAV's water lands, so nothing in this section is validated.** It has the same standing as chapter 21.

Sections 23.1 to 23.3 land an airtanker's load from a prescribed flight: straight, level, constant speed. Chapter 21 flies
the Ranger 2400 through a water release in the closed loop and shows the aircraft reacting to it, but its water never
reached the ground: the two were not connected. `water_release/jet_release.py` connects them. At every time step of the
chapter 21 simulation it emits the water leaving the tank at the outlet, with the aircraft's velocity plus the jet's,
turned by the aircraft's attitude, and hands the drops to the same `cloud_model.fly` the rest of this chapter uses. The
load-breakup stage of 23.1 does not apply to a 4 mm jet, so drop sizes come from the largest drop the airflow lets survive
(critical Weber number 12, Hinze 1955); the mean size taken from it is an assumption, and every case below was repeated
with it halved and doubled.

Each release (IDF_DS lap 90, from 85 m at 11.4 m/s, wind 1.1 m/s) was landed three ways: from the aircraft's own simulated flight (A), from the
keep-the-water flight with the same release (B: same autopilot and path, no reaction), and from straight level flight
continued from the moment the valve opens (C: what 23.1 assumes).

| release | lasts | aircraft leaves the keep-the-water path by | line on the ground | shift A from B | overlap A,B | shift A from C | overlap A,C | two seeds of A |
|---|---|---|---|---|---|---|---|---|
| jet down (4 mm, 0.2 MPa) | 6.2 s | 3.3 m | 53 m | 0.5 m | 0.97 | 0.9 m | 0.52 | 0.97 |
| gravity dump (3 cm door) | 1.3 s | 0.0 m | 15 m | 0.0 m | 1.00 | 0.5 m | 0.95 | 0.98 |
| jet aft (4 mm, 0.2 MPa) | 8.4 s | 51.6 m | 36 m | 10.4 m | 0.60 | 11.7 m | 0.23 | 0.97 |

**The aircraft's reaction to the release does not move the water.** For the downward jet the aircraft departs from the
keep-the-water path by 3.3 m, and the pattern moves 0.5 m on a 53 m line: an overlap of 0.97, the same as two random seeds of one case. The gravity dump is over in
1.3 s, before the aircraft has left its path. So for the releases chapter 21 can model, feeding the reaction
back into the ground pattern changes nothing measurable.

**The path the aircraft is actually flying does.** The autopilot was in a gentle turn on this leg, about 3 m of sideways
travel in 70 m. The water follows that curve; the straight-flight assumption lays it along the tangent instead, and by the
end of the downward-jet release the two lines are 4 m apart. The centroid moves only 0.9 m, but the line is
about 2 m wide, so the overlap falls to 0.52, below the 0.8 the plan set. (That overlap is
counted on 2 m cells, which is strict for a line this narrow.) The flown trajectory matters, then, through where the
aircraft is and where it is heading, not through its reaction to letting the water go.

**The backward jet is a different case.** There the aircraft leaves its path by 52 m and the line on the ground is
36 m long instead of 80 m, an overlap of 0.60. But chapter 21 already flags this release as
taking the aircraft outside the envelope its model was fitted on, so this is a description of what the simulation does, not
a prediction.

| drop-size assumption | jet down: overlap A,B / A,C | gravity dump | jet aft |
|---|---|---|---|
| half the assumed size | 0.96 / 0.58 | 1.00 / 0.95 | 0.63 / 0.32 |
| as assumed | 0.97 / 0.52 | 1.00 / 0.95 | 0.60 / 0.23 |
| double | 0.98 / 0.64 | 0.98 / 0.71 | 0.55 / 0.21 |

The readings above hold across the assumed drop sizes: the reaction never matters for the downward jet or the dump, and
the backward jet always does.

![trajectory to ground](chap23_trajectory.png)

### Sources used in this chapter

| source | what was taken |
|---|---|
| Simpkins & Bales (1972), J. Fluid Mech. 55, 629 | breakup clock t* = 65 B^-1/4, onset at t* ~ 1, mass drag C_D 2.5 |
| Honeywell / Swanson (1973), High Altitude Retardant Drop Mechanization Study, Contract 26-2888 | acceleration-driven breakup, tenfold flattening of the mass, breakup times from B-17 and PB4Y2 films, Gunn & Kinzer terminal speeds |
| Legendre (2024), via Denner (2026), arXiv 2603.11855 | drop sizes: gamma distributions, k 4.7 / 4 / 11 with mean radii 339 / 669 / 319 um |
| Clift & Gauvin (1971); Beard & Pruppacher (1971); Stull (2011) | drop drag, Sherwood number, wet-bulb temperature |
| Prandtl lifting-line theory (textbook) | the trailing vortex pair of 23.2 |
| Hinze (1955), AIChE J. 1, 289 | critical Weber number for the largest stable drop, 23.4 |
| Amorim (2011) Parts I and II, Int. J. Wildland Fire 20, 384 and 394 | tank exit speed and initial jet radius; drop conditions; a fitted model reaches 90 % within a factor of 2 |
| USDA FS NTDP 1351-2802 (2017), Gum-Thickener Study | the 24 low-viscosity drops tested here, and the 2,010 x 225 ft cup grid |

![cloud model](chap23_cloud.png)

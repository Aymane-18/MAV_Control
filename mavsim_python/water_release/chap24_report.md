# Chapter 24: agricultural application

> **Correction.** The evaporation rate in the model was twice the correct
> value when this report was written. Everything was re-run after the fix.
> Where a number here differs from `evaporation_correction.md`, that file is
> right. In short: every chapter 24 number moves towards the measurements and the
> same three criteria of 24b still fail.

*Section 24c at the end re-tests everything with turbulence and a wind
profile added; it changes none of the outcomes below.*

**Status: tested against three fixed-wing field sources. The first test
(24a, below) meets its pre-registered pass mark. The two that followed (24b,
at the end of this file) do not.** The effect of drop size on drift is
reproduced in both; the width of the ground deposit and the effect of release
height are not.

## Why this chapter follows chapter 23

Chapter 23 predicted an airtanker's ground pattern from published physics and
beat the fitted model of chapter 22 (RMS log error 0.40 against 0.66). It then
eliminated three candidate explanations for the liquid that never reaches the
ground: the aircraft wake (23.2), the finite test grid (23.2) and the
drop-size spectrum (23.3). What is left is the crosswind behaviour of the fine
fraction, and firefighting drop tests cannot settle it: they record only the
share of liquid the cups caught.

Agricultural application can, because spray drift is measured downwind of the
swath. The physics is the same once the liquid is airborne, so only the
release stage changes.

## The model

`water_release/spray_boom.py` replaces the cascading load with a boom of
nozzles, each emitting at `sqrt(2P/rho)`, the orifice hydraulics of chapter
20. The drops are flown by `cloud_model.fly`, the same function chapter 23
tested (drag, evaporation, wing wake); it was extracted from the chapter 23
code and checked to give bit-identical results.

The drop sizes are an input. Here they are a Rosin-Rammler volume distribution
drawn through the measured Dv10 and Dv90 of each nozzle set. Dv50 and the
volume below 100 um are not used to build it, so they check it:

| | Dv50 measured | Dv50 from the fit | below 100 um measured | from the fit |
|---|---|---|---|---|
| reference (fine) | 108.7 um | 104.6 um | 43.9 % | 46.7 % |
| drift-reducing (coarse) | 335.3 um | 333.5 um | 3.0 % | 2.6 % |

On the 14 spectra available (these two and the 12 of Fritz & Hoffmann 2016)
the Dv50 error averages +2.9 % (worst 9.9 %) and the error in the volume below
100 um averages +0.3 points (worst 2.8).

## The test

Fritz, Hoffmann, Bagley & Hewitt (2011), aerial treatments: an Air Tractor
402B at 58 m/s and 3 m height, a fine reference nozzle set and a coarse
drift-reducing set, five replicates each. They measured dye deposited in the
swath, deposited 0-20 m downwind, and caught on a tower 50 m downwind. Data:
`water_release/agri/fritz2011_aerial.json`. Plan: `water_release/chap24_plan.json`.

The authors recovered only 15-62 % of the dye they sprayed. They therefore
distrust their absolute values and base their conclusions on the reduction in
drift given by the coarse nozzle, on the three replicates they consider valid.
The plan takes the same quantity as the primary result.

Pass mark, fixed beforehand: both modelled mean reductions inside the field
mean +- 1 SD.

Two disclosures. First, the outcome tables were in the material supplied for
this chapter, so they were seen before the plan was written; every modelling
choice comes from the paper or was declared before the model was run on these
cases, and nothing is fitted. Second, the plan was amended once, after a
low-resolution run and before the full one (see "Amendment").

## Result

200,000 simulated drops per run, each replicate at its own wind, temperature
and humidity. `tools/test_spray_field.py`, figure `chap24_field.png`.

| drift reduction, coarse vs fine | field (reps 2-4) | this model | AGDISP (in the paper) | pass band | in band |
|---|---|---|---|---|---|
| deposited 0-20 m downwind | 56.8 +- 31.0 % | 36.3 +- 17.9 % | 74.9 % | 25.8 - 87.8 | yes |
| airborne at the 50 m tower | 76.1 +- 18.5 % | 92.5 +- 1.0 % | 99.3 % | 57.6 - 94.6 | yes |

Both are in band, so the pass mark is met. How much that is worth differs
between the two rows.

**Airborne drift at 50 m: robust.** The model says the coarse nozzle cuts it
by 92-93 %, and that figure does not move in any sensitivity run (92.2 to
93.3). It sits near the top of the field band, between the field mean and
AGDISP. The absolute values are also of the right size: the model puts
20-28 % of the fine spray and 1.5-1.9 % of the coarse spray through the tower
plane on the valid replicates, against 9-21 % and 0.8-3.6 % measured.

**Deposit 0-20 m downwind: in band, but not robust.** The field band is wide
(three replicates: 90.7, 29.8 and 50.0 %), and the model's answer depends
strongly on aircraft details the paper does not give:

| run | downwind reduction | tower reduction |
|---|---|---|
| as planned (boom 0.75 span, 3,000 kg, wake on) | 36.3 % | 92.5 % |
| no wing wake | 76.9 % | 93.3 % |
| boom 0.65 of span | 57.4 % | 92.8 % |
| boom 0.85 of span | 6.4 % | 92.2 % |
| mass 2,500 kg | 45.8 % | 92.7 % |
| mass 3,500 kg | 24.6 % | 92.2 % |

Two of these (boom 0.85, mass 3,500 kg) fall outside the pass band. The reason
is physical: with a longer boom or a stronger wake the wingtip vortex throws
coarse drops outboard as well, and they land just beyond the swath edge, where
this measurement is taken. So the model passes on the planned assumptions, but
it cannot be said to predict this number until boom length and aircraft mass
are known.

## What does not agree

- **In-swath deposit.** The model lands 66-77 % of the fine spray and about
  96 % of the coarse spray in the swath; the field found 16-23 % and 29-35 % on
  the valid replicates. Most of that gap is the poor dye recovery the authors
  report, and the two cannot be separated with this dataset.
- **Against AGDISP at its own conditions** (1.3 m/s, 28.5 C, 81 % RH): AGDISP
  gives downwind deposition of 35.4 % (fine) and 8.9 % (coarse) and airborne
  drift of 2.96 % and 0.02 %. This model gives 6.9 % and 4.6 % on the ground
  0-20 m downwind (plus 1.2 % and 0.2 % beyond), and 24.6 % and 1.8 % through
  the tower plane. The two models split the off-target liquid differently:
  AGDISP puts it on the ground, this model keeps it airborne. The quantities
  are not defined identically (AGDISP's deposition is integrated further
  downwind), but that does not explain a difference this size. The likely
  cause is what this model leaves out: turbulence and the wind profile near
  the ground, both of which bring fine drops down sooner. The field tower
  values (9-21 % fine) lie between the two models.
- **Replicate 1**, which the authors discard, was flown with the wind almost
  along the track. The model then sends nothing to the tower; the field still
  caught 9.1 % of the fine spray there. A steady uniform wind cannot reproduce
  that; a wind that varied in direction during the pass could.

## Amendment

The first low-resolution run caught nothing at the tower: the model's fine
drops evaporated completely within about 15 m. The study measures a dye, not
water, and the tank mix held 0.25 % of a non-volatile adjuvant; a real drop
shrinks to a residue that keeps drifting with all its dye. The model was
changed to stop evaporation at that residue and to count the dye each drop
started with. This was done after seeing a run, so it is recorded as a
correction and not as part of the frozen plan. The pass mark, the drop sizes,
the aircraft assumptions and the sensitivity runs were not changed, and the
amendment was committed before the full run.

## What this means for chapters 22 and 23

The drop-flight physics of chapter 23, unchanged, reproduces how much a
coarser spray reduces drift from a real aircraft, with drops five to ten times
smaller than an airtanker's. That supports using it for the fine fraction. It
also sharpens the open question from 23.2: here the wing wake matters a great
deal for where drops land near the swath edge, while for the airtanker drops
it was negligible. The difference is drop size and release height (3 m against
30-60 m), not the wake model.

## Limits of 24a

One study, one aircraft, three valid replicate pairs, wind below 3 m/s. Not
modelled: the wind profile, turbulence, the crop canopy, the propeller wash.
Wingspan, mass and boom length are assumed. The demo script
(`launch_files/chap24/mavsim_chap24.py`) and the video still use an
illustrative drop-size spectrum, not one of the measured ones.

---

# Chapter 24b: two more fixed-wing studies

**Status: the model fails both.** Three of the five pass marks are missed.
The model was not changed between 24a and 24b and has not been changed since.
Plan: `water_release/chap24b_plan.json` (committed before any run). Script:
`tools/test_spray_field_b.py`. Figure: `chap24b_field.png`.

## What was and was not tested

The reference collection holds several more field studies. Most are of
multirotor drones (Ahrens & Wegener 2026, Butler-Ellis et al. 2025 and the
drone datasets). Those sprays are driven down by rotor downwash at walking
speed; this model has a fixed-wing wake only, so running it on them would
test nothing, and they were left out. Huang & Thomson (2011) reports
significance tests but no deposit values. That leaves two usable fixed-wing
sources.

## A. Spray Drift Task Force aerial studies

A Cessna Ag Husky, four passes 13.7 m apart, 4.4 m/s crosswind. The deposit
curves are published only as figures; the test uses what the 1997 summary
states in words, at the 23 m station. Drop sizes: Rosin-Rammler through each
treatment's median and its volume below 141 um. The volume below 105 um was
held back as a check: 7.9 / 17.7 / 2.7 % from the fit against 7.8 / 17.6 /
2.0 % published.

| quantity | stated | model | pass band | result |
|---|---|---|---|---|
| fine spray / control spray | 2.0 | 2.06 | 1.33 - 3.0 | pass |
| release at 6.7 m / at 2.4 m | 2.5 | 7.9 | 1.67 - 3.75 | **fail** |
| control deposit, % of the application rate | 7.5 | 4.5 | 3.75 - 15 | pass |

Also reported: deposit at 7.6 m over deposit at 23 m is 6.1 in the model
against about 3.5 stated; the coarse spray gives 0.67 of the control
("substantially less" stated); the longer boom gives 1.18 times the shorter
("slight decrease with the shorter boom" stated). The model sends 13 % of the
control beyond the field edge onto the ground and leaves another 10 %
airborne; the summary states 8 % leaving the field.

Sensitivity: the drop-size ratio holds everywhere (2.0 to 2.4). The height
ratio fails everywhere (5.9 to 12.7). The control level moves with wind speed
from 1.8 % (3.4 m/s) to 7.7 % (5.4 m/s).

## B. Martin & Latheef (2024), Thrush 510G

Shape of the ground deposit at twelve stations, treatment without vortex
generators. Only the median drop size (203 um) is published; the spread was
taken from the same nozzle body in 24a.

| quantity | measured | model | pass band | result |
|---|---|---|---|---|
| correlation of the two profiles | - | 0.34 | at least 0.8 | **fail** |
| deposit at 20 m / at the swath edge | 0.35 | 0.04 | 0.17 - 0.69 | **fail** |

The model puts its peak 10 m inside the swath, under the aircraft. The field
found nothing in the upwind half of the swath, a peak 5 m beyond the downwind
edge, and a fifth of the peak still arriving 20 m out. No sensitivity run
changes this except removing the wake, which reaches r = 0.83 but makes the
tail worse (0.01).

Post hoc, and not part of the plan: the paper does not say where the aircraft
flew relative to the marked swath. Sliding the model profile 10 m downwind
raises the correlation to 0.80, but the 20 m ratio is still 0.08 against
0.35. So an unknown flight line could explain the position of the peak. It
cannot explain the width.

## What the three tests say together

The same defect shows in all of them, in three different forms:

- 24a: against AGDISP, this model keeps fine spray airborne that AGDISP puts
  on the ground.
- 24b-A: the deposit falls off too steeply with distance (6.1 against 3.5),
  and raising the release height changes it far too much.
- 24b-B: the measured deposit is several times wider than the model's.

In this model every drop of a given size released at a given point follows
the same path. In the field, turbulence and the wind's increase with height
spread those paths out: some fine drops are brought down early, which widens
the ground deposit and reduces what stays airborne. That is the most likely
single cause, and it is the two things listed under "not modelled" since 24a.
It is a hypothesis, not a finding: no test here isolates it.

*Added after 24c: this hypothesis was tested and is wrong. See the last
section of this file.*

What survives: the effect of drop size. A coarser spray reduces drift by the
right amount in 24a (tower) and in 24b-A (2.06 against 2.0), with measured
spectra and nothing fitted. What does not survive: the absolute shape of the
ground deposit near the swath, and the effect of release height.

## What this means for chapters 22 and 23

Chapter 23's drops are five to ten times larger and its 5 ft-cell agreement
stands on its own test. But the leading suspect for its missing liquid was
the fine fraction in a crosswind, and 24b shows this model does not yet
place that fraction correctly. The next step, if one is taken, is a
turbulent-dispersion and wind-profile term in `cloud_model.fly`, frozen
before these three datasets are looked at again, and then re-tested on all
of chapters 23 and 24.

---

# Chapter 24c: wind profile and turbulence added, and everything re-tested

**Status: the explanation offered at the end of 24b was wrong.** Adding a
logarithmic wind profile and surface-layer turbulence to the drop flight
changes almost nothing. The two failures of 24b remain, the pass of 24a
remains, and chapter 23 gets slightly worse.

This was not a blind test: every dataset had been seen and the 24b failures
prompted the change. What was fixed beforehand, in
`water_release/chap24c_plan.json`, was the formulation (log profile; standard
neutral surface-layer velocity variances; Lagrangian time scale 0.5 z /
sigma_w with Csanady's correction for falling drops), every constant, and the
original pass marks. Nothing was adjusted afterwards. Script:
`tools/retest_turbulence.py`; results: `chap24c_results.json`.

| test | quantity | measured / stated | without | with | pass band | result |
|---|---|---|---|---|---|---|
| 24a | reduction, 0-20 m downwind | 56.8 +- 31.0 % | 36.3 | 34.3 | 25.8 - 87.8 | pass |
| 24a | reduction, 50 m tower | 76.1 +- 18.5 % | 92.5 | 92.0 | 57.6 - 94.6 | pass |
| 24b-A | fine / control | 2.0 | 2.06 | 1.88 | 1.33 - 3.0 | pass |
| 24b-A | high / low release | 2.5 | 7.9 | 8.3 | 1.67 - 3.75 | **fail** |
| 24b-A | control deposit, % of rate | 7.5 | 4.5 | 3.9 | 3.75 - 15 | pass (barely) |
| 24b-B | profile correlation | - | 0.34 | 0.30 | at least 0.8 | **fail** |
| 24b-B | deposit at 20 m / at edge | 0.35 | 0.04 | 0.01 | 0.17 - 0.69 | **fail** |
| 23.1 | RMS log error, 5 ft cells | - | 0.402 | 0.478 | - | slightly worse |
| 23.1 | share within a factor 2 | - | 92 % | 89 % | - | slightly worse |
| 23.1 | recovery error (points) | - | 17.0 | 16.8 | - | unchanged |

Roughness three times larger or smaller moves none of these across a pass
mark. In chapter 23 the model still lands 74 % of the load on average against
62 % measured.

## Why it does so little

The friction velocity in these cases is 0.1 to 0.3 m/s, so the vertical
velocity fluctuation is 0.15 to 0.4 m/s. A 200-300 um drop released at 3 m
reaches the ground in two or three seconds, pushed down by the wing's
downwash as well as its own weight, and a drop falling through the eddies
feels each one only briefly. Ambient turbulence has neither the strength nor
the time to spread the deposit. The smallest drops do respond, but they were
already leaving the swath.

## What the failures now point to

With ambient turbulence ruled out, the width of the Thrush deposit and the
strong height effect have to come from the air the aircraft itself disturbs,
or from how the test was flown:

1. **The aircraft's own near wake.** The model has an idealised vortex pair
   and nothing else: no propeller slipstream, no fuselage and boom wake, no
   turbulence inside the vortices. In 24a the result near the swath already
   depended strongly on the wake, and removing the wake is the only change
   that improved the Thrush correlation (0.83). The wake model is the weakest
   part of the near-swath prediction.
2. **Where the aircraft flew.** The Thrush paper does not give the flight
   line relative to the marked swath; 10 m of offset accounts for the
   position of the peak but not for the width.
3. **Wind that varies during a pass.** The measured standard deviations in
   the Thrush table are large, and a mean over five passes in a shifting wind
   is wider than any single pass. The model flies one pass in a steady wind.

These are candidates, not findings. None has been tested.

## Where chapter 24 stands

- Reproduced in two independent datasets, with measured drop sizes and
  nothing fitted: how much a coarser spray reduces drift.
- Not reproduced: the shape of the ground deposit near the swath, and the
  effect of release height.
- Ruled out as the cause: ambient turbulence and the wind profile.

The wind profile and turbulence stay in the code as an option (`abl=` in
`cloud_model.fly`), off by default, so that every earlier result in chapters
23 and 24 is reproduced exactly as published.

---

# Chapter 24d: the wake repaired, and the Thrush trial as it was flown

**Status: mixed. The repaired wake is the more correct model, it fixes where
the Thrush deposit sits, and it does not fix the two things that were
failing. One criterion that passed now fails by a small margin.**

All numbers in this section use the corrected evaporation
(`evaporation_correction.md`); "old wake" means the corrected model with the
wake as it was. Plan: `water_release/chap24d_plan.json`, committed before any
run. Script: `tools/retest_wake.py`. Figure: `chap24d_retest.png`.

## What was wrong and what was changed

An external review pointed out that the wake held its vortex pair at a
minimum height of pi b / 8 from the first instant. For a release at 2.4-3 m
that put the vortices about 5 m up, above the aircraft that shed them, while
a 6.7 m release started at the right height. The pair also had no ground
images and stayed fixed while the crosswind carried the spray past it.

The repair is the classical one and has no free constant: two point vortices
released at the boom height together with their mirror images below the
ground, each moving with the velocity the other three induce, and the whole
system carried at the crosswind speed. The pair now sinks a little, stalls
above the ground and spreads sideways (for the Thrush: from 5.7 m to 10 m
half-spacing in 5 s, at 2.7-3 m height). The old wake remains the default in
the code so that earlier results can be reproduced.

## Stage 1: the wake alone

| test | quantity | measured / stated | old wake | repaired | pass band | result |
|---|---|---|---|---|---|---|
| 24a | reduction, 0-20 m downwind | 56.8 +- 31.0 % | 49.7 | 43.7 | 25.8 - 87.8 | pass |
| 24a | reduction, 50 m tower | 76.1 +- 18.5 % | 93.9 | 93.8 | 57.6 - 94.6 | pass |
| 24b-A | fine / control | 2.0 | 2.17 | 2.25 | 1.33 - 3.0 | pass |
| 24b-A | high / low release | 2.5 | 5.9 | 6.1 | 1.67 - 3.75 | **fail** |
| 24b-A | control deposit, % of rate | 7.5 | 7.0 | 3.7 | 3.75 - 15 | **fail** (was pass) |
| 24b-B | profile correlation | - | 0.38 | 0.61 | at least 0.8 | **fail**, better |
| 24b-B | deposit at 20 m / at edge | 0.35 | 0.12 | 0.04 | 0.17 - 0.69 | **fail**, worse |

What improved. The Thrush deposit no longer peaks under the aircraft: the
peak moves from 10 m inside the swath to its downwind edge (measured: 5 m
beyond it), and the correlation rises from 0.38 to 0.61. In 24a the absolute
deposits move towards the measurements: the fine spray landing in the swath
drops from 67-77 % to 41-51 % (measured 16-23 %, with poor dye recovery).

What did not. The release-height ratio is unchanged (6.1), so the artificial
difference between the low and high cases in the old wake was not the cause
of that failure. The deposit still falls off too steeply with distance, and
more so than before: 7.6 m over 23 m is 7.6 against about 3.5 stated, and the
control deposit at 23 m falls just below its band.

Sensitivity. 24a: boom 0.85 of span gives 15.5 % downwind reduction, outside
the band; the other three runs stay inside. 24b-A: the height ratio fails in
every run (5.2 to 6.8). 24b-B: the correlation stays between 0.50 and 0.64.

## Stage 2: the Thrush trial as the paper reports it

On top of stage 1: the 34 nozzles at the listed, asymmetric positions (both
orientations, since the paper does not say which wing was downwind), and each
of the five passes at its own wind speed and direction, averaged as the
paper's table is.

| run | correlation | peak at | 20 m / edge |
|---|---|---|---|
| repaired wake only | 0.61 | 0 m | 0.04 |
| + nozzle layout, as listed / mirrored | 0.56 / 0.60 | -5 / 0 m | 0.07 / 0.04 |
| + per-pass winds | 0.57 | 0 m | 0.05 |
| + both, as listed / mirrored | 0.54 / 0.58 | -5 / 0 m | 0.07 / 0.05 |
| measured | - | +5 m | 0.35 |

Neither detail matters. The nozzle layout and the pass-to-pass wind
variation are not what makes the measured deposit wide.

## Reading

The plan asked whether the remaining discrepancy is wake physics or how the
trial was flown. The answer from these runs:

- **Not how the trial was flown.** Stage 2 changes nothing.
- **Partly the wake.** Putting the vortices where they belong moves the
  deposit to the right place.
- **Mostly something else.** In all three datasets the model's deposit dies
  away too quickly beyond the swath. The field finds a third of the edge
  deposit still arriving 20 m out; the model finds a twentieth. The same
  defect makes the 23 m station too sensitive to release height. Ambient
  turbulence (24c), the evaporation rate, the wake position, the nozzle
  layout and the wind variation have now each been tested and none supplies
  the missing spread.

What is left untested is in the plan's own list of omissions: mixing inside
the aircraft's wake (propeller slipstream, turbulence in and around the
vortices, the wake of the fuselage and boom), and vortex decay. A second
possibility is that the drops in flight are finer than the wind-tunnel
spectra say. Neither can be separated with the data in hand, and further
changes judged against these same three datasets would amount to fitting.

## Where chapter 24 stands after 24d

- Holds in two independent datasets, through every correction: how much a
  coarser spray reduces drift (2.25 against 2.0 stated; tower reduction 94 %
  against 76 +- 18 % measured).
- Does not hold: how fast the ground deposit falls off beyond the swath, and
  with it the effect of release height.
- The repaired wake is the better model on physical grounds and should be
  used for new work (`Wake(..., ground_effect=True, crosswind=...)`). The
  videos and the numbers in sections 24a-24c were made with the old one.

---

# 24e: numerical checks, and a baseline for further work

An external review asked that the numbers be shown to be free of numerical
artefacts before any more physics is added. Plan frozen in
`chap24e_plan.json` before the runs; target, less than 5 % variation.

## What was changed in the code

- **Ground impact.** A drop that crosses the ground during a step is now
  backed along that step to z = 0, and the crossing-plane position is
  interpolated the same way (`impact_interp=True`).
- **Tracer accounting.** `spray()` returns the fate of the tracer: landed,
  left the domain downwind, still airborne. The three sum to 1 in every run.
- **One configuration.** `water_release/physics_config.py` holds the wake
  model, the time step, the drop count and the impact option. The field
  tests, the interactive demo and the video scripts all read it. The demo
  (`launch_files/chap24/mavsim_chap24.py`) had been left on the old wake and
  is corrected.

## Convergence (`tools/convergence_spray.py`, `tools/convergence_uniform_step.py`)

| Varied | Result |
|---|---|
| Drop count 100k / 200k / 400k | within 5 % |
| Random seed (3 seeds) | within 5 % |
| Early time step 0.04 to 0.005 s | within 5 % |
| Impact interpolation on / off | less than 3 % |
| Late time step 0.2 to 0.02 s | **not converged** |

The late step (0.1 s, used once the drops had slowed) was too coarse. The
control deposit at 23 m went 4.36, 3.79, 3.36, 3.03 % of rate as the late
step went 0.2, 0.1, 0.05, 0.02 s. With one step throughout:

| Quantity | 0.02 then 0.1 s (24d) | 0.01 s | 0.005 s | 0.01 against 0.005 |
|---|---|---|---|---|
| Fritz: reduction downwind, % | 43.3 | 40.2 | 39.2 | +2.5 % |
| Fritz: reduction at tower, % | 95.0 | 94.0 | 93.9 | +0.2 % |
| Fritz fine nozzle past the tower, % | 31.0 | 24.7 | 24.7 | +0.3 % |
| Task Force: control at 23 m, % of rate | 3.79 | 3.14 | 3.20 | -2.0 % |
| Task Force: fine / control | 2.25 | 2.15 | 2.03 | +5.9 % |
| Task Force: high / low release | 6.04 | 6.68 | 6.51 | +2.7 % |
| Task Force: 7.6 m / 23 m | 7.37 | 8.77 | 8.52 | +2.9 % |

A single 0.01 s step is adopted. One quantity, the fine/control ratio, sits
at 5.9 %, just outside the 5 % target; it is a ratio of two small deposits.

## Baseline with the converged settings

All three field tests re-run with the repaired wake, impact interpolation,
0.01 s step and 200 000 drops. Pass marks unchanged from 24a and 24b.
Outputs: `chap24_baseline_a.json/.png`, `chap24_baseline_b.json/.png`. The
published results of 24a-24d are left as they were.

| Criterion | Model | Reference | Pass |
|---|---|---|---|
| Fritz: reduction downwind 0-20 m | 35.6 +- 13.8 % | 56.8 +- 31.0 % | yes |
| Fritz: reduction at 50 m tower | 93.3 +- 2.1 % | 76.1 +- 18.5 % | yes |
| Task Force: fine / control at 23 m | 2.15 | 2.0 | yes |
| Task Force: high / low release | 6.68 | 2.5 | no |
| Task Force: control at 23 m, % of rate | 3.1 | 7.5 | no |
| Thrush: correlation of profile | 0.59 | at least 0.8 | no |
| Thrush: deposit at 20 m / edge | 0.04 | 0.35 | no |

Other numbers from the same runs:

- Fritz reference nozzle past the tower, valid replicates: 20.9, 31.9,
  26.9 % modelled against 20.7, 8.9, 8.8 % measured. The model sends too
  much fine spray to the tower in two of three.
- Fritz in-swath deposit: 38-50 % modelled against 16-43 % measured for the
  reference nozzle, 86-89 % against 24-35 % for the coarse one. The measured
  recovery is low; this was already noted in 24a.
- Fritz sensitivity: boom at 0.85 of semispan gives a downwind reduction of
  0.1 %, outside the band; without the wake it is 82.6 %. The downwind
  reduction depends strongly on the wake and the boom length.
- Thrush without any wake: correlation 0.86, which would pass. The wake, as
  modelled, makes the profile worse here.
- Task Force without any wake: control 8.4 % of rate (stated 7.5), high/low
  5.2.

## Reading

- The failures are not numerical. Refining the step makes them slightly
  worse, not better.
- The coarse late step had been overstating the fine spray reaching the
  Fritz tower by about a quarter.
- Two of the "no wake" runs agree with the field better than the wake runs.
  This is not a reason to drop the wake (the Fritz downwind reduction then
  leaves its band, 82.6 %). It says the wake's effect on the spray is too
  strong or lasts too long as modelled, which is what vortex decay and
  wake turbulence would change. That is the subject of 24f.

---

# 24f: missing wake physics, one term at a time

Plan frozen in `chap24f_plan.json` before the runs. Each term is run alone
against the 24e baseline on ten runs (Fritz valid replicates, both nozzles;
Task Force control, fine, high; Thrush with a 50 m tower). Pass marks
unchanged. Script: `tools/retest_physics.py`; results:
`chap24f_results.json`, `chap24f_retest.png`.

## The terms

| Term | Constant | Status |
|---|---|---|
| Vortex decay, Gamma0 exp(-b t / s) | b = 0.56 m/s (AGDISP default in ground effect) | documented |
| Log wind profile with turbulence (24c) | Fritz wind at 2.5 m; Thrush z0 = 0.0078 m from its 2 m and 10 m winds | documented |
| Propeller swirl | strength from AGDISP defaults; lasting 1 s or 5 s | exploratory |
| Turbulence inside the wake | 0.1 or 0.3 of the local wake speed | exploratory |

The AGDISP manual gives default values but no equations, so the last two
have no documented constant and were run as brackets only.

## Result

| Variant | Fritz down / tower, % | TF fine/ctl | TF high/low | TF control, % | Thrush r | Thrush 20 m/edge | Passes |
|---|---|---|---|---|---|---|---|
| measured or stated | 56.8 / 76.1 | 2.0 | 2.5 | 7.5 | (0.8) | 0.35 | |
| baseline | 35.6 / 93.3 | 2.15 | 6.68 | 3.1 | 0.59 | 0.04 | 3 |
| decay | 43.0 / 93.3 | 2.08 | 5.61 | 4.4 | 0.60 | 0.05 | 4 |
| wind profile | 36.8 / 92.5 | 2.04 | 6.53 | 3.3 | 0.42 | 0.06 | 3 |
| decay + wind profile | 43.2 / 93.0 | 2.23 | 7.37 | 3.4 | 0.47 | 0.05 | 3 |
| propeller 1 s | 37.6 / 93.3 | 2.09 | 5.86 | 3.7 | 0.61 | 0.04 | 3 |
| propeller 5 s | 38.3 / 92.7 | 2.19 | 6.13 | 3.6 | 0.60 | 0.03 | 3 |
| wake turbulence 0.1 | 50.9 / 92.8 | 2.17 | 4.90 | 4.6 | 0.58 | 0.08 | 4 |
| wake turbulence 0.3 | 53.3 / 91.9 | 1.91 | 4.06 | 5.9 | 0.61 | 0.08 | 4 |

Fresh checks (no pass mark):

| Variant | Fritz reference at tower, reps 2-4, % | Thrush tower 2 m / 5 m | Thrush tower 10 m / 5 m |
|---|---|---|---|
| measured | 20.7, 8.9, 8.8 | 0.79 | 0.66 |
| baseline | 20.9, 31.9, 26.9 | 1.17 | 0.00 |
| decay | 23.5, 35.1, 41.5 | 1.88 | 0.00 |
| wind profile | 17.0, 29.5, 28.0 | 1.95 | 0.00 |
| decay + wind profile | 21.4, 31.8, 37.6 | 2.11 | 0.02 |
| wake turbulence 0.1 | 14.5, 19.1, 24.1 | 2.87 | 0.01 |
| wake turbulence 0.3 | 12.7, 15.3, 20.3 | 2.14 | 0.21 |

## Reading

- **Vortex decay** helps a little, more than was expected beforehand (the
  plan recorded an expectation of little change). It brings the Task Force
  control deposit into band (4.4 %) and loses no passing criterion, so under
  the plan's rule it is adopted: `physics_config.VORTEX_DECAY_B = 0.56`. It
  makes the Fritz tower shares worse.
- **The measured wind profile** changes no verdict, makes the Thrush
  correlation worse (0.42) and, combined with decay, cancels the decay's
  gain on the Task Force level. It stays an option per study, since it needs
  each study's measurement height.
- **Propeller swirl**, as modelled, does almost nothing.
- **Turbulence inside the wake** is the only term that moves every weak
  number the right way: the Fritz downwind reduction (53 against 57
  measured), the Fritz tower shares, the height ratio (6.7 to 4.1), the
  control level (3.1 to 5.9 %), and spray reaching 10 m on the Thrush tower
  (0 to 0.21 of the 5 m value). It does not bring the height ratio or the
  Thrush profile into band at either setting. Its constant is not
  documented, so it is not adopted.
- **The tower is the clearest evidence.** The field finds two thirds as
  much spray at 10 m height as at 5 m, 50 m downwind of a 3 m release. The
  model, without turbulence in the wake, finds none. Something lifts or
  mixes the spray upwards that the model lacks. No variant reproduces the
  2 m / 5 m ratio either: the model's plume is always densest near the
  ground.
- **The Thrush ground profile does not respond to any term** (correlation
  0.42-0.61, deposit at 20 m at most 0.08 of the edge against 0.35). That
  failure is not explained by anything tried in 24c-24f.

## Where chapter 24 stands after 24f

- Four of seven criteria now pass with documented constants only (decay).
- Still failing: the release-height ratio, and both Thrush criteria.
- The pointer for further work is vertical mixing in the wake. The
  documented formulation was obtained afterwards and tested in the second
  part below.

# 24f, second part: the documented AGDISP turbulence, jet and swirl

The first part bracketed the propeller and wake-turbulence terms because no
constants were in hand. The AGDISP mathematical manual (MOD 6.0), the
Program WIND vortex study (MTDC 89-30) and the AGDISP 8.29 source were then
obtained. The addendum `second_part` in `chap24f_plan.json` was frozen
before any run of this part. It replaces the brackets by the documented
terms, each added on top of vortex decay:

- **ambient turbulence** with the log wind profile, q2 = 0.845
  [V(z_r)/ln(z_r/z0)]^2, eddy scale min(0.65 z, 0.6 r_vortex);
- **propeller jet turbulence**, q2 = 0.2034 u_axial^2;
- **propeller swirl** from the manual's Eq. 33 (tip swirl 6.1, 4.8 and
  10.9 m/s for the three aircraft).

What the documents also settled: AGDISP has no turbulence generated by the
vortices themselves, so the exploratory "wake turbulence" term of the first
part has no documented counterpart; and the decay constant is 0.56 +/- 0.32
m/s over 132 runs, three of the five aircraft being helicopters.

Two assumptions here are mine and not in the manual: the virtual origin of
the jet (placed so that the jet starts at the propeller radius), and the jet
axis being carried down by the vortex pair. AGDISP carries a variance about
a mean path; here each drop does a random walk with the same long-time
spread.

## Result

Same ten runs per variant, same pass marks.

| variant | Fritz downwind | Fritz tower | TF fine/ctl | TF high/low | TF control % | Thrush r | Thrush 20 m/edge | passes |
|---|---|---|---|---|---|---|---|---|
| measured | 56.8 | 76.1 | 2.0 | 2.5 | 7.5 | - | 0.35 | |
| decay (adopted in part one) | 43.0 | 93.3 | 2.08 | 5.61 | 4.43 | 0.60 | 0.05 | 4/7 |
| + AGDISP ambient | 42.0 | 93.1 | 2.10 | 7.13 | 3.46 | 0.47 | 0.06 | 3/7 |
| + propeller jet | 43.9 | 93.0 | 2.18 | 6.74 | 3.71 | 0.51 | 0.06 | 3/7 |
| + jet + swirl | 42.6 | 93.1 | 2.06 | 6.87 | 3.71 | 0.47 | 0.06 | 3/7 |

Fresh checks (not pass marks):

| variant | Fritz reference tower share, reps 2-4 (measured 20.7, 8.9, 8.8) | Thrush tower 2 m / 5 m (0.79) | 10 m / 5 m (0.66) |
|---|---|---|---|
| decay | 23.5, 35.1, 41.5 | 1.88 | 0 |
| + AGDISP ambient | 21.6, 31.7, 37.7 | 1.98 | 0.003 |
| + propeller jet | 22.4, 33.0, 38.7 | 2.06 | 0.004 |
| + jet + swirl | 21.9, 33.0, 38.8 | 2.35 | 0.004 |

## Reading

- **None of the three is adopted.** The rule was: the fullest variant that
  loses no criterion that decay alone passes. All three lose the Task Force
  control level (3.46, 3.71, 3.71 % against a lower limit of 3.75 %). The
  two with the jet miss by 0.04 points, which is inside the run-to-run
  noise, but the rule was fixed beforehand and no variant gains a
  criterion either, so there is nothing to weigh against it.
- **The loss comes from the wind profile, not from the turbulence.** The
  first part already showed that the log profile cancels the decay's gain
  on the Task Force level (3.4 %); ambient turbulence on top changes
  little, and the jet gives a little back.
- **Documented turbulence is far weaker than what the tower asks for.**
  Spray at 10 m on the Thrush tower goes from 0 to 0.004 of the 5 m value,
  against 0.66 measured. The exploratory term at 0.3 gave 0.21. The
  release-height ratio gets worse (5.6 to 6.7-7.1), not better.
- **Swirl, with the documented strength, still changes nothing** that the
  criteria see.
- The model therefore stays as after the first part: repaired wake with
  ground effect, vortex decay 0.56 m/s, wind as measured and uniform in
  height, no turbulence. `physics_config.make_model` and `describe` fix
  this for 24g and 24h.

## Where chapter 24 stands after both parts of 24f

- Four of seven criteria pass. Still failing: the release-height ratio and
  both Thrush criteria.
- The AGDISP formulation, as implemented here, does not explain the
  failures. Either this implementation differs from AGDISP in a way that
  matters (the random walk in place of the variance equations, the two
  assumptions above), or AGDISP would miss these data too. 24h, against
  published AGDISP numbers, is the test that can separate the two.

# 24g: two trials the model had not seen (Stoneville, Air Tractor 402B)

Plan frozen in `chap24g_plan.json` before the runs and before the second
part of 24f was known. Data transcribed in `agri/huang2011_stoneville.json`
(Huang & Thomson 2011). Run once with the model fixed at the end of 24f
(`physics_config.describe()`), 72 passes, `tools/test_stoneville.py`;
results in `chap24g_results.json`, figure `chap24g_stoneville.png`.

This is screening, not validation, as the plan says: the 2009 trial gives
only the lowest and highest marker at each station over fifteen runs, in a
concentration that cannot be converted to a deposit, and its flight speed
is not given; the 2008 trial gives only droplet sizes on cards.

## 2009: deposit beyond the swath edge

One scale factor is set inside the swath; the five stations beyond the edge
are the test. Model highest value over the fifteen runs, divided by the
highest measured marker:

| distance beyond edge, m | 4.6 | 15.2 | 22.4 | 29.9 | 44.2 | within x2 |
|---|---|---|---|---|---|---|
| 65 m/s (assumed speed) | 0.98 | 0.74 | 0.65 | 0.28 | 0.03 | 3 of 5 |
| 60 m/s | 0.97 | 0.94 | 0.46 | 0.25 | 0.05 | 2 of 5 |
| 70 m/s | 1.02 | 0.57 | 0.49 | 0.37 | 0.03 | 2 of 5 |

**Pass mark (four of five within a factor of two): not met.** The model is
right at the edge and to about 20 m, then falls away much faster than the
field: a quarter to a third of the measured value at 30 m, a few per cent
at 44 m. Caveat on the last station: the measured highest marker there
(1.86) is above those at 22 and 30 m (1.0, 0.8), so one run out of fifteen
carried an unusual amount that far.

This is the same defect the Thrush profile shows (deposit at 20 m and
beyond far too small) and the Thrush tower shows (no spray above 5 m at
50 m). Three independent datasets now agree that the model keeps too
little spray airborne beyond about 20 m.

## 2008: droplet size on the cards

| tip | angle | cards, um (sd) | released Dv50 | model on cards | within one sd |
|---|---|---|---|---|---|
| 4006 | 38 | 207 (46) | 247 | 256 | no |
| 4006 | 53 | 218 (69) | 240 | 238 | yes |
| 4006 | 23 | 294 (93) | 271 | 284 | yes |
| 4012 | 38 | 249 (56) | 263 | 256 | yes |
| 4012 | 53 | 273 (54) | 252 | 232 | yes |
| 4012 | 23 | 373 (157) | 288 | 278 | yes |
| 4020 | 38 | 266 (79) | 265 | 275 | yes |
| 4020 | 53 | 264 (67) | 258 | 267 | yes |
| 4020 | 23 | 415 (145) | 282 | 317 | yes |

**Pass mark (seven of nine within one standard deviation): met, 8 of 9;
rank correlation 0.68.** This is a weak pass, as the plan warned. The
modelled size on the cards stays within about 35 um of the released median,
so the test mostly confirms that the released spectra are reasonable and
that the model does not distort them on the way down. The cards at the
23 degree angle read 90-130 um coarser than both the atomisation model and
this model; that gap is in the paper itself.

## Reading

- One of two pass marks met, the weaker one.
- Nothing is changed on the strength of these results.
- The failure is informative: with the earlier Thrush results it narrows
  the open problem to far-field transport (beyond about 20 m downwind),
  not to the near-swath deposit, the nozzle spectra or the numerics.

# 24h: the model against published AGDISP predictions

Plan frozen in `chap24h_plan.json` before the runs. This compares two
models; it is not a validation against measurements. AGDISP itself could
not be run here: the reference numbers are AGDISP outputs printed by others
(`agri/agdisp_published_cases.json`, and the `agdisp` entry of
`agri/fritz2011_aerial.json`). Model fixed as at the end of 24f, run once,
14 runs, `tools/test_agdisp_cases.py`; results `chap24h_results.json`,
figure `chap24h_agdisp.png`.

Accounting as AGDISP defines it, in per cent of the active sprayed: landed
in the spray block (flight line +- half a swath), landed between the
downwind edge and 795 m, and still aloft.

## Part A: two AT-802 cases (AGDISP 8.28), crosswind 3.6 m/s

| | in block | downwind | airborne |
|---|---|---|---|
| **boom 75 %**, AGDISP | 83.0 | 16.0 | 1.01 |
| model, primary spectrum | 56.1 | 42.3 | 1.56 |
| model, Fine-to-Medium boundary | 49.5 | 48.1 | 2.42 |
| model, Medium-to-Coarse boundary | 62.5 | 36.6 | 0.85 |
| model, plane at canopy top | 67.1 | 32.1 | 0.85 |
| model, mass 4100 / 6100 kg | 54.2 / 57.5 | 44.4 / 41.0 | 1.48 / 1.56 |
| **boom 65 %**, AGDISP | 88.3 | 10.8 | 0.91 |
| model, primary spectrum | 59.9 | 38.8 | 1.31 |
| model, Fine-to-Medium boundary | 53.0 | 44.9 | 2.13 |
| model, Medium-to-Coarse boundary | 66.7 | 32.6 | 0.69 |
| model, plane at canopy top | 71.4 | 28.0 | 0.56 |

- **Downwind level (within a factor of two of AGDISP in both cases): not
  met.** 42.3 against 16.0 and 38.8 against 10.8, factors of 2.6 and 3.6.
  No sensitivity brings both cases inside the factor of two; AGDISP's
  values lie outside the bracket of the two boundary spectra.
- **Boom effect (AGDISP's downwind deposition falls by 32.6 %; modelled
  fall between 16 and 65 %): not met.** The model gives 8.5 % (6.6 to 12.7
  over the sensitivities).
- Airborne drift, not a pass mark: 1.56 and 1.31 against 1.01 and 0.91,
  the same order; AGDISP's values lie inside the spectrum bracket.

Where the difference is: of the model's 42 % "downwind", about 26 points
land within 10 m of the block edge and 32 within 20 m. Beyond 50 m the
model's deposit is small (under 0.04 % of the sprayed amount per metre).
So the disagreement is not far-field drift: the model's whole swath is
carried further downwind in a 3.6 m/s crosswind than AGDISP's, and it
responds much less to the outer nozzles being removed.

## Part B: the two Fritz 2011 treatments at the paper's AGDISP conditions, crosswind 1.3 m/s

| | downwind, AGDISP | downwind, model | airborne, AGDISP | airborne, model |
|---|---|---|---|---|
| reference (fine) | 35.4 | 35.0 | 2.96 | 22.0 |
| DRT (coarse) | 8.9 | 11.1 | 0.02 | about 0 |
| reduction | 74.9 % | 68.3 % | 99.3 % | about 100 % |

- **Downwind level (both within a factor of two): met.**
- **Reduction (within 15 points of 74.9 %): met**, 68.3 %.
- Airborne drift, not a pass mark: the coarse spray agrees; for the fine
  spray the model leaves 22 % aloft against AGDISP's 3 %. In the model
  these are small drops that dry to their non-volatile core and are still
  in the air after 600 s; nothing brings them down. (The model's coarse
  value came out at -0.2 %: the middle-of-pass accounting is only good to
  a few tenths of a point.)

## Reading

- Two of four pass marks met. The expectation recorded beforehand
  (airborne drift below AGDISP's, downwind deposition of the same order)
  was wrong on both counts in one case or another: airborne drift is at
  or above AGDISP's, and downwind deposition is 2.6-3.6 times AGDISP's in
  the stronger crosswind.
- The model agrees with AGDISP in a light crosswind (1.3 m/s) and departs
  from it in a moderate one (3.6 m/s). Two candidate causes, neither
  tested here and neither to be adopted without a frozen plan: the model
  carries the vortex pair sideways at the full measured wind and uses that
  wind at every height, where AGDISP uses a logarithmic profile that is
  weaker near the ground; and AGDISP's 3 ft canopy treatment is unknown.
- On the fine spray the two models differ in the opposite sense from the
  field evidence of 24f and 24g: here the model keeps more aloft than
  AGDISP, there it kept too little airborne at 20-50 m. Both point at the
  same missing piece, vertical mixing: turbulence both lifts spray and
  brings fine drops down to the ground.
- AGDISP is not the truth either: for the Fritz trial it predicted a
  74.9 % reduction where the field gave 56.8 +/- 31.0 %, and this model
  gives 43.0 % under the field conditions.

# Where chapter 24 stands at its end

| check | data | result |
|---|---|---|
| nozzle effect, downwind and tower (Fritz 2011) | field | pass, pass |
| fine/control and control level (Task Force) | field | pass, pass (after decay) |
| release-height ratio (Task Force) | field | fail |
| ground profile, correlation and 20 m/edge (Thrush) | field | fail, fail |
| deposit beyond the edge (Stoneville 2009, unseen) | field, weak | fail beyond 20 m |
| droplet size on cards (Stoneville 2008, unseen) | field, weak | pass |
| AT-802 downwind level and boom effect | AGDISP | fail, fail |
| Fritz downwind level and reduction | AGDISP | pass, pass |

What the model can be used for: the effect of droplet size on near-swath
deposit and drift, in light to moderate wind, within about 20 m of the
swath. What it cannot yet do: far-field deposit, the effect of release
height, the effect of boom length in a crosswind.

# 24i: crosswind diagnostic on the AT-802 cases

Plan frozen in `chap24i_plan.json` before the runs. Diagnostic only;
nothing is adopted. Question: which part of the model's handling of the
crosswind accounts for the gap to AGDISP found in 24h? Seven variants on
the two AT-802 cases, primary spectrum, `tools/diagnose_crosswind.py`;
results `chap24i_results.json`, figure `chap24i_crosswind.png`.

One correction before any result was read: the first launch was stopped
because a turbulence level of exactly zero divides by zero in the
wind-profile branch; the profile-only variants use a negligible level
instead (recorded in the plan).

| variant | boom 75 %: block / downwind / airborne | boom 65 %: block / downwind / airborne | fall in downwind, 75 to 65 % | median landing point, boom 75 % |
|---|---|---|---|---|
| AGDISP 8.28 | 83.0 / 16.0 / 1.01 | 88.3 / 10.8 / 0.91 | 32.6 % | - |
| baseline (24h model) | 56.1 / 42.3 / 1.56 | 59.9 / 38.8 / 1.31 | 8.5 % | 10.1 m downwind |
| no wake | 36.3 / 61.6 / 2.06 | 36.8 / 61.1 / 2.06 | 0.8 % | 13.8 m |
| wake not carried sideways | 46.1 / 52.0 / 1.95 | 45.9 / 52.1 / 1.93 | -0.3 % | 12.3 m |
| log profile, bare ground | 58.8 / 39.3 / 1.91 | 62.4 / 36.1 / 1.52 | 8.2 % | 9.6 m |
| log profile, canopy roughness | 60.7 / 37.8 / 1.55 | 64.1 / 34.8 / 1.16 | 8.0 % | 9.4 m |
| canopy roughness + wake not carried | 47.7 / 50.6 / 1.68 | 47.6 / 50.7 / 1.69 | -0.2 % | 11.8 m |
| AGDISP ambient as in 24f | 57.0 / 39.2 / 3.78 | 60.4 / 36.4 / 3.23 | 7.2 % | 9.7 m |

## Reading

- **No variant accounts for the gap** (the rule: both 24h pass marks met).
  The best, the log profile with canopy roughness, moves downwind
  deposition from 42.3 to 37.8 % against AGDISP's 16.0 %.
- **The crosswind handling is not the cause.** Neither candidate named at
  the end of 24h explains it: the wind profile changes the result by a
  few points, and leaving the vortex pair under the flight line makes it
  worse, not better.
- **What the numbers show instead.** The block edge is 11.4 m downwind of
  the flight line, and the model's median landing point is 10 m downwind:
  the whole swath is displaced by about its own half-width. Without any
  wake the displacement is 13.8 m, close to the 10 m or so a 300 um drop
  travels while falling 4 m at its own settling speed in this wind. The
  model's wake therefore shortens the fall only a little (13.8 to 10.1 m).
  For AGDISP to keep 83 % in the block its spray must reach the ground in
  roughly half the time. The difference between the two models on this
  case is in how fast the wake carries spray down, not in the wind.
- **The boom effect comes from the carried wake.** It is 8 % with the wake
  carried by the wind and zero without a wake or with the wake held in
  place: the outer nozzles matter only because the downwind vortex takes
  their spray.
- Expectations recorded beforehand: right that no wake is worse and that
  the bare profile changes little; wrong that holding the wake in place
  would help (it hurts) and that canopy roughness would be a clear
  improvement (it is small).

## What follows from it

- This is a model-to-model difference on one published case with three
  assumed inputs (spectrum, aircraft mass, canopy). It does not show which
  model is right. The field data seen so far do not side with a stronger
  downwash in general: runs without any wake fitted two datasets better in
  24e.
- The downwash question can be put to measurements in chapter 25: Butts et
  al. (2022) give field deposit and an AGDISP 8.29 curve at the same nine
  stations for an AT-802A in a 3.6 m/s crosswind.
- No change to the model.

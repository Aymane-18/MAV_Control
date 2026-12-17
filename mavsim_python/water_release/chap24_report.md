# Chapter 24: agricultural application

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

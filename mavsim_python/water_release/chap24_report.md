# Chapter 24: agricultural application

**Status: tested against one aerial field study. The pre-registered pass mark
is met.** One of the two results is robust and one is not; both are stated
below.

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

## Limits

One study, one aircraft, three valid replicate pairs, wind below 3 m/s. Not
modelled: the wind profile, turbulence, the crop canopy, the propeller wash.
Wingspan, mass and boom length are assumed. The demo script
(`launch_files/chap24/mavsim_chap24.py`) and the video still use an
illustrative drop-size spectrum, not one of the measured ones.

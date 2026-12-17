# Chapter 24: agricultural application

**Status: the mechanism is built, nothing is validated.** This file records
what exists and what is missing, so the gap is not mistaken for a result.

## Why this chapter follows chapter 23

Chapter 23 predicted an airtanker's ground pattern from published physics and
beat the fitted model of chapter 22 (RMS log error 0.40 against 0.66). It then
eliminated three candidate explanations for the liquid that never reaches the
ground: the aircraft wake (too weak, 23.2), the finite test grid (a real
effect, but it overshoots, 23.2) and the drop-size spectrum (no rescaling or
added mist fits, 23.3). What is left is the crosswind behaviour of the fine
fraction, and firefighting drop tests cannot settle it: they record only the
share of liquid the cups caught.

Agricultural application can, because spray drift is regulated and therefore
measured. The physics is the same once the liquid is airborne, so only the
release stage changes.

## What is built

`water_release/spray_boom.py` replaces the cascading load with a boom of
nozzles. Each nozzle passes `q = Cd A sqrt(2P/rho)` and emits at
`sqrt(2P/rho)`, the orifice hydraulics of chapter 20. The drops are then flown
by `cloud_model.fly`, the same function chapter 23 validated; it was extracted
from the chapter 23 code and checked to give bit-identical results, so the two
chapters cannot drift apart.

It reports deposition across the swath in L/ha, effective swath width and its
coefficient of variation, the share landing in bands downwind of the swath
edge, and the share that never lands.

`water_release/parallel.py` runs independent cases on all cores: 3.3x measured
on this 4-core container, with identical answers.

## What is missing

1. **The drop-size spectrum is an input, not a prediction.** The default in
   the code is a placeholder (a gamma distribution with a volume median near
   200 um). It is not a standard and not a measurement, and it is labelled as
   such in the source.
2. **There is no test data in the repository**, so no number this chapter
   produces has been compared with anything.

To proceed, two things are needed: published aerial-nozzle droplet spectra
(the ASABE S572 classes and the USDA-ARS aerial nozzle models) to replace the
placeholder, and field deposition or drift measurements (the Spray Drift Task
Force aerial studies behind AgDRIFT, or the AGDISP validation tables) as a
test set.

An attempt to gather these in this session was stopped by Anthropic's safety
classifiers, which flagged the request with a `[bio]` code; the error noted
that the safeguards are deliberately broad and can catch legitimate work. The
block was reported rather than worked around. The plan for this chapter will
be frozen before any test data is opened, as in chapters 22 and 23.

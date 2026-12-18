# Correction: the evaporation rate (chapters 23 and 24)

An external review found that the drop evaporation in `cloud_model.fly` was
twice the correct rate. The mass loss was written as `2 pi d D Sh (rho_s -
rho_a)`; with the Sherwood number defined on the diameter (2 in still air) it
is `pi d D Sh (rho_s - rho_a)`. A second, smaller error was found while
checking: the low-speed ventilation term used 0.316 where Beard & Pruppacher
(1971) gives 0.216. Both are corrected, and every test in chapters 23 and 24
was run again. Nothing else in the model changed.

**The numbers in `chap23_report.md` and `chap24_report.md` were written
before this correction. Where they differ from the table below, this file is
right.** Machine-readable: `evaporation_correction.json`.

| section | quantity | measured / stated | before | after | outcome |
|---|---|---|---|---|---|
| 23.1 | RMS log error, 5 ft cells | - | 0.402 | 0.406 | unchanged; still beats the fitted model (0.664) |
| 23.1 | share within a factor 2, 5 ft cells | - | 92 % | 92 % | unchanged |
| 23.1 | RMS log error, 15 ft cells | - | 1.151 | 0.959 | better |
| 23.1 | load reaching the ground, mean of 24 drops | 62 % | 74 % | 86 % | **worse** |
| 23.1 | recovery error (points) | - | 17.0 | 26.2 | **worse** |
| 23.2 | recovery bias, everything that lands | - | +11.6 | +23.5 | worse |
| 23.2 | recovery bias, on the cup grid only | - | -16.5 | -11.4 | better |
| 23.2 | with the wake, RMS log 5 ft / 15 ft | - | 0.467 / 1.279 | 0.440 / 1.103 | both stages still fail |
| 23.3 | spectra passing the sweep's mark | - | none | two | **changed**, see below |
| 23.4 | shifts and overlaps | - | - | same to the digit shown | unchanged |
| 24a | drift reduction, 0-20 m downwind | 56.8 +- 31.0 % | 36.3 | 49.7 | pass, closer |
| 24a | drift reduction, 50 m tower | 76.1 +- 18.5 % | 92.5 | 93.9 | pass |
| 24b-A | fine / control | 2.0 | 2.06 | 2.17 | pass |
| 24b-A | high / low release | 2.5 | 7.9 | 5.9 | **fail** |
| 24b-A | control deposit, % of rate | 7.5 | 4.5 | 7.0 | pass, close |
| 24b-B | profile correlation | at least 0.8 | 0.34 | 0.38 | **fail** |
| 24b-B | deposit at 20 m / at the edge | 0.35 | 0.04 | 0.12 | **fail** |

## What changes in the conclusions

**Chapter 23, the lost liquid.** The earlier report said the model lands
67-87 % of a load where 37-79 % was measured. With the correct evaporation it
lands 86 % on average against 62 % measured. Roughly half of the loss the
model seemed to account for was the error. The pattern itself (line lengths)
is unaffected, because the drops that carry the volume are too large to
evaporate much either way. So the main result of 23.1 stands, and the open
problem of 23.2 is larger than it was stated to be.

**Chapter 23.3, the drop-size sweep.** Before, no spectrum bracketed the
measured recovery for 18 of 24 drops. Now two do: the published spectrum with
10 % or 20 % of the volume moved into a fine mist (19 and 18 of 24). The plan
required such candidates to be re-run at 100,000 drops, and both then meet the
second half of the mark as well (RMS log error on 5 ft cells 0.425 and 0.435,
limit 0.60). By the letter of the plan they pass.

This should be read cautiously. The sweep was declared a diagnostic, not a
test. The mark only asks that the measured value lie between the model's two
bounds, and those bounds are still far apart (for the 10 % case, 15 points
too much landing overall and 17 points too little on the grid). And the pass
appeared only after a correction, on data already seen. What it does change:
the earlier statement that "no spectrum fits, so the drop sizes are not the
missing piece" is no longer supported. A modest fine-mist fraction is now a
live candidate for part of the lost liquid.

**Chapter 24.** Every number moves towards the measurements, and the same
three criteria still fail. The first field study is now less fragile: all
five sensitivity runs give a downwind reduction inside the pass band (25.8 to
82.2 %), where two fell outside before. The model still keeps more spray
airborne at the tower plane than the field found for the fine nozzle (17-23 %
against 9-21 %), and still disagrees with AGDISP in the same direction.

**Chapter 24c** (wind profile and turbulence) was run before the correction
and has not been repeated. Its conclusion, that ambient turbulence changes
little, rests on physics that the correction does not touch, but its numbers
are from the uncorrected model.

## Also found by the same review (since repaired: see section 24d of chap24_report.md)

The wake model holds the vortex pair at a minimum height of pi b / 8 from the
first instant. For a release at 2.4 m or 3 m that places the vortices about
5 m up, above the aircraft that shed them, while a release at 6.7 m starts at
the right height. The pair also has no ground-image vortices and is not
carried sideways by the crosswind. This bears directly on the release-height
ratio (24b-A) and on the Thrush deposit (24b-B), and is the next thing to
repair.

The videos `chap23_cloud_formation.mp4`, `chap24_spray_field.mp4` and
`chap24_field_trial.mp4` were rendered again with the corrected model.

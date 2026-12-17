# Chapter 22: where the water lands (airtanker drop tests)

Data: USDA Forest Service, Missoula Technology and Development Center (MTDC), airtanker drop guides "Ground Pattern Performance of ..." (public domain). Cup-and-grid drop tests: drops over a grid of bowls, the liquid in each bowl measured, coverage contours drawn. line length (ft): the length of ground covered at or above a coverage level (gal per 100 sq ft). Each table row is the LONGEST line among the tested drops at that coverage level; the individual drop conditions are only partly given. Water drops only; 44 table rows from six tankers.

Plan (frozen and committed before the model existed): fit on CDF S-2T Turbo Tracker, Airspray Electra L-188, Erickson Air Crane; test on Dromader (Transland gate), Dromader (Melex gate), Snow Air Tractor AT-802F. fit on the large tankers, test on the small single-engine ones: the direction that matters for a small UAV, and a transfer across aircraft rather than within one. each table row is the longest line among the tested drops, so a prediction is the longest predicted line over the stated airspeed range, the stated height range (or the row height when given), and the stated volume (or its range).

## Fitted on the development tankers

- model: across-track spread sigma_y = (17.7 ft + 0.104 x drop height) x (flow / 300 gal/s)^-0.13, along-track spread 1.13 x sigma_y
- baseline: uniform strip 64 ft wide

## Results

| tankers | predictor | median error (ft) | median relative error | within a factor of 2 | zero-length rows right |
|---|---|---|---|---|---|
| development (21 rows) | model | 70 | 28 % | 86 % | - |
| development (21 rows) | baseline | 198 | 37 % | 81 % | - |
| evaluation (20 rows, 3 zero) | model | 87 | 100 % | 50 % | 100 % |
| evaluation (20 rows, 3 zero) | baseline | 76 | 100 % | 50 % | 100 % |

## Every evaluation row

| tanker | coverage (gal/100 sq ft) | measured (ft) | model (ft) | baseline (ft) |
|---|---|---|---|---|
| Dromader (Transland gate) | 0.5 | 1198 | 936 | 1013 |
| Dromader (Transland gate) | 1 | 743 | 0 | 0 |
| Dromader (Transland gate) | 2 | 100 | 0 | 0 |
| Dromader (Transland gate) | 3 | 14 | 0 | 0 |
| Dromader (Transland gate) | 4 | 1 | 0 | 0 |
| Dromader (Transland gate) | 6 | 0 | 0 | 0 |
| Dromader (Transland gate) | 8 | 0 | 0 | 0 |
| Dromader (Transland gate) | 10 | 0 | 0 | 0 |
| Dromader (Melex gate) | 0.5 | 366 | 248 | 180 |
| Dromader (Melex gate) | 1 | 339 | 223 | 180 |
| Dromader (Melex gate) | 2 | 266 | 188 | 180 |
| Dromader (Melex gate) | 4 | 223 | 115 | 180 |
| Dromader (Melex gate) | 6 | 163 | 0 | 0 |
| Dromader (Melex gate) | 8 | 49 | 0 | 0 |
| Dromader (Melex gate) | 10 | 15 | 0 | 0 |
| Snow Air Tractor AT-802F | 0.5 | 1604 | 1507 | 1526 |
| Snow Air Tractor AT-802F | 1 | 1075 | 0 | 0 |
| Snow Air Tractor AT-802F | 2 | 484 | 413 | 424 |
| Snow Air Tractor AT-802F | 3 | 339 | 366 | 413 |
| Snow Air Tractor AT-802F | 4 | 262 | 256 | 290 |
| Snow Air Tractor AT-802F | 6 | 102 | 0 | 0 |
| Snow Air Tractor AT-802F | 8 | 28 | 0 | 0 |
| Snow Air Tractor AT-802F | 10 | 10 | 0 | 0 |

## Diagnosis (post hoc: after the evaluation, so it is not validation)

Fitting only a width scale to each tanker separately, the other parameters as fitted on the development tankers:

| tanker | best width scale | rows within a factor of 2 with that width |
|---|---|---|
| CDF S-2T Turbo Tracker | 0.72 | 71 % |
| Airspray Electra L-188 | 1.00 | 100 % |
| Erickson Air Crane | 0.93 | 100 % |
| Dromader (Transland gate) | 0.86 | 60 % |
| Dromader (Melex gate) | 0.62 | 86 % |
| Snow Air Tractor AT-802F | 0.90 | 75 % |

- Even with its own width, each small tanker stays at 60-86 % within a factor of 2, and the widths show no clean trend with tanker size: the missing piece is not one scale law.
- The model fails in one pattern: at medium and high coverage the small tankers lay long lines (743 ft at 1 gal/100 sq ft for the Dromader, 1,075 ft for the Snow Air Tractor) where the model predicts none. A smooth Gaussian cloud has a hard ceiling on its peak coverage; real patterns are lumpy, with dense cores along the track.
- Each table row is the longest line among several drops, i.e. the luckiest drop. A deterministic model cannot represent drop-to-drop scatter; per-drop data (the "drop-test data books", not online) would be needed to model it.

## What this supports

- On the tankers it was fitted to: line length within a factor of 2 for 86 % of rows (median error 28 %).
- Transfer to other (smaller) tankers is NOT supported: on the held-out single-engine tankers the model is no better than a uniform strip.
- For a small UAV releasing half a litre, nothing here applies: the tested releases are 500-2,000 gallons from 40-290 ft. Where a small UAV's water lands would need its own drop tests (a grid of cups under a few passes is enough to start).
- Wind (not given per drop) and the door opening and closing are not modelled.

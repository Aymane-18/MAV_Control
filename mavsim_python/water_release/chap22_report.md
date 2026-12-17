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

## Improved model: one test on four unseen drop-test reports

Procedure: four reports not opened before were declared as the test set (commit 5e78b93); candidate model forms (adding airspeed dependence, a dense core) were compared by leave-one-tanker-out cross-validation on the 44 known rows; the chosen form, the original form and the uniform strip were fitted on all 44 rows and frozen (commit f78dc55); only then were the test tables read.

Cross-validation on the 44 known rows (fit on five tankers, predict the sixth):

| form | parameters | within a factor of 2 | median relative error | RMS log error |
|---|---|---|---|---|
| original (Gaussian) | 4 | 73 % | 31 % | 0.85 |
| + airspeed | 5 | 73 % | 42 % | 0.83 |
| + dense core | 6 | 68 % | 48 % | 1.29 |
| + core and airspeed | 7 | 71 % | 45 % | 0.95 |
| uniform strip | 1 | 73 % | 47 % | 0.83 |

No form beats the one-parameter uniform strip in cross-validation; the chosen form (lowest RMS log error among the model forms, the rule set beforehand) only ties it.

Test: 31 rows from Aero Union SP-2H (0057-2849-MTDC), Siller S-61N, 1000-gal Griffith bucket (0057-2864-MTDC), Columbia BV-107, 1000-gal Griffith bucket (0057-2865-MTDC), Columbia BV-234, 3000-gal Griffith bucket (0057-2866-MTDC).

| predictor | median relative error | within a factor of 2 | RMS log error |
|---|---|---|---|
| chosen (+ airspeed) | 100 % | 52 % | 2.19 |
| original form | 76 % | 61 % | 1.86 |
| uniform strip | 100 % | 52 % | 2.41 |

| tanker | coverage | measured (ft) | chosen (+ airspeed) | original form | uniform strip |
|---|---|---|---|---|---|
| Aero Union SP-2H | 0.5 | 2244 | 1972 | 1982 | 1933 |
| Aero Union SP-2H | 1 | 1970 | 2021 | 2015 | 2010 |
| Aero Union SP-2H | 2 | 870 | 1971 | 1904 | 2010 |
| Aero Union SP-2H | 3 | 372 | 728 | 721 | 745 |
| Aero Union SP-2H | 4 | 114 | 691 | 672 | 745 |
| Aero Union SP-2H | 6 | 13 | 0 | 0 | 0 |
| Aero Union SP-2H | 8 | 1 | 0 | 0 | 0 |
| Siller S-61N, 1000-gal Griffith bucket | 0.5 | 1343 | 2039 | 2041 | 2027 |
| Siller S-61N, 1000-gal Griffith bucket | 1 | 947 | 2090 | 2077 | 1755 |
| Siller S-61N, 1000-gal Griffith bucket | 2 | 806 | 1221 | 1216 | 0 |
| Siller S-61N, 1000-gal Griffith bucket | 3 | 608 | 0 | 783 | 0 |
| Siller S-61N, 1000-gal Griffith bucket | 4 | 507 | 0 | 0 | 0 |
| Siller S-61N, 1000-gal Griffith bucket | 6 | 310 | 0 | 0 | 0 |
| Siller S-61N, 1000-gal Griffith bucket | 8 | 227 | 0 | 0 | 0 |
| Siller S-61N, 1000-gal Griffith bucket | 10 | 151 | 0 | 0 | 0 |
| Columbia BV-107, 1000-gal Griffith bucket | 0.5 | 1027 | 979 | 990 | 940 |
| Columbia BV-107, 1000-gal Griffith bucket | 1 | 898 | 956 | 962 | 940 |
| Columbia BV-107, 1000-gal Griffith bucket | 2 | 699 | 649 | 656 | 651 |
| Columbia BV-107, 1000-gal Griffith bucket | 3 | 505 | 566 | 575 | 591 |
| Columbia BV-107, 1000-gal Griffith bucket | 4 | 429 | 442 | 460 | 482 |
| Columbia BV-107, 1000-gal Griffith bucket | 6 | 276 | 0 | 363 | 0 |
| Columbia BV-107, 1000-gal Griffith bucket | 8 | 173 | 0 | 0 | 0 |
| Columbia BV-107, 1000-gal Griffith bucket | 10 | 95 | 0 | 0 | 0 |
| Columbia BV-234, 3000-gal Griffith bucket | 0.5 | 1664 | 2673 | 2685 | 2633 |
| Columbia BV-234, 3000-gal Griffith bucket | 1 | 1607 | 2652 | 2659 | 2633 |
| Columbia BV-234, 3000-gal Griffith bucket | 2 | 1495 | 2620 | 2625 | 2633 |
| Columbia BV-234, 3000-gal Griffith bucket | 3 | 1416 | 2571 | 2584 | 0 |
| Columbia BV-234, 3000-gal Griffith bucket | 4 | 1222 | 0 | 0 | 0 |
| Columbia BV-234, 3000-gal Griffith bucket | 6 | 699 | 0 | 0 | 0 |
| Columbia BV-234, 3000-gal Griffith bucket | 8 | 423 | 504 | 546 | 557 |
| Columbia BV-234, 3000-gal Griffith bucket | 10 | 338 | 0 | 524 | 557 |

## Conclusion of the improvement attempt

- The improvement did not improve prediction. In cross-validation no form beat the uniform strip; on the four unseen
  reports every predictor got about half of the rows within a factor of 2 (52-61 %), the original form nominally best.
- The failure is the same everywhere: measured line length falls gradually as the coverage level rises (the S-61N bucket
  still lays 151 ft at 10 gal/100 sq ft), while every smooth-cloud model hits a ceiling and drops to zero. Real patterns
  contain dense patches along the track; changing the width law or adding a dense core does not reproduce that.
- What would: a model of the patchiness itself (how coverage varies along the track, and from drop to drop), which needs
  per-drop cup data to fit honestly. The tables here give only the best drop per coverage level, so they cannot
  identify it. The Forest Service "drop-test data books" hold the per-drop data but are not online.
- Status: the chapter 22 transport model is a documented baseline with known limits, not a validated predictor of where
  water lands, for airtankers or for a small UAV.

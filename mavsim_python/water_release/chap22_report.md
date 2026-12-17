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

## Chapter 22c: patchiness, measured on the per-drop maps

The tables give one number per coverage level, so they cannot show whether a drop lands as one cloud or as patches. Every report also prints per-drop contour maps. Those were read out of the PDFs (tools/extract_drop_patterns.py: axes calibrated from their tick labels, contour lines drawn from their vector paths, label gaps closed, nesting depth counted), giving 63 maps from 17 reports. The plan (water_release/chap22c_patchiness_plan.json, frozen in commit 98c50d3 before any statistic was computed) keeps measured maps whose contours read as closed (36 of 56; 20 failed the enclosure check, mostly coarse helicopter-bucket maps with open contours) and holds out the four chap22b test reports.

### What the maps show

| coverage level | maps reaching it | median pieces N | share broken into pieces | median longest piece / total (F) |
|---|---|---|---|---|
| 0.5 | 35 | 1 | 9 % | 1.00 |
| 1 | 34 | 2 | 71 % | 0.91 |
| 2 | 28 | 4 | 86 % | 0.46 |
| 3 | 19 | 4 | 95 % | 0.50 |
| 4 | 6 | 3 | 100 % | 0.61 |

The outer 0.5 contour is nearly always one piece; from 1 gal/100 sq ft up most drops are broken along the track, and at 2-3 gal/100 sq ft the longest unbroken piece is typically about half the total. This is the physics the smooth cloud lacks: the liquid lands in clumps, so the higher levels are reached in patches well beyond what a smooth cloud of the same volume reaches, and the line length falls off gradually with level instead of hitting a ceiling.

Extraction repeatability: the Snow report prints one image twice (Figures 5 and 6); the two readings give the same N, T at 0.5 and 1, but differ by up to 2 pieces and 40 ft at 2-4 gal/100 sq ft, where contours crowd together. Counts at the high levels carry that uncertainty.

### Patchiness model, fitted on 25 maps and tested on 10

Coverage = smooth envelope x exp(sigma xi - sigma^2/2), xi a Gaussian random field (volume kept). Fitted by grid search on the fit maps: sigma = 0.8, along-track correlation Lx = 40 ft, across Ly = 4 ft (fit loss 0.44; smooth cloud 3.10).

| on the 10 test maps | loss (lower is better) |
|---|---|
| smooth cloud | 5.62 |
| smooth + patchiness | 0.52 |

Pre-registered success needed both a lower loss and the measured piece count N inside the model's 80% range in at least 70% of cases. The loss drops tenfold, but N falls inside the range in only 49 % of the 37 cases: **the test fails on its second criterion.** The misses are mostly on the high side: the test maps are about three times as broken up as the fit maps (median N at 1 gal/100 sq ft: 7.5 against 2), even against the fit set's own helicopter and retardant maps. Three of the four test reports are Griffith helibucket reports; whether the extra break-up is the bucket or the way those reports drew their maps cannot be told apart here. Either way, one patchiness setting for all drops is not enough. Patchiness is real and large; its strength depends on the delivery system, which this model does not yet predict.

### What the tables measure

For maps whose conditions match a table row, the table length against the map's total length T and its longest piece R:

| report | coverage | table (ft) | T (ft) | R (ft) | match |
|---|---|---|---|---|---|
| 0057-2850-MTDC | 0.5 | 2455 | 2255 | 1605 | Air Crane water map at 75 gal/s; the 0.5 and 1.0 rows are at 75 gal/s |
| 0057-2850-MTDC | 1 | 2112 | 680 | 265 | Air Crane water map at 75 gal/s; the 0.5 and 1.0 rows are at 75 gal/s |
| 0057-2834-MTDC | 0.5 | 366 | 335 | 335 | Dromader Melex map at 80 ft; these rows are at 80 ft |
| 0057-2834-MTDC | 2 | 266 | 200 | 95 | Dromader Melex map at 80 ft; these rows are at 80 ft |
| 0057-2834-MTDC | 4 | 223 | 0 | 0 | Dromader Melex map at 80 ft; these rows are at 80 ft |
| 0057-2852-MTDC | 0.5 | 1604 | 1715 | 1715 | Snow map at setting 0.5; these rows are at the lowest flow (77 gal/s), assumed to be setting 0.5 |
| 0057-2852-MTDC | 1 | 1075 | 355 | 85 | Snow map at setting 0.5; these rows are at the lowest flow (77 gal/s), assumed to be setting 0.5 |

Median |ln ratio|: T 0.27, R 0.97. The tables are closer to the total length covered (the sum of the pieces) than to the longest piece. Where a map falls far short of its row (Air Crane and Snow at 1 gal/100 sq ft), the row presumably came from another drop: the tables keep the longest line among several drops.

### Second look at the table rows (already used before, so not a clean test)

| rows | predictor | median relative error | within a factor of 2 | RMS log error |
|---|---|---|---|---|
| chapter 22 rows (44) | smooth (chap22b) | 35 % | 78 % | 0.64 |
| chapter 22 rows (44) | smooth + patchiness | 44 % | 68 % | 1.11 |
| unseen rows (31) | smooth (chap22b) | 100 % | 52 % | 2.19 |
| unseen rows (31) | smooth + patchiness | 53 % | 81 % | 1.06 |

Both row sets were seen before (the 44 to build chap22/22b, the 31 for its one test); this only shows the direction patchiness moves the table predictions, with sigma, Lx and Ly taken from the maps, not from the tables. Patchiness removes the smooth model's zero predictions on the unseen rows (the smooth cloud never reaches their higher levels), but on the 44 rows it over-predicts the short lines at high coverage: the chap22b cloud widths were fitted without patchiness, so adding it on top double-counts. Fitting the cloud and the patchiness together is the next step.

![patchiness](chap22_patchiness.png)


## Chapter 22d: cloud width and patchiness fitted together

Plan: water_release/chap22d_joint_plan.json (commit 9cde6a7). The cloud (chapter 22b form) and the patchiness (chapter 22c form) were fitted together on the 75 table rows already used and on 21 per-drop maps, leaving out every map from the ten reports reserved as the test. The model was frozen in commit c3ad093 before any test table was read.

Chosen: sigma = 0.6, Lx = 20 ft, Ly = 4 ft; cloud a = 64.1 ft, b = 9.6e-14, beta = -0.09, gamma = 1.54, k = 3.11. The fit drops the height dependence (b near 0) and makes the width grow strongly with airspeed (gamma 1.5); with only 75 table maxima these values are not well pinned down.

In-sample fit (these rows were used to fit; this is not a test):

| rows | predictor | within a factor of 2 | RMS log error |
|---|---|---|---|
| 44 chapter 22 rows | chapter 22b smooth | 80 % | 0.62 |
| 44 chapter 22 rows | joint (22d) | 95 % | 0.34 |
| 31 rows of the 22b test | chapter 22b smooth | 52 % | 2.19 |
| 31 rows of the 22b test | joint (22d) | 84 % | 0.50 |

**Test status: not run.** The plan reserved Table 2 of ten untouched reports (Marsh and Ayres Thrush, Bambi 324, Griffith 100, and six 2001 helibucket reports) and required each to state its flow rate or discharge time. None does: the Thrush reports give door openings only, the buckets give volumes only. By the plan's own rule all ten are dropped, so the joint model has no clean test yet. Changing the rule now (assuming a flow) would add a free choice after the fact; that is left as an explicit decision, not taken here.


### Chapter 22d test: water drops of the 2017 Gum-Thickener Study

Amendment 1 of the plan (commit 055f0f0) declared three new documents as test data before opening them. The AT-802 Hydromax guide has no water drops and 0057-2816 states no flow rate, so both are dropped. The Gum-Thickener Study (1351-2802-NTDP) gives six single water drops from a CDF S-2T at 125 kn, about 253 gal/s, 1190-1224 gal, from 109 to 306 ft, with the line length at 0.5 and 1 gal/100 sq ft: 12 rows. These are single drops, not the longest among several, and only 42-69 % of the water was recovered on the grid; the model assumes all of it lands. The S-2T type was in the fit data (the 0657-2848 guide), these drops were not.

| predictor | within a factor of 2 | median relative error | RMS log error |
|---|---|---|---|
| joint (22d) | 92 % | 13 % | 0.46 |
| chapter 22b smooth | 92 % | 8 % | 0.52 |
| 22b with 22c patchiness stacked | 92 % | 8 % | 0.53 |
| uniform strip | 92 % | 9 % | 0.51 |

| drop | coverage | height (ft) | measured (ft) | joint (22d) | chapter 22b smooth | 22b with 22c patchiness stacked | uniform strip |
|---|---|---|---|---|---|---|---|
| S-2T drop 102 | 0.5 | 109 | 1100 | 1245 | 1052 | 1069 | 1008 |
| S-2T drop 102 | 1 | 109 | 919 | 866 | 1026 | 1048 | 1008 |
| S-2T drop 128 | 0.5 | 195 | 1131 | 1251 | 1058 | 1078 | 1014 |
| S-2T drop 128 | 1 | 195 | 851 | 871 | 1030 | 1055 | 1014 |
| S-2T drop 129 | 0.5 | 260 | 1072 | 1253 | 1060 | 1081 | 1016 |
| S-2T drop 129 | 1 | 260 | 524 | 873 | 1031 | 1058 | 1016 |
| S-2T drop 159 | 0.5 | 264 | 1014 | 1244 | 1051 | 1072 | 1007 |
| S-2T drop 159 | 1 | 264 | 193 | 864 | 1021 | 1049 | 1007 |
| S-2T drop 165 | 0.5 | 172 | 1114 | 1258 | 1065 | 1084 | 1021 |
| S-2T drop 165 | 1 | 172 | 955 | 878 | 1037 | 1062 | 1021 |
| S-2T drop 184 | 0.5 | 306 | 1083 | 1229 | 1037 | 1059 | 992 |
| S-2T drop 184 | 1 | 306 | 797 | 850 | 1006 | 1035 | 992 |

Pre-registered success (lowest RMS log error and within-factor-2 share at least that of the chapter 22b model): **met** (lowest RMS log error: joint (22d)).

Read with care: the margin is small and the test is weak. All twelve rows come from one aircraft at one speed and one flow, so every predictor lands near 1000 ft and the one-parameter uniform strip does almost as well. The joint model is the only one that puts the 1 gal/100 sq ft line clearly below the 0.5 line, which is where its gain comes from. What none of them captures is the loss of the 1 gal/100 sq ft line from higher up (955 ft at 172 ft, 193 ft at 264 ft): the joint fit dropped the height term (b near 0), and drift (only 42-69 % of the water reached the grid) is not modelled. A test that separates the models needs drops spanning flow and speed with the flow stated; no further public report was found that has them.


## Chapter 22e: drift and drop height

Plan: water_release/chap22e_drift_plan.json (commit 46b02ac; amendment f473f1c). Data: the per-drop appendix of the 2017 Gum-Thickener Study (tools/extract_gum_study.py -> gum_study_drops.json): a CDF S-2T, each drop with its measured flow, volume, speed, height, wind speed and direction, the share of the liquid recovered on the grid, and line lengths at every coverage level. Fit: 18 low-viscosity drops (water at dial 2, unthickened retardant at both dials). Test: the water drops at dial setting 4 (about twice the flow), read only after the fit was committed (a1152d6). Drop 190, one of them, was shown on screen while the appendix layout was inspected; it was taken out of the test beforehand and is reported apart.

Added to the frozen chapter 22d model: the landed volume f V with f = exp(-(m0 + m1 w) h / 100), and an across-track drift spread kappa w_cross h / 100 added in quadrature to the cloud width.

Fitted: m0 = 0.130, m1 = 0.0122 per mph (about 12 % lost per 100 ft of height in still air), kappa = 0.49 (a few feet of extra width: drift spread is negligible against a 60-90 ft cloud). Recovery fit error 11 points RMS; line-length mean squared log error on the fit drops 0.46 (22d) -> 0.27.

| test (5 water drops, 17 rows at 0.5-10 gal/100 sq ft) | RMS log error | within a factor of 2 |
|---|---|---|
| chapter 22d (no losses) | 0.66 | 82 % |
| chapter 22e (losses and drift) | 0.41 | 89 % |

| drop | recovered, measured | predicted |
|---|---|---|
| 101 | 37 % | 65 % |
| 103 | 66 % | 67 % |
| 134 | 73 % | 67 % |
| 166 | 57 % | 65 % |
| 183 | 77 % | 60 % |

Pre-registered success needed a lower line-length error and the recovery within 15 points for at least 4 of 5 drops. The line-length error falls, but the recovery is within 15 points for only 3 of 5: **the test fails on its second criterion.** Recovery varies from drop to drop (37 % to 77 % here) far more than height and wind explain.

| drop | height (ft) | wind (mph, deg off nose) | coverage | measured (ft) | 22d | 22e |
|---|---|---|---|---|---|---|
| 101 | 170 | 10, 60 | 0.5 | 825 | 930 | 756 |
| 101 | 170 | 10, 60 | 1 | 638 | 726 | 535 |
| 101 | 170 | 10, 60 | 2 | 315 | 397 | 171 |
| 101 | 170 | 10, 60 | 3 | 75 | 151 | 41 |
| 103 | 245 | 3, 30 | 0.5 | 863 | 968 | 789 |
| 103 | 245 | 3, 30 | 1 | 578 | 744 | 546 |
| 103 | 245 | 3, 30 | 2 | 278 | 370 | 156 |
| 103 | 245 | 3, 30 | 3 | 75 | 124 | 34 |
| 134 | 199 | 6, 45 | 0.5 | 840 | 975 | 796 |
| 166 | 227 | 5, 60 | 0.5 | 758 | 993 | 796 |
| 166 | 227 | 5, 60 | 1 | 585 | 734 | 497 |
| 166 | 227 | 5, 60 | 2 | 278 | 292 | 90 |
| 166 | 227 | 5, 60 | 3 | 0 | 77 | 14 |
| 183 | 289 | 4, 40 | 0.5 | 810 | 947 | 740 |
| 183 | 289 | 4, 40 | 1 | 608 | 731 | 490 |
| 183 | 289 | 4, 40 | 2 | 398 | 375 | 116 |
| 183 | 289 | 4, 40 | 3 | 105 | 130 | 23 |

What the rows show: taking the lost share off the whole load fixes the long 0.5 and 1 gal/100 sq ft lines but cuts the 2-3 gal/100 sq ft lines by up to a factor of 3 (drop 183 at 2: 398 ft measured, 116 predicted, 375 without losses). Drop 101 lost 63 % of its water and still laid a long dense line. The missing liquid is not a uniform share of the cloud: it is mostly fine spray from the thin edges, which the grid misses or which drifts off, while the dense core lands. A loss that thins the fringe rather than the whole pattern is the next form to try; it needs a fresh test set.

Drop 190 (seen, not in the test): RMS log error 22d 0.40, 22e 0.57; recovery 71 % measured, 68 % predicted.


## Chapter 22f: where the lost liquid comes from (cross-validation, not a clean test)

Plan: water_release/chap22f_fringe_plan.json (commit f12fd48). Every low-viscosity drop of the Gum-Thickener Study has now been seen, and no other public source gives the recovered share per drop, so this compares two forms by cross-validation on those 24 drops; it is not a test. Both forms have two parameters fitted on the recovered shares only, so the line lengths are predictions for both.

- uniform (22e): the landed pattern is the whole pattern scaled by f = exp(-(m0 + m1 w) h / 100)
- fringe: a layer L = (d0 + d1 w) h / 100 gal/100 sq ft is lost off every point of the pattern; thin fringes vanish, the dense core keeps most of its liquid

| form | held out | RMS log error, all levels | levels <= 1 | levels >= 2 | recovered share, RMS (points) |
|---|---|---|---|---|---|
| uniform | one drop at a time | 0.50 | 0.33 | 0.53 | 13.1 |
| uniform | water <-> unthickened | 0.54 | 0.42 | 0.56 | 16.6 |
| fringe | one drop at a time | 0.61 | 0.23 | 0.67 | 12.0 |
| fringe | water <-> unthickened | 0.61 | 0.23 | 0.66 | 14.9 |

Fitted on all 24 drops: fringe layer d0 = 0.017, d1 = 0.0058 per mph (gal/100 sq ft per 100 ft of fall); uniform m0 = 0.092, m1 = 0.0194.

By the rule set beforehand the **uniform** form is preferred. The fringe form does not do better on these drops. 

| model | <= 1 gal/100 sq ft: RMS log, bias | 2-4: RMS log, bias | >= 5: RMS log, bias |
|---|---|---|---|
| no loss | 0.28, +0.16 | 1.19, +0.72 | 0.26, +0.13 |
| uniform (one out) | 0.33, -0.23 | 0.90, -0.25 | 0.10, +0.01 |
| fringe (one out) | 0.23, +0.08 | 1.09, +0.60 | 0.24, +0.12 |

Where the errors sit (bias > 0: too long). With no loss at all the model is slightly too long on the thin lines and about twice too long on the 2-4 gal/100 sq ft lines. The uniform form scores better overall only because shrinking the whole load also shrinks that over-prediction, while it makes the thin lines too short. The fringe form gets the thin lines right and leaves the dense-line error where it was. So the 22e reading was only half right: the lost liquid does behave like fringe spray, but the dense-line error comes from the cloud itself, which is too peaky for these S-2T drops (its core was fitted to longest-line table values from many aircraft). The next step would be the cloud core, not the loss; either way the result rests on drops already looked at; it needs a clean test on new drops with the recovered share recorded, and none is public.


## Chapter 22g: predicting the cloud from first principles

Plan: water_release/chap22g_cloud_plan.json (frozen in commit 99d5196 before the model was run on any drop; the whole-load variant used here added in caf7594 before it was scored). The model follows the load from the tank to the ground: it leaves at the measured flow as a liquid mass, is decelerated and flattened by drag, breaks when the Bond-number clock of Simpkins & Bales (1972) runs out, becomes drops drawn from the gamma distributions Legendre (2024) measured for ligament, bag-rim and bag-film breakup, and those drops fall with Clift-Gauvin drag through the wind, evaporating as they go. **No constant in it is fitted to any ground-pattern data**; they come from the papers listed at the end. The chapter 22c patchiness is not used: the cloud produces its own.

Two checks it had to pass before it saw a drop. Terminal speeds against Gunn & Kinzer: within 3 % on average over 0.5-3 mm, which is why the Liu deformation factor Denner adds was dropped (21 % low in free fall, being calibrated for spray just after breakup). And breakup times, which come out at 0.6-0.9 s, against the B-17 and PB4Y2 film studies Honeywell (1973) reports.

What the model says happens over the 24 drops: the mass breaks 0.8 s after release, 218 ft above the ground, and the drops land over a strip 481 ft wide on average.

| on the 24 low-viscosity gum-study drops (247 line lengths) | RMS log error | within a factor of 2 | thin lines (<= 1) | dense lines (2-4) |
|---|---|---|---|---|
| cloud model, coverage on 5 ft cells (nothing fitted) | 0.47 | 90 % | 0.33 (bias -0.19) | 0.85 (bias +0.33) |
| cloud model, coverage on 15 ft cells (nothing fitted) | 0.79 | 82 % | 0.65 (bias -0.54) | 1.41 (bias -0.96) |
| chapter 22d, fitted on 75 table rows and 21 maps | 0.66 | 85 % | 0.28 (bias +0.16) | 1.19 (bias +0.72) |

On 5 ft cells the first-principles model is **better than the fitted one** (0.48 against 0.66, 90 % against 85 % within a factor of 2), having been told nothing about drop tests. The pre-registered bar (no worse than 1.2 x the fitted model) is met.

**Two things to read with care.**

1. *Resolution matters as much as the physics.* A "line length" is the length where coverage reaches a level, and coverage depends on the area you average over. On 5 ft cells the model gives drop 102 250 ft above 2 gal/100 sq ft; on the 15 ft cells that match the study's own 4.6 m cup spacing, 15 ft; the measurement, kriged from those cups, is 195 ft. The two resolutions bracket the measurement and bracket zero bias at the dense levels (+0.33 and -0.96), so the agreement at 5 ft is partly a choice of grid, not purely physics. The 5 ft cell was fixed earlier, for reading the report maps in chapter 22c.
2. *An earlier version of this section was wrong.* It reported the dense lines as twelve times too long. That was Monte-Carlo noise: with 9 000 simulated drops the few drops per cell made spurious dense cells, and taking the maximum across the track picked them up. The number of drops was raised until the answer stopped moving (100000 per drop; at 5 ft cells drop 102 goes 855 ft at 2 gal/100 sq ft with 3 000 drops, 690 with 30 000, 250 with 100 000, and holds there at 300 000).

Share reaching the ground: measured 37-79 %, model 67-87 %, RMS 17 points, and the model evaporates 26 % on average. That is already an upper bound, since it treats every drop as isolated while Denner notes the spray core sits near saturation, and it still cannot reach the largest measured losses. Denner found the same on an AG600 test: 41 % recovered, 4-18 % explained by evaporation, the rest left to wake entrainment. **How much of a load reaches the ground is the one thing none of these models predicts**, and the aircraft wake is the likeliest missing cause.

The practical reading for this book: the shape and length of a drop can be predicted from published physics, without any drop-test fitting, which is what a planner needs to choose a height and speed. How much of the load arrives cannot, so a safety margin on volume is still a measurement, not a calculation.

### Sources used for this model

| source | what was taken |
|---|---|
| Simpkins & Bales (1972), J. Fluid Mech. 55, 629 | breakup clock t* = 65 B^-1/4, onset at t* ~ 1, mass drag C_D 2.5 |
| Honeywell / Swanson (1973), High Altitude Retardant Drop Mechanization Study, Contract 26-2888 | acceleration-driven breakup, tenfold flattening of the mass before breakup, breakup times from B-17 and PB4Y2 films, Gunn & Kinzer terminal speeds |
| Legendre (2024), via Denner (2026), arXiv 2603.11855 | drop sizes: gamma distributions, k 4.7 / 4 / 11 with mean radii 339 / 669 / 319 um |
| Clift & Gauvin (1971); Beard & Pruppacher (1971); Stull (2011) | drop drag, Sherwood number, wet-bulb temperature |
| Amorim (2011) Part I, Int. J. Wildland Fire 20, 384 | tank exit speed and initial jet radius |
| Amorim (2011) Part II, Int. J. Wildland Fire 20, 394 | Marseille 2000 and Marana 2005 drop conditions; a fitted model reaches 90 % within a factor of 2 |
| USDA FS NTDP 1351-2802 (2017), Gum-Thickener Study | the 24 low-viscosity drops tested here |

![cloud model](chap22_cloud.png)


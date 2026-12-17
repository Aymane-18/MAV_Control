# Chapter 23: predicting the cloud

Chapter 22 asked how long a line a drop lays, and answered it by fitting models to the drop tests. This chapter asks a
different question with a different method: can the cloud, and the pattern it leaves, be predicted from published physics
alone? It depends on chapter 22 only for its data (the drop tests) and for the fitted model it is measured against.

## 23.1 The cloud from first principles

Plan: water_release/chap23_cloud_plan.json (frozen in commit 99d5196 before the model was run on any drop; the whole-load variant used here added in caf7594 before it was scored). The model follows the load from the tank to the ground: it leaves at the measured flow as a liquid mass, is decelerated and flattened by drag, breaks when the Bond-number clock of Simpkins & Bales (1972) runs out, becomes drops drawn from the gamma distributions Legendre (2024) measured for ligament, bag-rim and bag-film breakup, and those drops fall with Clift-Gauvin drag through the wind, evaporating as they go. **No constant in it is fitted to any ground-pattern data**; they come from the papers listed at the end. The chapter 22c patchiness is not used: the cloud produces its own.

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


## 23.2 Where the rest of the load goes

Plan: water_release/chap23_wake_plan.json (commit 3a206ee, frozen before either stage was run). Section 23.1 predicts the shape of a drop well but says 67-87 % of the load lands where 37-79 % was measured. Two candidates were tested in order, cheapest first, on the same 24 drops. Neither is fitted: the grid is documented, the vortex model is classical lifting-line theory, the aircraft figures are published specifications.

**Stage A, the grid only catches part of the pattern.** The cups cover 2,010 x 225 ft, and the model's patterns are 215 to 709 ft wide, so some of the liquid lands beyond the cups and is counted as lost. Counting only what falls inside that rectangle:

| predicted share reaching the ground | RMS error (points) | bias (points) |
|---|---|---|
| everything that lands (23.1) | 17.2 | +11.9 |
| only what lands on the cup grid | 26.1 | -16.2 |
| with the wake, everything that lands | 18.1 | +13.2 |
| with the wake, on the cup grid | 24.9 | -15.9 |

The grid cut swings the error from +12 points (too much lands) to -16 (too little): it overshoots. The truth sits between the two, and what sits between them is the width of the pattern. The model throws too much fine spray too far sideways; where it predicts a narrow pattern it is right (drop 103: 261 ft wide, 73 % predicted against 66 % measured), where it predicts a wide one it is badly wrong (drop 130: 707 ft wide, 15 % on the grid against 63 % measured). So the finite grid is a real effect and must be in any comparison, but it is not the answer by itself.

**Stage B, the wing-tip vortices.** For this aircraft at this weight and speed the trailing pair carries a circulation of about 88 m2/s, sits 17 m apart and sinks at 0.8 m/s, giving about 1.4 m/s of downwash on the centreline. Adding it changes almost nothing:

| line lengths | RMS log error | within a factor of 2 |
|---|---|---|
| 23.1 model, 5 ft cells | 0.475 | 90 % |
| with the wake, 5 ft cells | 0.462 | 90 % |
| 23.1 model, 15 ft cells | 0.793 | 82 % |
| with the wake, 15 ft cells | 0.875 | 81 % |

It widens each pattern by 30-50 ft, improves the line lengths on 5 ft cells in the third decimal, makes them slightly worse on 15 ft cells, and leaves the recovered share as far out as before. **Both stages fail their pre-registered bar** (recovered-share error under 10 points with the line lengths no worse than 0.47).

The useful conclusion is a negative one, and it is worth stating plainly: for an airtanker this size the wake vortices are too weak to lose a third of a load. Their induced speeds are around 1 m/s against fall speeds of 4-8 m/s for the drops that carry the volume. Denner reached the same dead end from the other side, finding evaporation could explain only 4-18 % of a 59 % loss and pointing at the wake; this chapter puts a number on the wake and it is too small. What is left is the breakup itself: if more of the load leaves the aircraft as fine spray than the Legendre distributions say, both the missing volume and the excess width follow at once. Testing that needs measured drop sizes from a full-scale release, which is the measurement nobody has published.


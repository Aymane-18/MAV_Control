# Chapter 20: nozzle flow and jet reaction force against measurements

Data: Yamauchi et al. (2023) Development of a remotely controllable 4 m long aerial-hose-type firefighting robot. Front. Robot. AI 10:1273676, doi:10.3389/frobt.2023.1273676 (open access, CC BY 4.0). measurements read from the published Figure 4 (the raw data is available from the authors on request; not obtained); digitised 2026-12-17 (page 8 rendered at 400 dpi; axes calibrated from the tick-label centres (linear fit, max residual 1.7 px); markers located by colour and their pixel centroids converted with that calibration). Reading uncertainty: 0.6 N, 0.4 L/min, 0.003 MPa; the experiment's own uncertainty is not reported.

Plan (frozen and committed before the model was written): published model (Table 1 coefficients, equations 2-7 as printed, F = rho Q^2 / A_nzls), no parameter changed: predict the eight Figure 4C forces and the twelve Figure 4B flows. Secondary: one parameter, the jet contraction coefficient Cc (effective jet area Cc * A_nzls in the exit velocity head and in the momentum flux), fitted by least squares to the twelve Figure 4B flows only (4 m, two-unit robot), then used unchanged to predict the eight Figure 4C forces (2 m, single-unit rig: a different configuration and a different quantity).

*Figure 4C is printed in the paper, so the measured forces were seen before this plan was written; the split is about which data each version may use, not about blindness.*

## Reproducing the authors' simulation

The equations were implemented as printed. Difference from the authors' own simulated curves (digitised):

| outlet | 0.4 MPa | 0.5 | 0.6 | 0.7 | 0.8 |
|---|---|---|---|---|---|
| Q1r | +6.5 % | +7.0 % | +7.1 % | +7.2 % | +7.2 % |
| Q1p | +6.4 % | +6.9 % | +7.0 % | +7.0 % | +7.1 % |
| Q2r | +0.5 % | +1.0 % | +1.1 % | +1.1 % | +1.1 % |
| Q2p | -0.2 % | +0.7 % | +1.1 % | +1.3 % | +1.5 % |

Force of the single head unit at 0.8 MPa: -4.6 % against the authors' line. The middle unit is reproduced within about 1 %, the head unit within about 7 %; the remaining gap means the authors' code differs from the printed equations in a way the paper does not show (correcting the apparent typo in equation 2, Q1r + Q2p -> Q1r + Q1p, changes the flows by less than 0.5 %).

## Force on the mount (Figure 4C: 2 m rig, head unit only, four jets straight down)

| P (MPa) | measured (N) | published model (N) | error | Cc fitted on flows (N) | error |
|---|---|---|---|---|---|
| 0.115 | 12.9 | 16.6 | +28.3 % | 15.4 | +19.0 % |
| 0.224 | 26.1 | 32.4 | +24.0 % | 30.1 | +15.0 % |
| 0.314 | 37.2 | 45.5 | +22.2 % | 42.2 | +13.3 % |
| 0.413 | 49.9 | 59.8 | +19.9 % | 55.5 | +11.2 % |
| 0.503 | 62.2 | 72.8 | +17.1 % | 67.5 | +8.6 % |
| 0.593 | 73.7 | 85.8 | +16.5 % | 79.6 | +8.0 % |
| 0.682 | 84.8 | 98.8 | +16.6 % | 91.6 | +8.1 % |
| 0.782 | 99.1 | 113.2 | +14.3 % | 105.0 | +6.0 % |

- published model: mean error +19.9 %, largest 28.3 %, RMS 10.5 N
- with Cc = 0.816 fitted to the twelve flow measurements of the other rig: mean error +11.1 %, largest 19.0 %, RMS 5.3 N

## Flow per outlet (Figure 4B: 4 m robot, two units)

| outlet | P (MPa) | measured (L/min) | published model | error | Cc fitted |
|---|---|---|---|---|---|
| Q1r | 0.6 | 38.87 | 40.84 | +5.1 % | 36.78 (-5.4 %) |
| Q1r | 0.7 | 44.13 | 44.12 | -0.0 % | 39.73 (-10.0 %) |
| Q1r | 0.8 | 46.76 | 47.16 | +0.9 % | 42.47 (-9.2 %) |
| Q1p | 0.6 | 39.34 | 43.21 | +9.8 % | 38.37 (-2.5 %) |
| Q1p | 0.7 | 43.35 | 46.67 | +7.7 % | 41.45 (-4.4 %) |
| Q1p | 0.8 | 47.42 | 49.89 | +5.2 % | 44.31 (-6.6 %) |
| Q2r | 0.6 | 37.65 | 44.91 | +19.3 % | 39.51 (+4.9 %) |
| Q2r | 0.7 | 41.84 | 48.51 | +15.9 % | 42.68 (+2.0 %) |
| Q2r | 0.8 | 44.87 | 51.86 | +15.6 % | 45.62 (+1.7 %) |
| Q2p | 0.6 | 38.36 | 47.73 | +24.4 % | 41.36 (+7.8 %) |
| Q2p | 0.7 | 41.68 | 51.56 | +23.7 % | 44.67 (+7.2 %) |
| Q2p | 0.8 | 44.39 | 55.12 | +24.2 % | 47.75 (+7.6 %) |

Published model: head unit flows +4.8 % on average (largest 9.8 %), middle unit +20.5 % (largest 24.4 %). The paper reports about 10 % and 20 %.

## What this supports

- Steady flow of the head unit within about 5 %, and the steady jet reaction force of a unit within about 28 % (published model, always too high) for 0.1-0.8 MPa, 6 mm outlets, this hardware.
- The middle unit's flow is over-predicted by up to about 20 %: losses where the flow divides are not captured well, so a model of one more unit downstream is less reliable.
- A single jet-contraction coefficient fitted to the flows of the other rig (Cc = 0.816) halves the force error (RMS 10.5 -> 5.3 N, mean +20 % -> +11 %) but makes the head-unit flows 2-10 % low, so flow and force errors do not share one cause such as a contracted jet.
- The relative force error falls as the pressure rises (about +28 % at 0.1 MPa, +14 % at 0.8 MPa with the published model): part of the gap behaves like a constant offset of a few newtons, not a scale error.
- The published model's force error found here (+20 % on average) matches the paper's own statement ("approximately 20 % greater"), which checks the digitising and this implementation independently.
- Not supported: start-up and shut-down transients, other nozzle sizes or pressures, moving or tilted nozzles, where the water lands (chapter 22).

Release interface check (four jets down -> force straight up, equal to the unit force): pass.

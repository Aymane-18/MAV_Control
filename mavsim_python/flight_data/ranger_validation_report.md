# Chapter 19: Ranger 2400 model against withheld flights

1774 starting points (every 5 s) on the 20 evaluation laps [86, 87, 88, 89, 90, 91, 92, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 110, 111]; none of these laps was used to fit or to choose anything.
Each prediction starts from the INAV real-time state estimate (available at that moment) and runs open loop with the logged servo, throttle and battery inputs and the logged wind, for 10 s.

- **hold**: attitude and rates frozen, position moving on at the starting ground velocity
- **prior**: the model with prior coefficients (geometry and typical values only)
- **fitted**: coefficients identified on the development laps (output error, 2 s windows)
- **fitted, INAV wind only**: the same without the gust measured by the accelerometers at the start

## Median absolute error (best in bold)

| quantity | horizon | hold | prior | fitted | fitted, INAV wind only |
|---|---|---|---|---|---|
| position (m) | 0.5 s | 0.44 | 0.39 | **0.34** | 0.44 |
| position (m) | 1 s | 1.10 | 1.18 | **0.75** | 0.93 |
| position (m) | 2 s | 3.02 | 5.69 | **2.00** | 2.35 |
| position (m) | 5 s | **11.31** | 56.52 | 12.73 | 13.99 |
| position (m) | 10 s | **23.68** | 135.97 | 55.12 | 56.86 |
| velocity (m/s) | 0.5 s | 0.82 | 0.93 | **0.42** | 0.77 |
| velocity (m/s) | 1 s | 1.45 | 2.56 | **0.85** | 1.09 |
| velocity (m/s) | 2 s | 2.47 | 7.30 | **1.88** | 2.13 |
| velocity (m/s) | 5 s | **3.21** | 28.65 | 6.24 | 6.95 |
| velocity (m/s) | 10 s | **3.95** | 28.83 | 13.92 | 14.18 |
| roll (deg) | 0.5 s | 3.10 | 10.31 | **1.42** | 2.51 |
| roll (deg) | 1 s | 5.10 | 21.09 | **2.62** | 2.98 |
| roll (deg) | 2 s | 9.10 | 41.18 | **4.47** | 4.71 |
| roll (deg) | 5 s | 11.60 | 58.59 | **6.96** | 7.28 |
| roll (deg) | 10 s | 12.00 | 73.54 | **9.51** | 10.21 |
| pitch (deg) | 0.5 s | 1.10 | 2.34 | **0.70** | 1.02 |
| pitch (deg) | 1 s | 2.00 | 4.28 | **1.79** | 2.10 |
| pitch (deg) | 2 s | **3.00** | 12.14 | 4.06 | 4.61 |
| pitch (deg) | 5 s | **3.50** | 34.30 | 6.68 | 7.06 |
| pitch (deg) | 10 s | **4.60** | 40.32 | 9.07 | 9.66 |
| heading (deg) | 0.5 s | 3.30 | 3.12 | **1.30** | 5.57 |
| heading (deg) | 1 s | 6.00 | 8.24 | **2.28** | 3.11 |
| heading (deg) | 2 s | 10.40 | 29.85 | **5.24** | 5.50 |
| heading (deg) | 5 s | **13.80** | 135.85 | 17.26 | 17.43 |
| heading (deg) | 10 s | **16.70** | 96.95 | 44.22 | 46.74 |
| rates (deg/s) | 0.5 s | 10.32 | 26.65 | **7.74** | 10.48 |
| rates (deg/s) | 1 s | 13.93 | 25.90 | **8.54** | 10.51 |
| rates (deg/s) | 2 s | 19.72 | 39.38 | **9.58** | 10.37 |
| rates (deg/s) | 5 s | 20.70 | 69.12 | **13.47** | 13.82 |
| rates (deg/s) | 10 s | 21.45 | 89.96 | **16.41** | 17.15 |

## 90th percentile

| quantity | horizon | hold | prior | fitted | fitted, INAV wind only |
|---|---|---|---|---|---|
| position (m) | 0.5 s | 1.02 | 0.80 | **0.78** | 0.99 |
| position (m) | 1 s | 2.69 | 2.18 | **1.48** | 2.33 |
| position (m) | 2 s | 9.09 | 9.04 | **3.65** | 6.01 |
| position (m) | 5 s | 45.61 | 72.88 | **22.65** | 35.15 |
| position (m) | 10 s | 127.84 | 202.54 | **101.42** | 104.08 |
| velocity (m/s) | 0.5 s | 2.34 | 1.83 | **0.87** | 2.19 |
| velocity (m/s) | 1 s | 4.53 | 4.42 | **1.60** | 2.83 |
| velocity (m/s) | 2 s | 8.65 | 11.09 | **3.51** | 5.85 |
| velocity (m/s) | 5 s | 16.54 | 34.84 | **12.26** | 15.55 |
| velocity (m/s) | 10 s | **21.64** | 39.58 | 27.64 | 27.25 |
| roll (deg) | 0.5 s | 8.30 | 16.81 | **4.33** | 6.28 |
| roll (deg) | 1 s | 15.40 | 34.40 | **7.07** | 7.99 |
| roll (deg) | 2 s | 27.40 | 64.17 | **11.57** | 12.12 |
| roll (deg) | 5 s | 35.77 | 97.87 | **16.77** | 19.69 |
| roll (deg) | 10 s | 35.37 | 117.33 | **32.01** | 36.70 |
| pitch (deg) | 0.5 s | 3.57 | 7.87 | **1.98** | 3.28 |
| pitch (deg) | 1 s | 6.37 | 15.19 | **4.88** | 7.84 |
| pitch (deg) | 2 s | **9.90** | 24.62 | 11.03 | 16.36 |
| pitch (deg) | 5 s | **9.50** | 65.14 | 28.52 | 27.01 |
| pitch (deg) | 10 s | **12.70** | 67.31 | 37.97 | 43.67 |
| heading (deg) | 0.5 s | 11.10 | 8.01 | **3.06** | 11.25 |
| heading (deg) | 1 s | 22.07 | 18.36 | **6.04** | 7.98 |
| heading (deg) | 2 s | 40.70 | 49.02 | **13.91** | 15.38 |
| heading (deg) | 5 s | 81.85 | 171.42 | **45.03** | 47.05 |
| heading (deg) | 10 s | 118.28 | 163.34 | **99.97** | 108.59 |
| rates (deg/s) | 0.5 s | 22.16 | 43.04 | **15.96** | 22.53 |
| rates (deg/s) | 1 s | 30.13 | 43.52 | **16.96** | 25.08 |
| rates (deg/s) | 2 s | 40.36 | 59.73 | **18.84** | 28.40 |
| rates (deg/s) | 5 s | 42.75 | 97.99 | **39.27** | 39.54 |
| rates (deg/s) | 10 s | **41.59** | 130.12 | 44.30 | 44.96 |

Numerical check: halving the integration step (16 ms to 8 ms) changes the 10 s predictions by at most 0.001 m and 0.004 deg, far below the errors above.

## Identified coefficients

| coefficient | prior | identified | moved (prior sd) | note |
|---|---|---|---|---|
| CL0 | +0.350 | -0.1618 | -1.71 | Clark Y-like airfoil at zero body angle |
| CLa | +5.500 | +8.0000 | +1.67 | at a bound |
| CLq | +7.000 | +7.0000 | +0.00 | fixed (not identifiable here) |
| CLde | -0.100 | -0.1000 | +0.00 | fixed (not identifiable here) |
| CDp | +0.040 | +0.0726 | +1.09 | typical for a clean trainer-like airframe |
| kT1 | +0.060 | +0.0000 | -1.50 | at a bound |
| kT2 | -0.015 | +0.0500 | +3.25 | at a bound |
| CY0 | +0.000 | -0.1554 | -3.11 | symmetric |
| CYb | -0.350 | -2.0000 | -5.50 | at a bound |
| CYp | +0.000 | +0.0000 | +0.00 | fixed (not identifiable here) |
| CYr | +0.000 | +0.0000 | +0.00 | fixed (not identifiable here) |
| CYda | +0.000 | +0.0000 | +0.00 | fixed (not identifiable here) |
| CYdr | +0.050 | +0.1283 | +0.78 | rudder side force (sign as the yaw-left rudder command) |
| Cl0 | +0.000 | -0.0038 | -0.19 | symmetric |
| Clb | -0.080 | -0.0588 | +0.11 | high wing |
| Clp | -0.500 | -0.0310 | +0.47 | roll damping, high aspect ratio |
| Clr | +0.100 | -0.0088 | -1.09 | typical |
| Clda | -0.100 | -0.0045 | +0.32 | larger aileron PWM rolls left |
| Cldr | +0.000 | +0.0000 | +0.00 | fixed (not identifiable here) |
| kLt | +0.000 | +0.0000 | +0.00 | fixed (not identifiable here) |
| Cm0 | +0.000 | +0.0038 | +0.04 | trim |
| Cma | -1.000 | -0.0775 | +0.46 | statically stable |
| Cmq | -15.000 | -3.0837 | +0.40 | pitch damping |
| Cmde | +0.300 | +0.0193 | -0.47 | larger elevator PWM pitches the nose up |
| kMt | +0.000 | -0.0000 | -0.00 | thrust line offset, N m per V^2 |
| Cn0 | +0.000 | +0.0164 | +1.64 | symmetric |
| Cnb | +0.060 | +0.1960 | +0.68 | weathercock stability |
| Cnp | -0.050 | -0.0991 | -0.98 | typical |
| Cnr | -0.080 | -0.0754 | +0.02 | yaw damping |
| Cnda | +0.000 | +0.0000 | +0.00 | fixed (not identifiable here) |
| Cndr | -0.030 | -0.0163 | +0.14 | larger rudder PWM yaws left |
| kNt | +0.000 | -0.0002 | -0.04 | propeller, N m per V^2 |

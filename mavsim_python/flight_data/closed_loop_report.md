# Chapter 19, closed loop: the model flown by the rebuilt INAV autopilot, against withheld flights

413 starting points (every 20 s) on the 20 evaluation laps; none was used to fit or choose anything.
From each start, the closed loop (identified Ranger 2400 model + rebuilt INAV autopilot) flies the mission on its own: only the state, the autopilot integrators, the throttle trim, the INAV wind estimate and the battery voltage at the start are used; nothing later is fed back.

- **hold**: attitude frozen, position moving on at the starting ground velocity
- **open loop**: the chapter 19 model driven by the RECORDED servo and throttle commands (it needs the future commands)
- **closed loop**: the model flown by the rebuilt autopilot (needs no recorded commands)

## Median absolute error (best in bold)

| quantity | horizon | hold | open loop | closed loop |
|---|---|---|---|---|
| position (m) | 5 s | 9.4 | 10.5 | **7.1** |
| position (m) | 10 s | 22.0 | 41.2 | **13.6** |
| position (m) | 30 s | 219.6 | 235.4 | **34.2** |
| position (m) | 60 s | 787.1 | 374.5 | **57.4** |
| altitude (m) | 5 s | 3.2 | 3.8 | **1.8** |
| altitude (m) | 10 s | 6.9 | 12.3 | **2.1** |
| altitude (m) | 30 s | 22.8 | 77.0 | **3.4** |
| altitude (m) | 60 s | 54.6 | 204.8 | **6.1** |
| speed (m/s) | 5 s | **0.8** | 2.3 | 1.4 |
| speed (m/s) | 10 s | **1.3** | 3.9 | 1.5 |
| speed (m/s) | 30 s | 2.4 | 5.7 | **2.4** |
| speed (m/s) | 60 s | 2.5 | 7.0 | **2.4** |
| roll (deg) | 5 s | 11.2 | 6.7 | **5.6** |
| roll (deg) | 10 s | 11.1 | 9.3 | **7.2** |
| roll (deg) | 30 s | 10.5 | 20.6 | **6.4** |
| roll (deg) | 60 s | 12.1 | 24.7 | **9.3** |
| pitch (deg) | 5 s | **3.8** | 6.7 | 4.9 |
| pitch (deg) | 10 s | 5.5 | 8.3 | **5.1** |
| pitch (deg) | 30 s | 6.5 | 20.2 | **4.7** |
| pitch (deg) | 60 s | 6.1 | 21.3 | **4.7** |
| heading (deg) | 5 s | 15.1 | 17.8 | **12.2** |
| heading (deg) | 10 s | 18.5 | 42.3 | **11.6** |
| heading (deg) | 30 s | 126.8 | 88.4 | **10.3** |
| heading (deg) | 60 s | 130.3 | 85.1 | **13.0** |

## 90th percentile

| quantity | horizon | hold | open loop | closed loop |
|---|---|---|---|---|
| position (m) | 5 s | 48.8 | 19.2 | **18.5** |
| position (m) | 10 s | 141.4 | 79.6 | **40.9** |
| position (m) | 30 s | 578.1 | 420.2 | **73.5** |
| position (m) | 60 s | 1137.0 | 679.3 | **140.1** |
| altitude (m) | 5 s | 9.5 | 12.7 | **6.7** |
| altitude (m) | 10 s | 20.6 | 69.7 | **9.1** |
| altitude (m) | 30 s | 74.2 | 192.2 | **16.0** |
| altitude (m) | 60 s | 147.1 | 349.9 | **23.6** |
| speed (m/s) | 5 s | **3.5** | 6.7 | 4.0 |
| speed (m/s) | 10 s | 5.4 | 15.9 | **4.4** |
| speed (m/s) | 30 s | 7.5 | 14.9 | **5.4** |
| speed (m/s) | 60 s | 7.4 | 16.5 | **6.1** |
| roll (deg) | 5 s | 35.8 | **16.7** | 18.4 |
| roll (deg) | 10 s | 37.1 | 31.0 | **25.6** |
| roll (deg) | 30 s | 37.6 | 69.1 | **21.8** |
| roll (deg) | 60 s | 39.0 | 87.0 | **29.7** |
| pitch (deg) | 5 s | **10.1** | 25.9 | 12.9 |
| pitch (deg) | 10 s | 14.2 | 41.8 | **11.4** |
| pitch (deg) | 30 s | 16.3 | 61.7 | **11.7** |
| pitch (deg) | 60 s | 17.1 | 67.2 | **11.8** |
| heading (deg) | 5 s | 87.6 | 39.5 | **31.7** |
| heading (deg) | 10 s | 133.2 | 105.8 | **40.1** |
| heading (deg) | 30 s | 172.5 | 159.8 | **42.1** |
| heading (deg) | 60 s | 170.8 | 156.1 | **100.3** |

## Whole laps flown by the closed loop from the start of the lap

| lap | duration (s) | waypoints reached sim / real | timing at last common waypoint (s) | mean speed sim - real (m/s) | track distance median / 90% / max (m) | altitude at the same place, RMS (m) | altitude at the same time, RMS (m) |
|---|---|---|---|---|---|---|---|
| Lap086 | 498 | 18 / 16 | -68.8 | +3.48 | 12.3 / 32.5 / 61.1 | 20.4 | 42.2 |
| Lap087 | 449 | 18 / 16 | -59.8 | +4.24 | 13.5 / 48.3 / 123.7 | 25.2 | 41.9 |
| Lap088 | 454 | 17 / 16 | -10.6 | +1.05 | 10.8 / 29.0 / 47.0 | 11.1 | 8.5 |
| Lap089 | 463 | 17 / 16 | -10.7 | +1.31 | 10.3 / 32.4 / 54.6 | 14.1 | 11.2 |
| Lap090 | 441 | 18 / 16 | -33.3 | +2.92 | 12.3 / 33.2 / 66.5 | 16.8 | 26.1 |
| Lap091 | 467 | 18 / 16 | -48.8 | +3.51 | 13.9 / 38.7 / 65.8 | 18.1 | 35.4 |
| Lap092 | 409 | 17 / 16 | -11.8 | +1.45 | 6.8 / 23.2 / 78.5 | 33.0 | 33.2 |
| Lap095 | 425 | 17 / 16 | -11.7 | +1.35 | 8.9 / 30.1 / 69.8 | 53.5 | 54.1 |
| Lap096 | 430 | 17 / 16 | -21.2 | +1.73 | 8.8 / 27.6 / 78.1 | 16.1 | 15.1 |
| Lap097 | 452 | 17 / 16 | -21.9 | +1.39 | 12.5 / 32.8 / 84.9 | 28.1 | 31.9 |
| Lap098 | 419 | 18 / 16 | -42.9 | +2.99 | 11.8 / 43.6 / 110.3 | 24.2 | 29.9 |
| Lap099 | 448 | 18 / 16 | -45.6 | +3.59 | 11.5 / 32.2 / 116.9 | 24.7 | 35.3 |
| Lap100 | 492 | 17 / 16 | -16.7 | +1.15 | 7.7 / 22.0 / 92.9 | 24.0 | 26.6 |
| Lap101 | 511 | 21 / 16 | -105.5 | +6.94 | 20.7 / 53.8 / 96.0 | 33.6 | 63.3 |
| Lap102 | 515 | 19 / 16 | -72.8 | +4.22 | 9.4 / 32.6 / 67.1 | 18.3 | 51.4 |
| Lap103 | 520 | 17 / 16 | -23.4 | +1.36 | 6.8 / 24.4 / 62.4 | 9.5 | 18.7 |
| Lap104 | 515 | 17 / 16 | -17.1 | +0.78 | 7.8 / 30.9 / 74.6 | 18.4 | 22.8 |
| Lap105 | 445 | 18 / 16 | -54.1 | +3.65 | 16.1 / 57.2 / 119.4 | 29.0 | 35.1 |
| Lap110 | 482 | 18 / 16 | -50.4 | +3.29 | 9.7 / 33.3 / 72.2 | 22.2 | 39.1 |
| Lap111 | 477 | 18 / 16 | -43.7 | +2.63 | 10.0 / 33.2 / 67.1 | 20.8 | 31.5 |

Over the 20 laps (medians): track distance 10.6 m; altitude at the same place 21.5 m RMS (at the same time 32.6 m, which mostly measures the timing); the simulated aircraft flies +2.77 m/s faster on average and reaches the last common waypoint 8.4 % of the lap early.

## Notes

- The autopilot was rebuilt from the development laps only. Given INAV's own commands, its inner loops reproduce
  INAV's logged PID sums almost exactly (correlation 1.000); given the recorded states, its navigation layer
  reproduces INAV's roll command to about 3 deg and its pitch command to 0.8-1.9 deg (correlations 0.96-0.99).
  Throttle is the weakest part (15-110 us residual, depending on the lap).
- The simulated aircraft flies about 2.8 m/s faster than the real one at the same throttle, so over a whole lap it
  gets ahead of the real aircraft. A refit of drag and thrust in closed loop on development laps was tried and
  rejected: on other development laps it made position and altitude errors worse (60 s position 62 -> 98 m).
- The wind and battery voltage are held at their values at the start; gusts are not modelled.

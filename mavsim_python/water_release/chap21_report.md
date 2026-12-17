# Chapter 21: water released from the aircraft in flight (simulation study)

The Ranger 2400 model identified in chapter 19, flown by the INAV autopilot rebuilt in chapter 19, carries a 0.75 L tank with 0.5 kg of water on its centre of gravity (take-off mass 2.68 kg, maximum 3.5 kg). It flies the real mission from lap 90 (start of leg 3, climbing), and 20 s later the valve opens. Pressurised tanks hold 0.2 MPa of air above the water and release through a 4 mm nozzle 6 cm below the centre of gravity; the gravity dump opens a 3 cm door. Wind and battery voltage are held at their start values.

**Nothing here is validated as a coupled system**: no measurements of liquid release from an aircraft in flight exist for this or a similar aircraft. What each part rests on:

| part | evidence |
|---|---|
| aircraft | chapter 19: withheld real flights; good to ~2 s open loop and ~60 s in closed loop, inside Va 9-23 m/s, alpha 2-9 deg, bank < 44 deg |
| autopilot | chapter 19: INAV's own logs (tuned for the empty aircraft and not retuned here) |
| nozzle flow and jet force | chapter 20: steady state on a fixed rig; force about 20 % high there |
| tank air expansion, water head under load factor, instant valve, no slosh, no centre-of-gravity shift | assumptions, not tested |

Start: the angle of attack at the start comes from the measured lift (the accelerometer, as in chapter 19), raised for the extra weight; the recorded state alone implies 12.9 deg here (ground velocity minus a wind estimate that misses vertical gusts), outside the identified 2-9 deg, and the loaded aircraft would stall immediately.

## Results (from the moment the valve opens, against keeping the water)

| scenario | water out (g) | peak jet force (N) | altitude change (m) | pitch change (deg) | elevator change (% of travel) | Va range (m/s) | alpha max (deg) | load factor | outside the identified envelope |
|---|---|---|---|---|---|---|---|---|---|
| keep the water | 0 | 0.00 | +0.0 | +0.0 | +0.0 | 10.4-16.1 | 8.0 | 0.83-1.24 | no |
| jet down | 494 | 4.45 | +6.2 | -10.3 | -12.9 | 9.6-16.1 | 7.6 | 0.81-1.30 | no |
| jet down, force -20 % | 494 | 3.56 | +6.2 | -10.1 | -12.7 | 9.7-16.1 | 7.5 | 0.81-1.30 | no |
| jet down, adiabatic air | 296 | 4.45 | +3.7 | -6.8 | -8.3 | 9.9-16.1 | 7.8 | 0.81-1.26 | no |
| jet aft | 494 | 4.45 | -52.5 | -88.3 | -61.7 | 3.1-28.0 | 122.1 | -0.22-4.26 | yes, after 1.4 s (18 % of the time): **results after that are not credible** |
| gravity dump (3 cm door) | 500 | 0.81 | +6.9 | -9.1 | -11.5 | 9.9-15.9 | 7.2 | 0.81-1.27 | no |
| no water carried | 0 | 0.00 | +8.9 | -12.6 | -19.8 | 10.4-17.0 | 6.1 | 0.81-1.49 | no |

## Reading the results

- Carrying the water costs height on this climbing leg: just before release the aircraft with water is 4 m below the same aircraft flown empty. The autopilot was tuned for the empty aircraft and its altitude loop cannot hold the climb with 23 % more weight.
- A downward jet pushes up by about 4.5 N (a fifth of the weight) for a few seconds: the aircraft rises +6.2 m relative to keeping the water and the autopilot pitches -10.3 deg to hold its altitude target. With the chapter 20 force 20 % lower the effect barely changes.
- A jet pointing aft pushes the aircraft forward by 4.5 N (the cruise thrust is about 2 N) and, because the nozzle is 6 cm below the centre of gravity, it also pitches the nose up with 0.27 N m. The pitch-up comes first: the aircraft leaves the identified envelope 1.4 s after the valve opens, and what follows is not a prediction. How strongly it pitches depends on the identified pitch stiffness and elevator power, the weakest part of the chapter 19 model, so the size of this effect is the least certain number in this chapter. The design lesson holds either way: an aft-pointing nozzle below the centre of gravity is both extra thrust and a pitch-up moment.
- The gravity dump empties in about a second with almost no jet force; the effect is the sudden loss of 0.5 kg, which the autopilot absorbs as a small climb.

## Numerical checks

- Water bookkeeping: released + left - loaded = 5.0e-16 kg at most (all scenarios).
- Sign: when the downward jet starts, the jet force points up (body -z) and the aircraft gains height on the baseline: pass.
- Time step: halving it (16 ms -> 8 ms) changes the final altitude by 0.04 m and the pitch history by at most 0.10 deg.
- The jet loads are held over each step and the water mass uses the mean over the step; the specific force that weighs the water comes from the previous step (one step of lag, 16 ms).

## What would turn this into evidence

- A flight of this (or a similar) aircraft with a known tank, logging the valve command, tank pressure or water mass, and the usual telemetry; even one release would test the coupling.
- A static test of the actual 4 mm nozzle and tank: flow and thrust against tank pressure, including start-up.

## Follow-up: where the water lands

This chapter ends at the outlet. Section 23.4 of `chap23_report.md` feeds these simulated flights into the drop model of
chapter 23 and lands the water (a simulation study; no measurements exist to test it). For the downward jet and the gravity
dump, the aircraft's reaction to the release moves the ground pattern by half a metre or less, the same as random noise.

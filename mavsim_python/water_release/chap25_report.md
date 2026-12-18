# Chapter 25: a mixed-nozzle spray boom

Real booms often carry nozzles of more than one size. This chapter adds a
boom described nozzle by nozzle and tests it on a field trial that used
one: an Air Tractor 802A with CP09 straight-stream nozzles, two 0.078
orifices then one 0.125, repeating (Butts et al. 2022, Scientific Reports
12, 18017).

- Code: `water_release/mixed_boom.py`
- Plan, frozen before any run: `water_release/chap25_plan.json`
- Data: `water_release/agri/butts2022_at802a.json`
- Test: `tools/test_mixed_boom.py`; results `chap25_results.json`, figure
  `chap25_mixed_boom.png`
- Demo and video: `launch_files/chap25/`

## What was built

`mixed_boom.layout` places nozzles along the boom with a repeating orifice
pattern. `area_flow_shares` gives each orifice size its share of the flow
from the orifice areas. `composite` gives the percentiles of the
flow-weighted mixture of the groups' spectra. `spray_mixed` flies every
group through the same air with the chapter 24 model and merges the
result; each landed drop remembers the orifice it came from.

The flight model is the one fixed at the end of chapter 24 (ground-effect
wake, vortex decay 0.56 m/s, uniform wind, no turbulence). It was run
once; nothing was changed afterwards.

## What had to be assumed

The paper does not give the boom length, the nozzle positions, the full
drop-size distributions or the height of the wind measurement. Assumed:
boom 75 % of the span with 60 nozzles; Rosin-Rammler curves through each
orifice's Dv10 and Dv90; aircraft span 18.06 m and mass 5100 kg (from
memory); 1 % non-volatile. Boom length and mass were varied as
sensitivities.

## Results against the pass marks

| check | pass mark | result | |
|---|---|---|---|
| A. flow shares from orifice area | within 0.03 of 0.419 / 0.581 | 0.438 / 0.562 | pass |
| B. composite spectrum | Dv10, Dv50, Dv90 within 5 % of 148 / 366 / 656 um | 147 / 368 / 654 um | pass |
| C. deposit at nine stations | at least 6 of 9 within a factor of two of the field | 6 of 9 | pass |
| D. far-to-near ratio (23-61 m over 1-8 m) | 0.08-0.31 (field 0.157) | 0.147 | pass |

Check B also recovers the measured medians of the two orifices from the
fitted curves (354 and 377 um against 355 and 374) and 4.7 % of the volume
under 100 um against the reported 4.7 %.

### Check C station by station

Deposit in per cent of the application rate; distance from a datum one
swath width (21.9 m) downwind of the flight line.

| station, m | 1 | 2 | 4 | 8 | 16 | 23 | 30.5 | 45 | 61 |
|---|---|---|---|---|---|---|---|---|---|
| field mean | 6.60 | 4.82 | 7.61 | 6.99 | 2.41 | 1.23 | 1.47 | 0.64 | 0.74 |
| the paper's AGDISP 8.29 | 3.03 | 2.87 | 2.66 | 2.36 | 1.93 | 1.81 | 1.60 | 0.91 | 0.63 |
| model | 15.3 | 13.8 | 10.1 | 7.6 | 4.5 | 3.1 | 1.9 | 1.15 | 0.73 |
| model / field | 2.3 | 2.9 | 1.3 | 1.1 | 1.9 | 2.5 | 1.3 | 1.8 | 1.0 |
| AGDISP / field | 0.46 | 0.60 | 0.35 | 0.34 | 0.80 | 1.47 | 1.09 | 1.42 | 0.85 |

- The model and AGDISP both score 6 of 9, from opposite sides. The model
  is never below the field and is high by a factor of 1.0 to 2.9; AGDISP
  is low by a factor of two to three at the first four stations and close
  beyond 16 m.
- The model follows the shape of the field curve (the drop between 8 and
  23 m): far-to-near ratio 0.147 against 0.157 measured. AGDISP's curve is
  much flatter (0.453).
- The pass in C is not robust to what was assumed. Boom 65 % of the span
  gives 8 of 9, boom 85 % gives 4 of 9, mass 6100 kg gives 5 of 9; a
  second random seed gives 6 of 9. The true boom length is not known.
- The field values are readings from a figure, means of ten single
  passes, with standard errors of 15 to 30 % of the mean.

### The downwash question left by chapter 24i

In 24i the model put far more spray downwind of the block than AGDISP in
a 3.6 m/s crosswind, and the difference was traced to how fast the wake
brings spray down. This trial has the same crosswind and has
measurements:

- without any wake the model is far too high (2 of 9 within a factor of
  two; 29 % of the rate at the first station against 6.6 % measured);
- with its wake the model is still high near the datum (15 %);
- AGDISP is low there (3 %).

So the field lies between the two models. The model's wake brings spray
down too slowly, AGDISP's too fast, on this one trial with an assumed
boom. A shorter boom has the same effect on the model as a stronger
downwash, so the two cannot be told apart here.

The expectation written beforehand was wrong: the far stations were
expected to be too low, as in chapter 24, and they are not (1.0 to 2.5
times the field).

## What the mixed boom does

Same aircraft, flow and weather; not compared with data.

| boom | lands between the datum and 61 m | beyond 61 m or still aloft |
|---|---|---|
| mixed, as flown | 10.0 % | 5.7 % |
| one composite spectrum on every nozzle | 10.5 % | 5.7 % |
| every nozzle 0.078 | 11.1 % | 7.3 % |
| every nozzle 0.125 | 10.0 % | 4.7 % |

- The mixed boom behaves like a single boom with the composite spectrum,
  as expected: the two orifices' spectra are close (medians 355 and
  374 um).
- The difference between the two orifices shows where it should, in the
  fine end: 7.3 % against 4.7 % of the spray beyond 61 m or aloft, in
  line with their 6.2 % and 3.5 % of volume under 100 um.
- For this pair of nozzles, then, describing the boom nozzle by nozzle
  changes little. The module matters when the sizes differ more, or when
  they are placed unevenly along the boom (the demo has a "large at the
  tips" pattern); neither case has data here.

## Limits

- One trial, one condition, figure readings, and an assumed boom length
  that decides whether check C passes.
- The spectra are two-parameter curves through two percentiles.
- Flow shares from orifice area differ from the published ones by 0.02;
  the validation used the published shares.
- Everything listed at the end of the chapter 24 report still applies:
  no turbulence, uniform wind, and failures on release height and on two
  far-field datasets.
- Not available and worth asking the authors for: station values by pass,
  the boom drawing, the wind-tunnel distributions, the AGDISP input deck.

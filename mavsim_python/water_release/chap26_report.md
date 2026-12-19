# Chapter 26: calibrating the simulated aircraft with a pattern test

Before a spray aircraft works a field, it is flown over a line of
collectors. The deposit across the track is measured, overlapped with
itself at trial lane spacings, and the widest spacing that still gives an
even deposit is taken as the effective swath. This chapter does the same
to the simulated aircraft.

- Code: `water_release/swath.py`
- Plan, frozen before any run: `water_release/chap26_plan.json`
- Data: `water_release/agri/swath_calibration.json`
- Test: `tools/test_swath.py`; results `chap26_results.json`, figure
  `chap26_swath.png`
- Demo and video: `launch_files/chap26/`

## What was built

`swath.pattern` gives the single-pass deposit across the track.
`swath.overlap` adds neighbouring passes at a lane spacing, flown
racetrack (every pass the same way) or back-and-forth (every other pass
mirrored). `swath.cv` is the coefficient of variation of the sum, and
`swath.effective_swath` is the widest spacing whose CV stays within a
limit (15 % in US practice, 20 % in the Brazilian survey used here).

The flight model is the one fixed at the end of chapter 24. It was run
once; nothing was changed afterwards.

## The data, and what it can show

Two sources, both summaries:

- Antuniassi et al. (2022): mean effective swath by aircraft type from a
  Brazilian survey of pattern tests, five types, over many setups that the
  paper does not list.
- An Illinois extension note: an AT-802A gave 80 ft with the boom at 75 %
  of the span and 50 ft at 50 %, without conditions.

They can show whether the model's effective swath is of the right size and
scales the right way with aircraft and boom. They cannot validate a
particular setup. Two further sources in the Drive folder were not used;
the reasons are in the data file.

## What had to be assumed

For the survey, one generic setup for all five types: boom 75 % of span,
40 nozzles, height 3 m, a medium spectrum, 2 m/s headwind, no crosswind.
Aircraft masses and speeds are from memory. For the Illinois pair, the
AT-802A of chapter 25 at 3 m. Each pattern is 400,000 drops in 0.5 m
strips.

## Results against the pass marks

| check | pass mark | result | |
|---|---|---|---|
| A, algorithm | four exact cases | top hat and triangle CV 0; Gaussian within 0.1 %; one-sided pattern 0.58 racetrack, 1.00 back-and-forth | met |
| B, survey | at least 4 of 5 within 25 % | 5 of 5; rank correlation 1.00 | met |
| C, boom length | ratio 0.50 to 0.78, both within 25 % | ratio 0.68 (measured 0.625); 20.3 m against 24.4, 13.8 m against 15.2 | met |

Survey, effective swath at CV 20 %:

| aircraft | span (m) | survey (m) | model (m) | model / survey |
|---|---|---|---|---|
| Cessna AG-188 | 12.70 | 17.7 | 18.0 | 1.02 |
| Ipanema 202 | 11.07 | 18.6 | 18.0 | 0.97 |
| Ipanema 203 | 13.30 | 21.6 | 18.5 | 0.86 |
| AT-402A | 15.54 | 26.9 | 21.0 | 0.78 |
| AT-502B | 15.85 | 27.9 | 21.2 | 0.76 |

## The expectation was wrong, in part

Recorded beforehand: swaths too narrow, 1.0 to 1.3 times the span, so B
would probably fail low. The model gives 1.34 to 1.63 times the span and B
passed. The boom ratio in C was expected to be about right, and is.

The direction of the expectation holds: the model is never wider than the
survey by more than 2 %, and it falls short by more as the aircraft gets
larger. The two Air Tractors pass at 0.78 and 0.76, close to the limit of
0.75. In the model the swath grows more slowly with span (1.63 times the
span for the smallest, 1.34 for the largest) than in the survey (1.39 to
1.76). Both Illinois swaths are also short (0.83 and 0.90).

## How much the assumed setup matters

The same five aircraft with one thing changed (swath in m, smallest to
largest aircraft by row order above):

| setup | AG-188 | Ip. 202 | Ip. 203 | AT-402A | AT-502B |
|---|---|---|---|---|---|
| base | 18.0 | 18.0 | 18.5 | 21.0 | 21.2 |
| boom 65 % | 14.8 | 14.3 | 15.3 | 17.3 | 17.8 |
| boom 85 % | 20.8 | 20.3 | 21.3 | 24.3 | 24.8 |
| height 4 m | 19.8 | 20.3 | 20.5 | 24.0 | 24.5 |
| fine spectrum | 21.8 | 22.3 | 22.5 | 25.3 | 25.3 |
| crosswind 1 m/s | 15.8 | 14.8 | 16.3 | 19.3 | 20.0 |

The spread from setup is about as large as the differences being tested.
With a 65 % boom, four of the five would fall outside 25 %. So check B
shows the size is plausible for a plausible setup, not more.

## What-if runs (AT-802A, not compared with data)

- Boom length 50, 60, 65, 75, 85 % of span: 13.8, 16.8, 17.8, 20.3, 24.3 m.
- Release height 2, 3, 4.6, 6 m: 17.8, 20.3, 25.0, 28.0 m.
- Crosswind 1, 2, 3.6 m/s: the pattern centre moves 3.0, 5.8, 9.9 m
  downwind; the swath stays at 21.8 m for racetrack and for
  back-and-forth. **Correction (chapter 27b):** this report first said
  back-and-forth dropped to 12.3, 11.5, 11.3 m. That came from mirroring
  the wind along with the aircraft on the return pass and is withdrawn;
  see `chap27b_report.md`.
- Mixed boom of chapter 25 against its composite spectrum: 24.3 against
  25.0 m.
- Second seed: 20.3 m, the same as the first.

## Limits

- The 50 % boom pattern has a hump: its CV rises to about 21 % near 10 m
  spacing and falls again before 14 m. The effective swath as defined (the
  widest spacing within the limit) skips over it. A pilot choosing a
  narrower lane than the effective swath would not always get a more even
  deposit.
- No turbulence in the model; pattern edges are probably sharper than in
  the field. This may be why the larger aircraft come out short.
- Drop counts matter: at 60,000 drops (the demo's default) noise raises
  the CV and shortens the swath by about a metre.
- The survey means cover unknown setups; agreement within 25 % is a
  statement about size, not a calibration of any one aircraft.

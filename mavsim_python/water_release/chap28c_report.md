# Chapter 28c: eight field passes with rotary atomizers, and where every mark stands

The fixed spray model was run on eight passes it had never been set up
for: a PZL M-18B and a Thrush 510G with Micronair AU-5000 rotary
atomizers (Zhang et al. 2015), each pass flown into the wind over one
line of water-sensitive cards. Plan: `chap28c_plan.json`, committed
before any run.

**Four of five marks met. The one that fails matters most: the model's
patterns are far too wide.** Its core is about right; it puts a long
tail of fine spray downwind that the cards do not show.

## Found after this report: the width failure is in the comparison, not shown to be in the spray

An outside check found a flaw in how this chapter turned landed drops
into card coverage, and it reproduces exactly
(`tools/check_coverage_standin.py`, `chap28c_standin_check.json`).

The stand-in was "volume / diameter" of each landed drop. It used the
drop's **original** volume with its **landed** diameter. A drop that has
partly evaporated is smaller when it lands, so dividing its original
volume by its shrunken diameter inflates its stain, most of all for the
fine drops that drift furthest. A stain goes with the liquid that
arrives, not the liquid that left.

| eight primary cases, two seeds | median W80 | within 30 % |
|---|---|---|
| as in this chapter (original volume / landed diameter) | 71.6 and 70.6 m | 0 of 8 |
| remaining liquid / landed diameter | 31.9 and 31.9 m | 6 of 8 |
| plain deposited volume | 31.9 and 32.1 m | 6 of 8 |
| cards | 28.8 m | |

So the "long tail of fine spray" described below was produced by the
stand-in. With either of the other two measures the model's width is
within 30 % of the cards on six of eight passes, which is exactly the
mark.

**What stands and what does not.** The verdict of this chapter stays as
recorded (S1 not met): the rule here is that a mark changes only through
a plan fixed beforehand, and this was found after the results were
known. The sentences below that blame the spray's tail, and the "thread"
linking this failure to chapters 24f to 24h, are withdrawn as
explanations. A formal rerun (chapter 28c-R) with the stain rule, the
card spread factors and the atomizer set-up fixed beforehand is next.

A second point from the same check: ten atomizers at the stated flows
means 27 and 33.6 L/min each. If the maker's limit for this atomizer on
water is about 23 L/min, as the check says, ten is too few; that figure
has not been checked against a source here.

## What this test is, and is not

- **Not blind.** Every measured value was in the data package and had
  been seen before the plan was written. No simulation had been run. The
  assumptions were fixed in the plan and not adjusted afterwards.
- **Two inputs are assumed, not known.** The paper gives no drop sizes
  and no number or position of atomizers. Primary case: ten atomizers,
  volume median near 200 um. Brackets: 130 and 300 um; eight atomizers.
  The drop-size range is from memory of the maker's charts, not a source.
- **The crosswind is not known.** The passes were flown "upwind within
  15 degrees" (M-18B, Thrush pass 1) or "adjusted to the wind" (Thrush
  2-4). Primary case 7.5 degrees; also 0 and 15. For shape and
  uniformity the model is moved sideways to the cards' centre.
- **Coverage is not volume.** Cards give % of area stained. The model's
  stand-in is volume/diameter of the drops landing there, which counts
  fine drops heavily. Real cards hardly register drops under about
  50 um; the stand-in does not know that.
- **One correction, before any result.** The first launch (200,000
  drops a run) was lost to a machine restart with nothing read. The
  runs reported here use 80,000 drops; the marks are unchanged.

## Results against the marks

| mark, set beforehand | result | verdict |
|---|---|---|
| S1 width holding the middle 80 % of coverage within 30 %, 6 of 8 passes | 0 of 8: model 39 to 116 m, cards 18 to 39 m | **not met** |
| S2 Thrush narrower than M-18B, ratio within 25 % | cards 0.72, model 0.86 | met |
| S3 the sideways shift seen is one the stated geometry can produce, 4 of 5 | 5 of 5 | met |
| S4 shape: correlation across the stations, median at least 0.6 | 0.64 | met |
| S5 variation of the deposit inside the swath within a factor of two, 5 of 8 | 7 of 8 | met |

![eight passes](chap28c_patterns.png)

## Width

All widths in metres. "W80" is the distance holding the middle 80 % of
the coverage.

| pass | wind m/s | cards W80 | model W80 | model, no crosswind | model, coarse | model, fine | model W80 over the card line only | paper's half-peak width | model's half-peak width |
|---|---|---|---|---|---|---|---|---|---|
| M18B pass 1 | 0.9 | 34 | 57 | 45 | 43 | 73 | 38 | 30 | 36 |
| M18B pass 2 | 1.1 | 37 | 65 | 45 | 49 | 84 | 42 | 24 | 36 |
| M18B pass 3 | 1.4 | 27 | 79 | 47 | 66 | 90 | 37 | 27 | 36 |
| M18B pass 4 | 4.6 | 39 | 116 | 47 | 99 | 125 | 42 | 27 | 24 |
| T510G pass 1 | 1.3 | 26 | 39 | 35 | 30 | 57 | 31 | 15 | 24 |
| T510G pass 2 | 2.3 | 22 | 58 | 35 | 34 | 99 | 31 | 15 | 18 |
| T510G pass 3 | 3.0 | 31 | 78 | 36 | 41 | 107 | 36 | 18 | 18 |
| T510G pass 4 | 3.4 | 18 | 98 | 37 | 66 | 116 | 36 | 15 | 18 |

What this shows:

- **The core is about right.** By the paper's own measure (width at half
  the peak) the model gives 24 to 36 m for the M-18B against 24 to 30 m,
  and 18 to 24 m for the Thrush against 15 to 18 m.
- **The tail is not.** The model spreads a long, thin tail of fine drops
  downwind, and it grows with wind speed (57 m at 0.9 m/s to 116 m at
  4.6 m/s for the M-18B). The cards' W80 does not grow with wind at all.
- **Part of the gap is the card line.** The cards stop at +30 to +57 m,
  so they cannot show a tail beyond that. Measured the same way (over
  the card line only, after centring) the model gives 31 to 42 m against
  18 to 39 m: still wider on all eight passes, by 1.1 to 2 times.
- **Even with no crosswind the model is wider** (35 to 47 m), so the
  unknown crosswind does not explain it.
- **The coarse spectrum does better everywhere** (30 to 99 m, and the
  highest shape correlations, 0.63 to 0.86). Either the real spray was
  coarser than the primary assumption, or the cards did not register
  the fine drops the model lands in the tail, or both. The data cannot
  separate these. The primary case stays the one judged.

## Shift, shape and uniformity

| pass | cards' centre, m | largest shift the geometry allows, m | shape r, primary | coarse | fine | CV of deposit in the swath, cards % | model % | r with the microlitre values |
|---|---|---|---|---|---|---|---|---|
| M18B pass 1 | +5.3 | 29 | 0.41 | 0.63 | 0.20 | 40 | 34 | -0.02 |
| M18B pass 2 | +9.9 | 34 | 0.60 | 0.67 | 0.35 | 34 | 42 | +0.15 |
| M18B pass 3 | +13.5 | 44 | 0.64 | 0.81 | 0.60 | 48 | 27 | -0.13 |
| M18B pass 4 | +19.5 | 49 | 0.64 | 0.85 | 0.47 | 59 | 36 | +0.18 |
| T510G pass 1 | +4.1 | 17 | 0.55 | 0.75 | 0.44 | 79 | 17 | +0.29 |
| T510G pass 2 | +8.0 | not bounded | 0.64 | 0.74 | 0.56 | 46 | 33 | +0.32 |
| T510G pass 3 | -7.0 | not bounded | 0.75 | 0.75 | 0.60 | 15 | 22 | +0.58 |
| T510G pass 4 | -0.4 | not bounded | 0.68 | 0.86 | 0.58 | 49 | 39 | +0.67 |

- **Shift (S3).** The mark asked whether "within 15 degrees of the wind"
  can produce the shifts seen (4 to 20 m). It can, easily: with fine
  drops the model reaches 17 to 49 m. The mark is met but is a weak one;
  it only says the shifts are not impossible. Thrush passes 3 and 4
  shifted the other way or not at all, with the wind "variable".
- **Shape (S4).** Median 0.64, met, but both are single humps and the
  model was centred on the cards first, so a high value was likely.
- **Uniformity (S5).** Met on 7 of 8; the exception is Thrush pass 1
  (cards 79 %, model 17 %), where two cards read three times their
  neighbours. Ten point sources leave ridges in the model's deposit;
  that, not turbulence, gives it a CV near the cards'.
- **The 67 microlitre values** correlate weakly and inconsistently with
  the model's volume (−0.13 to +0.67). They cover only the middle of the
  swath, where card-to-card scatter dominates.

## Expectations recorded beforehand

| expectation | outcome |
|---|---|
| S4 met | right |
| S2 met | right |
| S1 not met, because the model would be too narrow | **wrong reason**: not met, but because it is too wide |
| S3 not met | **wrong**: met |
| S5 not met, the model being smoother than the cards | **wrong**: met on 7 of 8 |

## Where every mark stands

No new run. These are the verdicts after the repairs of 27b and 27c,
held by `tests/test_standing_marks.py`: a verdict that changes without
a plan and a report now fails the tests. AGDISP numbers are those
printed by others; no fresh AGDISP run exists.

| chapter | what was tested | met | failures that stand |
|---|---|---|---|
| 24f wake model | Fritz, spray-drift task force, Thrush data | 4 of 7 | height effect; Thrush profile shape (r 0.60); Thrush deposit at 20 m |
| 24g Stoneville | 2009 deposit beyond the field edge; 2008 card drop sizes | 1 of 2 | 2009: 3 of 5 stations within a factor of two |
| 24h against AGDISP | AT-802 boom cases; Fritz cases | 2 of 4 | AT-802 downwind deposit 42 % and 39 % against AGDISP's 16 % and 11 %; boom-length effect 8 % against 33 % |
| 25 mixed boom | Butts et al. field stations | 4 of 4 | none (6 of 9 stations within a factor of two; AGDISP as printed, also 6 of 9) |
| 26 swath | survey of five aircraft; boom pair | 3 of 3 | none |
| 27 variable rate | Thomson AT-402B | 2 of 5 | flow lag 12.9 % against 10 %; rate timing; onset with nothing fitted |
| 28a replay | seven recorder tables | counts all met | track rebuild on the 1 Hz log 4.1 % against 2 % |
| 28b flow | second AT-502B | 3 of 4 | error 14.3 % against a limit of 12.1 % |
| 28c rotary atomizers | Zhang et al. cards | 4 of 5 | width: 1.5 to 5.5 times too wide |

One thread runs through the failures of 24f, 24g, 24h and 28c: **how much
fine spray stays up, and where it comes down.** In 24h the model puts
far more downwind than AGDISP; in 24g it lands too little beyond 20 m;
here it spreads a tail the cards do not show. They do not all point the
same way, which is why no single correction has been adopted.

## Limits

- Drop sizes and atomizer layout are assumptions. A documented spectrum
  for this atomizer at these speeds would turn the bracket into a test.
- One line of cards per pass; card-to-card variation of 15 to 79 %.
- Coverage is compared through a stand-in that overweights fine drops.
- The model's histogram stops at 150 m either side; at 4.6 m/s some of
  the fine case leaves it (landed share 0.76 to 0.96).
- 80,000 drops a run: the model's value at a single 3 m station carries
  a few per cent of sampling noise.

## Reproduce

    python tools/test_rotary_patterns.py        # about 45 minutes on 4 cores
    python -m pytest -q tests/test_standing_marks.py
    python launch_files/chap28c/mavsim_chap28c.py

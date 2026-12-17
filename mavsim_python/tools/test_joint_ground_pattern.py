"""
test_joint_ground_pattern
    - chapter 22d: the one test of the joint model (water_release/chap22d_model.json,
      frozen in commit c3ad093) on the water drops of the 2017 Gum-Thickener Study
      (water_release/airtanker_drop_tests_22d_test.json), declared as test data in
      amendment 1 of water_release/chap22d_joint_plan.json before it was opened.
      Writes water_release/chap22d_test.json and appends to chap22_report.md.

    usage: python tools/test_joint_ground_pattern.py
"""
import sys, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'tools'))
import joint_ground_pattern as J
from water_release.ground_pattern import predict_row_fast, predict_row, rows_of

WR = ROOT / 'water_release'
d = json.load(open(WR / 'airtanker_drop_tests_22d_test.json'))
rows = rows_of(d, list(d['aircraft']))
meas = np.array([r[-1] for r in rows], float)
m = json.load(open(WR / 'chap22d_model.json'))['chosen']
b = json.load(open(WR / 'chap22b_model.json'))
cond = [J.conditions(ac, row) for _, ac, row, _, _ in rows]
pred = {'joint (22d)': J.predict(cond, m['params'], m['sigma'], m['Ly'], J.exceed_table(m['sigma'])),
        'chapter 22b smooth': np.array([predict_row_fast(ac, row, b['params'], n=3) for _, ac, row, _, _ in rows]),
        '22b with 22c patchiness stacked': J.predict(cond, J.P22, 0.8, 4.0, J.exceed_table(0.8)),
        'uniform strip': np.array([predict_row(ac, row, W=b['comparison_predictors']['uniform_strip_W_ft']) for _, ac, row, _, _ in rows])}
sc = {}
for k, p in pred.items():
    e = np.abs(J.logerr(p, meas))
    sc[k] = dict(within2=float(np.mean(e < np.log(2))), median_rel=float(np.median(np.abs(p - meas) / meas)), rms_log=float(np.sqrt(np.mean(e ** 2))))
best = min(sc, key=lambda k: sc[k]['rms_log'])
success = best == 'joint (22d)' and sc['joint (22d)']['within2'] >= sc['chapter 22b smooth']['within2']
json.dump(dict(rows=[dict(drop=nm, coverage=c, measured=L, **{k: float(p[i]) for k, p in pred.items()}) for i, (nm, _, _, c, L) in enumerate(rows)],
               scores=sc, best=best, success=bool(success)), open(WR / 'chap22d_test.json', 'w'), indent=1)
for k, s in sc.items():
    print(f"{k:32s} within x2 {100 * s['within2']:3.0f} %  median rel {100 * s['median_rel']:3.0f} %  RMS log {s['rms_log']:.2f}")
print('success', success)
L = ['', '### Chapter 22d test: water drops of the 2017 Gum-Thickener Study', '',
     'Amendment 1 of the plan (commit 055f0f0) declared three new documents as test data before opening them. The AT-802 '
     'Hydromax guide has no water drops and 0057-2816 states no flow rate, so both are dropped. The Gum-Thickener Study '
     '(1351-2802-NTDP) gives six single water drops from a CDF S-2T at 125 kn, about 253 gal/s, 1190-1224 gal, from 109 to '
     '306 ft, with the line length at 0.5 and 1 gal/100 sq ft: 12 rows. These are single drops, not the longest among several, '
     'and only 42-69 % of the water was recovered on the grid; the model assumes all of it lands. The S-2T type was in the fit '
     'data (the 0657-2848 guide), these drops were not.', '',
     '| predictor | within a factor of 2 | median relative error | RMS log error |', '|---|---|---|---|']
for k, s in sc.items():
    L.append(f"| {k} | {100 * s['within2']:.0f} % | {100 * s['median_rel']:.0f} % | {s['rms_log']:.2f} |")
L += ['', '| drop | coverage | height (ft) | measured (ft) | ' + ' | '.join(pred) + ' |', '|---|---|---|---|' + '---|' * len(pred)]
for i, (nm, ac, row, c, Lm) in enumerate(rows):
    L.append(f"| {nm} | {c:g} | {ac['height_ft']} | {Lm:.0f} | " + ' | '.join(f'{pred[k][i]:.0f}' for k in pred) + ' |')
L += ['', f"Pre-registered success (lowest RMS log error and within-factor-2 share at least that of the chapter 22b model): "
      f"**{'met' if success else 'not met'}** (lowest RMS log error: {best}).", '',
      'Read with care: the margin is small and the test is weak. All twelve rows come from one aircraft at one speed and one '
      'flow, so every predictor lands near 1000 ft and the one-parameter uniform strip does almost as well. The joint model '
      'is the only one that puts the 1 gal/100 sq ft line clearly below the 0.5 line, which is where its gain comes from. '
      'What none of them captures is the loss of the 1 gal/100 sq ft line from higher up (955 ft at 172 ft, 193 ft at 264 ft): '
      'the joint fit dropped the height term (b near 0), and drift (only 42-69 % of the water reached the grid) is not modelled. '
      'A test that separates the models needs drops spanning flow and speed with the flow stated; no further public report '
      'was found that has them.', '']
open(WR / 'chap22_report.md', 'a').write('\n'.join(L) + '\n')

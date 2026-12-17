"""
validate_ground_pattern
    - chapter 22: fit the ground-pattern model and the uniform-strip baseline on
      the development tankers and test them on the evaluation tankers, as set
      in water_release/chap22_comparison_plan.json; writes chap22_report.md
      and chap22_line_length.png

    usage: python tools/validate_ground_pattern.py
"""
import os, sys, json
from pathlib import Path
sys.path.insert(0, os.fspath(Path(__file__).parents[1]))
import numpy as np
from scipy.optimize import minimize, minimize_scalar
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from water_release.ground_pattern import predict_row, rows_of

here = Path(__file__).parents[1] / 'water_release'
data = json.load(open(here / 'airtanker_drop_tests.json'))
plan = json.load(open(here / 'chap22_comparison_plan.json'))
dev = rows_of(data, plan['development'])
ev = rows_of(data, plan['evaluation'])
logerr = lambda p, m: np.log((p + 10.0) / (m + 10.0))


def cost_model(z, rows):
    a, b, beta, k = z
    if a < 1 or b < 0 or k <= 0.05:
        return 1e9
    return sum(logerr(predict_row(ac, row, (a, b, beta, k)), L) ** 2 for _, ac, row, _, L in rows)


fit = minimize(cost_model, x0=[15.0, 0.1, -0.2, 1.0], args=(dev,), method='Nelder-Mead',
               options=dict(maxiter=600, xatol=1e-3, fatol=1e-4))
params = tuple(fit.x)
fitW = minimize_scalar(lambda W: sum(logerr(predict_row(ac, row, W=W), L) ** 2 for _, ac, row, _, L in dev),
                       bounds=(5, 400), method='bounded')
W = float(fitW.x)


def score(rows, **kw):
    out = []
    for nm, ac, row, c, L in rows:
        p = predict_row(ac, row, **kw)
        out.append((nm, c, L, p))
    meas = np.array([o[2] for o in out], float); pred = np.array([o[3] for o in out], float)
    nz = meas > 0
    rel = np.abs(pred[nz] - meas[nz]) / meas[nz]
    zero_ok = np.mean(pred[~nz] < 10) if (~nz).any() else np.nan
    return out, dict(median_abs_ft=float(np.median(np.abs(pred[nz] - meas[nz]))), median_rel=float(np.median(rel)),
                     within_factor_2=float(np.mean(np.abs(logerr(pred[nz], meas[nz])) < np.log(2))),
                     zero_rows_correct=zero_ok, n=int(nz.sum()), n_zero=int((~nz).sum()))


res = {}
for split, rows in (('development', dev), ('evaluation', ev)):
    res[split] = {'model': score(rows, params=params), 'baseline': score(rows, W=W)}

a, b, beta, k = params
L = ['# Chapter 22: where the water lands (airtanker drop tests)', '',
     f"Data: {data['source']} {data['observable']} Water drops only; {sum(len(r) for r in (dev, ev))} table rows from six tankers.", '',
     'Plan (frozen and committed before the model existed): fit on ' + ', '.join(plan['development']) + '; test on '
     + ', '.join(plan['evaluation']) + '. ' + plan['why_this_split'] + '. ' + plan['like_for_like'] + '.', '',
     '## Fitted on the development tankers', '',
     f'- model: across-track spread sigma_y = ({a:.1f} ft + {b:.3f} x drop height) x (flow / 300 gal/s)^{beta:.2f}, along-track spread {k:.2f} x sigma_y',
     f'- baseline: uniform strip {W:.0f} ft wide', '',
     '## Results', '',
     '| tankers | predictor | median error (ft) | median relative error | within a factor of 2 | zero-length rows right |',
     '|---|---|---|---|---|---|']
for split in ('development', 'evaluation'):
    for pr in ('model', 'baseline'):
        s = res[split][pr][1]
        L.append(f"| {split} ({s['n']} rows{', ' + str(s['n_zero']) + ' zero' if s['n_zero'] else ''}) | {pr} | {s['median_abs_ft']:.0f} | "
                 f"{100 * s['median_rel']:.0f} % | {100 * s['within_factor_2']:.0f} % | "
                 + (f"{100 * s['zero_rows_correct']:.0f} %" if s['n_zero'] else '-') + ' |')
L += ['', '## Every evaluation row', '', '| tanker | coverage (gal/100 sq ft) | measured (ft) | model (ft) | baseline (ft) |', '|---|---|---|---|---|']
for (nm, c, Lm, p), (_, _, _, pb) in zip(res['evaluation']['model'][0], res['evaluation']['baseline'][0]):
    L.append(f'| {nm} | {c:g} | {Lm:.0f} | {p:.0f} | {pb:.0f} |')
open(here / 'chap22_report.md', 'w').write('\n'.join(L) + '\n')

fig, axs = plt.subplots(2, 3, figsize=(15, 8))
for ax, nm in zip(axs.flat, plan['development'] + plan['evaluation']):
    ac = data['aircraft'][nm]
    rows = [r for r in ac['rows']]
    cs = [dict(zip(ac['columns'], r))['coverage'] for r in rows]
    ax.plot(cs, [dict(zip(ac['columns'], r))['length_ft'] for r in rows], 'o', color='k', label='measured (longest line)')
    ax.plot(cs, [predict_row(ac, r, params=params) for r in rows], 's-', color='tab:orange', label='model')
    ax.plot(cs, [predict_row(ac, r, W=W) for r in rows], '^--', color='tab:grey', label='uniform strip')
    ax.set_title(nm + (' (development)' if nm in plan['development'] else ' (EVALUATION)'), fontsize=10)
    ax.set_xlabel('coverage level (gal / 100 sq ft)'); ax.set_ylabel('line length (ft)'); ax.grid(alpha=.3)
axs[0, 0].legend(fontsize=8)
fig.tight_layout(); fig.savefig(here / 'chap22_line_length.png', dpi=120)
print('\n'.join(L))
json.dump(dict(params=dict(a=a, b=b, beta=beta, k=k), W=W), open(here / 'chap22_fit.json', 'w'), indent=1)

# ---- post-hoc diagnosis (after the evaluation; not validation)
from scipy.optimize import minimize_scalar as _ms
diag = ['', '## Diagnosis (post hoc: after the evaluation, so it is not validation)', '',
        'Fitting only a width scale to each tanker separately, the other parameters as fitted on the development tankers:', '',
        '| tanker | best width scale | rows within a factor of 2 with that width |', '|---|---|---|']
for nm in plan['development'] + plan['evaluation']:
    rows = rows_of(data, [nm]); ac = data['aircraft'][nm]
    cst = lambda s_: sum(logerr(predict_row(ac, row, params=(a * s_, b * s_, beta, k)), Lm) ** 2 for _, _, row, _, Lm in rows)
    s_ = _ms(cst, bounds=(0.2, 3), method='bounded').x
    e_ = [abs(logerr(predict_row(ac, row, params=(a * s_, b * s_, beta, k)), Lm)) for _, _, row, _, Lm in rows if Lm > 0]
    diag.append(f'| {nm} | {s_:.2f} | {100 * np.mean(np.array(e_) < np.log(2)):.0f} % |')
diag += ['', '- Even with its own width, each small tanker stays at 60-86 % within a factor of 2, and the widths show no clean '
         'trend with tanker size: the missing piece is not one scale law.',
         '- The model fails in one pattern: at medium and high coverage the small tankers lay long lines (743 ft at 1 gal/100 sq ft '
         'for the Dromader, 1,075 ft for the Snow Air Tractor) where the model predicts none. A smooth Gaussian cloud has a hard '
         'ceiling on its peak coverage; real patterns are lumpy, with dense cores along the track.',
         '- Each table row is the longest line among several drops, i.e. the luckiest drop. A deterministic model cannot represent '
         'drop-to-drop scatter; per-drop data (the "drop-test data books", not online) would be needed to model it.', '',
         '## What this supports', '',
         '- On the tankers it was fitted to: line length within a factor of 2 for 86 % of rows (median error 28 %).',
         '- Transfer to other (smaller) tankers is NOT supported: on the held-out single-engine tankers the model is no better '
         'than a uniform strip.',
         '- For a small UAV releasing half a litre, nothing here applies: the tested releases are 500-2,000 gallons from 40-290 ft. '
         'Where a small UAV\'s water lands would need its own drop tests (a grid of cups under a few passes is enough to start).',
         '- Wind (not given per drop) and the door opening and closing are not modelled.']
with open(here / 'chap22_report.md', 'a') as f_:
    f_.write('\n'.join(diag) + '\n')
print('\n'.join(diag))

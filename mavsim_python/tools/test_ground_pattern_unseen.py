"""
test_ground_pattern_unseen
    - chapter 22: the one test of the frozen predictors (water_release/chap22b_model.json)
      on the drop-test reports opened only after freezing
      (water_release/airtanker_drop_tests_unseen.json). Appends to chap22_report.md
      and writes chap22_unseen.png

    usage: python tools/test_ground_pattern_unseen.py
"""
import os, sys, json
from pathlib import Path
sys.path.insert(0, os.fspath(Path(__file__).parents[1]))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from water_release.ground_pattern import predict_row_fast, predict_row, rows_of

here = Path(__file__).parents[1] / 'water_release'
model = json.load(open(here / 'chap22b_model.json'))
test = json.load(open(here / 'airtanker_drop_tests_unseen.json'))
names = list(test['aircraft'])
rows = rows_of(test, names)
P = {f"chosen ({model['chosen']})": lambda ac, row: predict_row_fast(ac, row, model['params']),
     'original form': lambda ac, row: predict_row_fast(ac, row, model['comparison_predictors']['original_form_on_44']),
     'uniform strip': lambda ac, row: predict_row(ac, row, W=model['comparison_predictors']['uniform_strip_W_ft'])}
logerr = lambda p, m: np.log((p + 10.0) / (m + 10.0))
pred = {k: np.array([f(ac, row) for _, ac, row, _, _ in rows]) for k, f in P.items()}
meas = np.array([L for *_, L in rows], float)
nz = meas > 0
L = ['', '## Improved model: one test on four unseen drop-test reports', '',
     'Procedure: four reports not opened before were declared as the test set (commit 5e78b93); candidate model forms '
     '(adding airspeed dependence, a dense core) were compared by leave-one-tanker-out cross-validation on the 44 known rows; '
     'the chosen form, the original form and the uniform strip were fitted on all 44 rows and frozen (commit f78dc55); '
     'only then were the test tables read.', '',
     'Cross-validation on the 44 known rows (fit on five tankers, predict the sixth):', '',
     '| form | parameters | within a factor of 2 | median relative error | RMS log error |', '|---|---|---|---|---|']
for f, r in model['cross_validation'].items():
    L.append(f"| {f} | {r['params']} | {100 * r['within2']:.0f} % | {100 * r['median_rel']:.0f} % | {r['rms_log']:.2f} |")
L += ['', 'No form beats the one-parameter uniform strip in cross-validation; the chosen form (lowest RMS log error among the '
      'model forms, the rule set beforehand) only ties it.', '',
      f'Test: {len(rows)} rows from ' + ', '.join(f"{n} ({test['aircraft'][n]['report']})" for n in names) + '.', '',
      '| predictor | median relative error | within a factor of 2 | RMS log error |', '|---|---|---|---|']
for k, p in pred.items():
    e = np.abs(logerr(p[nz], meas[nz]))
    L.append(f"| {k} | {100 * np.median(np.abs(p[nz] - meas[nz]) / meas[nz]):.0f} % | {100 * np.mean(e < np.log(2)):.0f} % | {np.sqrt(np.mean(e ** 2)):.2f} |")
L += ['', '| tanker | coverage | measured (ft) | ' + ' | '.join(P) + ' |', '|---|---|---|' + '---|' * len(P)]
for i, (nm, ac, row, c, Lm) in enumerate(rows):
    L.append(f'| {nm} | {c:g} | {Lm:.0f} | ' + ' | '.join(f'{pred[k][i]:.0f}' for k in P) + ' |')
open(here / 'chap22_report.md', 'a').write('\n'.join(L) + '\n')
fig, axs = plt.subplots(1, 4, figsize=(18, 4.5))
for ax, nm in zip(axs, names):
    sel = [i for i, r in enumerate(rows) if r[0] == nm]
    cs = [rows[i][3] for i in sel]
    ax.plot(cs, meas[sel], 'ko', label='measured (longest line)')
    for (k, p), st in zip(pred.items(), ('s-', 'd:', '^--')):
        ax.plot(cs, p[sel], st, label=k)
    ax.set_title(nm, fontsize=9); ax.set_xlabel('coverage (gal/100 sq ft)'); ax.set_ylabel('line length (ft)'); ax.grid(alpha=.3)
axs[0].legend(fontsize=7)
fig.suptitle('Chapter 22: unseen drop-test reports (opened after the predictors were frozen)')
fig.tight_layout(); fig.savefig(here / 'chap22_unseen.png', dpi=120)
print('\n'.join(L))

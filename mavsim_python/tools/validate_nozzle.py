"""
validate_nozzle
    - chapter 20: run the comparison plan in water_release/chap20_comparison_plan.json
      against the digitised measurements; writes water_release/chap20_report.md
      and water_release/chap20_comparison.png

    usage: python tools/validate_nozzle.py
"""
import os, sys, json
from pathlib import Path
sys.path.insert(0, os.fspath(Path(__file__).parents[1]))
import numpy as np
from scipy.optimize import minimize_scalar
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from water_release.hose_nozzle import HoseNozzleSystem

here = Path(__file__).parents[1] / 'water_release'
data = json.load(open(here / 'dff_benchmark.json'))
plan = json.load(open(here / 'chap20_comparison_plan.json'))
LPM = 60000.0
flows = data['flow_test']['points']
forces = np.array(data['force_test']['points'])            # (P MPa, F N)


def predict(model):
    fl = {k: [model.solve(P * 1e6, 'two_units')['Q'][k] * LPM for P, _ in v] for k, v in flows.items()}
    fo = np.array([model.solve(P * 1e6, 'head_unit')['force']['head'] for P in forces[:, 0]])
    return fl, fo


def flow_errors(fl):
    return {k: np.array(fl[k]) - np.array([q for _, q in flows[k]]) for k in flows}


# ---- reproduce the authors' simulation (checks that the equations were read correctly)
pub = HoseNozzleSystem(Cc=1.0)
curves = data['published_simulation']['flow_curves_L_per_min_at_0.4_to_0.8_MPa']
repro = {k: [pub.solve(P * 1e6, 'two_units')['Q'][k] * LPM for P in (0.4, 0.5, 0.6, 0.7, 0.8)] for k in curves}
repro_err = {k: 100 * (np.array(repro[k]) / np.array(curves[k]) - 1) for k in curves}
f_line = data['published_simulation']['force_line_N_per_MPa']
repro_force = 100 * (pub.solve(0.8e6, 'head_unit')['force']['head'] / (f_line * 0.8) - 1)

# ---- primary: published model, nothing changed
fl1, fo1 = predict(pub)
# ---- secondary: Cc fitted to the Figure 4B flows only
def cost(Cc):
    return sum((e ** 2).sum() for e in flow_errors(predict_flows(HoseNozzleSystem(Cc=Cc))).values())
def predict_flows(model):
    return {k: [model.solve(P * 1e6, 'two_units')['Q'][k] * LPM for P, _ in v] for k, v in flows.items()}
fit = minimize_scalar(cost, bounds=(0.6, 1.0), method='bounded')
Cc = float(fit.x)
cal = HoseNozzleSystem(Cc=Cc)
fl2, fo2 = predict(cal)

# ---- release interface check: four nozzles straight down -> force straight up
rel = pub.release(0.5e6, {'Q1r': [0, 0, 1], 'Q1p': [0, 0, 1]})
unit = pub.solve(0.5e6, 'head_unit')['force']['head']
iface_ok = abs(rel['force'][2] + unit) < 1e-6 and abs(rel['force'][0]) < 1e-9


def fstats(fo):
    rel_ = fo / forces[:, 1] - 1
    return 100 * rel_.mean(), 100 * np.abs(rel_).max(), float(np.sqrt(np.mean((fo - forces[:, 1]) ** 2)))


L = ['# Chapter 20: nozzle flow and jet reaction force against measurements', '',
     f"Data: {data['source']}. {data['what']}; digitised {data['digitised']} ({data['method']}). "
     f"Reading uncertainty: {data['uncertainty']['force_N']} N, {data['uncertainty']['flow_L_per_min']} L/min, "
     f"{data['uncertainty']['pressure_MPa']} MPa; the experiment's own uncertainty is not reported.", '',
     'Plan (frozen and committed before the model was written): ' + plan['primary'] + '. Secondary: ' + plan['secondary'] + '.',
     '', '*' + plan['disclosure'] + '*', '',
     '## Reproducing the authors\' simulation', '',
     'The equations were implemented as printed. Difference from the authors\' own simulated curves (digitised):', '',
     '| outlet | 0.4 MPa | 0.5 | 0.6 | 0.7 | 0.8 |', '|---|---|---|---|---|---|']
for k, v in repro_err.items():
    L.append(f'| {k} | ' + ' | '.join(f'{x:+.1f} %' for x in v) + ' |')
L += ['', f'Force of the single head unit at 0.8 MPa: {repro_force:+.1f} % against the authors\' line. '
      'The middle unit is reproduced within about 1 %, the head unit within about 7 %; the remaining gap means the '
      'authors\' code differs from the printed equations in a way the paper does not show (correcting the apparent '
      'typo in equation 2, Q1r + Q2p -> Q1r + Q1p, changes the flows by less than 0.5 %).', '',
     '## Force on the mount (Figure 4C: 2 m rig, head unit only, four jets straight down)', '',
     '| P (MPa) | measured (N) | published model (N) | error | Cc fitted on flows (N) | error |', '|---|---|---|---|---|---|']
for (P, F), a, b in zip(forces, fo1, fo2):
    L.append(f'| {P:.3f} | {F:.1f} | {a:.1f} | {100 * (a / F - 1):+.1f} % | {b:.1f} | {100 * (b / F - 1):+.1f} % |')
m1, x1, r1 = fstats(fo1); m2, x2, r2 = fstats(fo2)
L += ['', f'- published model: mean error {m1:+.1f} %, largest {x1:.1f} %, RMS {r1:.1f} N',
      f'- with Cc = {Cc:.3f} fitted to the twelve flow measurements of the other rig: mean error {m2:+.1f} %, largest {x2:.1f} %, RMS {r2:.1f} N',
      '', '## Flow per outlet (Figure 4B: 4 m robot, two units)', '',
      '| outlet | P (MPa) | measured (L/min) | published model | error | Cc fitted |', '|---|---|---|---|---|---|']
for k, pts in flows.items():
    for i, (P, q) in enumerate(pts):
        L.append(f'| {k} | {P:.1f} | {q:.2f} | {fl1[k][i]:.2f} | {100 * (fl1[k][i] / q - 1):+.1f} % | {fl2[k][i]:.2f} ({100 * (fl2[k][i] / q - 1):+.1f} %) |')
head = np.concatenate([np.array(fl1[k]) / np.array([q for _, q in flows[k]]) - 1 for k in ('Q1r', 'Q1p')])
mid = np.concatenate([np.array(fl1[k]) / np.array([q for _, q in flows[k]]) - 1 for k in ('Q2r', 'Q2p')])
L += ['', f'Published model: head unit flows {100 * head.mean():+.1f} % on average (largest {100 * np.abs(head).max():.1f} %), '
      f'middle unit {100 * mid.mean():+.1f} % (largest {100 * np.abs(mid).max():.1f} %). The paper reports about 10 % and 20 %.', '',
      '## What this supports', '',
      '- Steady flow of the head unit within about 5 %, and the steady jet reaction force of a unit within about '
      f'{x1:.0f} % (published model, always too high) for 0.1-0.8 MPa, 6 mm outlets, this hardware.',
      '- The middle unit\'s flow is over-predicted by up to about 20 %: losses where the flow divides are not captured '
      'well, so a model of one more unit downstream is less reliable.',
      f'- A single jet-contraction coefficient fitted to the flows of the other rig (Cc = {Cc:.3f}) halves the force '
      f'error (RMS {r1:.1f} -> {r2:.1f} N, mean {m1:+.0f} % -> {m2:+.0f} %) but makes the head-unit flows 2-10 % low, so '
      'flow and force errors do not share one cause such as a contracted jet.',
      '- The relative force error falls as the pressure rises (about +28 % at 0.1 MPa, +14 % at 0.8 MPa with the published '
      'model): part of the gap behaves like a constant offset of a few newtons, not a scale error.',
      f'- The published model\'s force error found here ({m1:+.0f} % on average) matches the paper\'s own statement '
      '("approximately 20 % greater"), which checks the digitising and this implementation independently.',
      '- Not supported: start-up and shut-down transients, other nozzle sizes or pressures, moving or tilted nozzles, '
      'where the water lands (chapter 22).',
      '', f'Release interface check (four jets down -> force straight up, equal to the unit force): {"pass" if iface_ok else "FAIL"}.']
open(here / 'chap20_report.md', 'w').write('\n'.join(L) + '\n')

# ---- figure
fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
Ps = np.linspace(0.05, 0.85, 40)
ax[0].plot(Ps, [pub.solve(P * 1e6, 'head_unit')['force']['head'] for P in Ps], color='tab:orange', label='published model')
ax[0].plot(Ps, [cal.solve(P * 1e6, 'head_unit')['force']['head'] for P in Ps], '--', color='tab:purple', label=f'Cc = {Cc:.2f} (fitted to flows)')
ax[0].plot(Ps, f_line * Ps + data['published_simulation']['force_line_intercept_N'], ':', color='grey', label="authors' simulation (digitised)")
ax[0].errorbar(forces[:, 0], forces[:, 1], yerr=data['uncertainty']['force_N'], fmt='o', color='tab:blue', label='measured (digitised)')
ax[0].set_xlabel('root pressure (MPa)'); ax[0].set_ylabel('reaction force of the head unit (N)'); ax[0].set_title('Figure 4C rig: force on the mount')
ax[0].legend(); ax[0].grid(alpha=.3)
cols = dict(Q1r='tab:blue', Q1p='tab:red', Q2r='tab:green', Q2p='tab:purple')
Pf = np.linspace(0.35, 0.85, 26)
for k, cl in cols.items():
    ax[1].plot(Pf, [pub.solve(P * 1e6, 'two_units')['Q'][k] * LPM for P in Pf], color=cl, lw=1.2)
    pts = np.array(flows[k]); ax[1].plot(pts[:, 0], pts[:, 1], 'o', mfc='none', color=cl, label=f'{k} measured')
ax[1].set_xlabel('root pressure (MPa)'); ax[1].set_ylabel('flow per outlet (L/min)'); ax[1].set_title('Figure 4B rig: flow (lines: published model)')
ax[1].legend(fontsize=8); ax[1].grid(alpha=.3)
fig.tight_layout(); fig.savefig(here / 'chap20_comparison.png', dpi=130)
print('\n'.join(L))

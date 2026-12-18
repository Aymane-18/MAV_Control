"""
convergence_spray
    - chapter 24e: do the field-test quantities depend on the time step, the
      number of drops, the seed or the way a landing is located?
      Plan: water_release/chap24e_plan.json.
      Writes water_release/chap24e_convergence.json and chap24e_convergence.png.

    usage: python tools/convergence_spray.py
"""
import os, sys, json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, os.fspath(ROOT)); sys.path.insert(0, os.fspath(ROOT / 'tools'))
import test_spray_field as TA
import test_spray_field_b as TB
from water_release.parallel import run_cases

WR = ROOT / 'water_release'
BASE = dict(dt=0.02, dt_late=0.1, n=200000, seed=1, impact_interp=True)
SETS = {'baseline': {}}
for v in (0.04, 0.01, 0.005): SETS[f'dt {v}'] = dict(dt=v)
for v in (0.2, 0.05, 0.02): SETS[f'late dt {v}'] = dict(dt_late=v)
for v in (50000, 100000, 400000): SETS[f'drops {v}'] = dict(n=v)
for v in (2, 3, 4, 5): SETS[f'seed {v}'] = dict(seed=v)
SETS['no impact interpolation'] = dict(impact_interp=False)
CASES = ['ref', 'drt', 'control', 'fine', 'high']


def job(case, kw):
    if case in ('ref', 'drt'):
        return TA.one('reference' if case == 'ref' else 'DRT', 1.3, 0.0, 28.5, 81.0, **kw)
    j = dict(control=TB.a_job('control'), fine=TB.a_job('fine'), high=TB.a_job('control', height=6.7))[case]
    return TB.a_metrics(TB.one(**j, **kw)) | dict(fate=None)


def quantities(r):
    q = {}
    for c, nm in (('ref', 'fine nozzle'), ('drt', 'coarse nozzle')):
        for k in ('in_swath', 'downwind', 'tower'):
            q[f'Fritz {nm}: {k.replace("_", " ")} %'] = r[c][k]
    q['Fritz: reduction downwind %'] = TA.reduction(r['ref']['downwind'], r['drt']['downwind'])
    q['Fritz: reduction tower %'] = TA.reduction(r['ref']['tower'], r['drt']['tower'])
    q['Task Force: control at 23 m, % of rate'] = 100 * r['control']['at_23m']
    q['Task Force: fine / control'] = r['fine']['at_23m'] / r['control']['at_23m']
    q['Task Force: high / low'] = r['high']['at_23m'] / r['control']['at_23m']
    q['Task Force: 7.6 m / 23 m'] = r['control']['at_7m6'] / r['control']['at_23m']
    return q


def main():
    jobs, keys = [], []
    for sn, kw in SETS.items():
        for c in CASES:
            jobs.append(dict(case=c, kw=dict(BASE, **kw))); keys.append((sn, c))
    order = sorted(range(len(jobs)), key=lambda i: -jobs[i]['kw']['n'] / jobs[i]['kw']['dt'])       # longest first
    print(len(jobs), 'runs', flush=True)
    out_ = run_cases(job, [jobs[i] for i in order], progress=lambda i, n: print(f'  {i}/{n}', flush=True) if i % 8 == 0 else None)
    res = {keys[i]: o for i, o in zip(order, out_)}
    Q = {sn: quantities({c: res[(sn, c)] for c in CASES}) for sn in SETS}
    names = list(Q['baseline'])
    rel = lambda a, b: 100 * (a - b) / b if abs(b) > 1e-12 else float('nan')
    seeds = ['baseline'] + [k for k in SETS if k.startswith('seed')]
    table = {}
    for nm in names:
        sv = np.array([Q[s][nm] for s in seeds])
        table[nm] = dict(baseline=Q['baseline'][nm],
                         vs_finest_dt=rel(Q['baseline'][nm], Q['dt 0.005'][nm]), dt_0p01_vs_finest=rel(Q['dt 0.01'][nm], Q['dt 0.005'][nm]),
                         vs_finest_late_dt=rel(Q['baseline'][nm], Q['late dt 0.02'][nm]), late_0p05_vs_finest=rel(Q['late dt 0.05'][nm], Q['late dt 0.02'][nm]),
                         vs_most_drops=rel(Q['baseline'][nm], Q['drops 400000'][nm]),
                         seed_sd_pct=float(100 * sv.std(ddof=1) / abs(sv.mean())), seed_mean=float(sv.mean()),
                         impact_off_vs_on=rel(Q['no impact interpolation'][nm], Q['baseline'][nm]))
        t = table[nm]
        t['within_5pct'] = bool(max(abs(t['vs_finest_dt']), abs(t['vs_finest_late_dt']), abs(t['vs_most_drops']), t['seed_sd_pct']) < 5.0)
    fates = {c: res[('baseline', c)].get('fate') for c in ('ref', 'drt')}
    json.dump(dict(plan='water_release/chap24e_plan.json', baseline=BASE, values=Q, summary=table, tracer_fate=fates),
              open(WR / 'chap24e_convergence.json', 'w'), indent=1)
    print(f"\n{'quantity':46s} {'base':>8s} {'dt':>7s} {'late dt':>8s} {'drops':>7s} {'seed sd':>8s} {'impact':>7s}  ok")
    for nm, t in table.items():
        print(f"{nm:46s} {t['baseline']:8.2f} {t['vs_finest_dt']:+7.1f} {t['vs_finest_late_dt']:+8.1f} {t['vs_most_drops']:+7.1f} {t['seed_sd_pct']:8.1f} {t['impact_off_vs_on']:+7.1f}  {t['within_5pct']}")
    print('(columns: % difference of the baseline from the finest time step, the finest late step and 400,000 drops; seed-to-seed SD in %; effect of switching impact interpolation off)')
    print('tracer fate (must sum to 1):', {c: (f, round(sum(f.values()), 6)) for c, f in fates.items()})

    fig, axs = plt.subplots(1, 3, figsize=(17, 5))
    show = ['Fritz: reduction downwind %', 'Fritz: reduction tower %', 'Fritz fine nozzle: tower %', 'Task Force: control at 23 m, % of rate',
            'Task Force: fine / control', 'Task Force: high / low', 'Task Force: 7.6 m / 23 m']
    for ax, (ttl, xs, lab, ref) in zip(axs, (('time step (first 5 s)', [0.04, 0.02, 0.01, 0.005], lambda v: 'baseline' if v == 0.02 else f'dt {v}', 'dt 0.005'),
                                           ('late time step', [0.2, 0.1, 0.05, 0.02], lambda v: 'baseline' if v == 0.1 else f'late dt {v}', 'late dt 0.02'),
                                           ('simulated drops', [50000, 100000, 200000, 400000], lambda v: 'baseline' if v == 200000 else f'drops {v}', 'drops 400000'))):
        for nm in show:
            ax.plot(xs, [100 * (Q[lab(v)][nm] / Q[ref][nm] - 1) for v in xs], 'o-', label=nm)
        ax.axhspan(-5, 5, color='tab:green', alpha=.1); ax.set_xscale('log'); ax.set_xlabel(ttl); ax.grid(alpha=.3)
        ax.set_ylabel('difference from the finest setting (%)')
    axs[0].legend(fontsize=7)
    fig.suptitle('Chapter 24e: convergence of the field-test quantities (green band: the 5 % target)')
    fig.tight_layout(); fig.savefig(WR / 'chap24e_convergence.png', dpi=110)


if __name__ == '__main__':
    main()

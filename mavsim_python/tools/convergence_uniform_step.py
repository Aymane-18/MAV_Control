"""
convergence_uniform_step
    - chapter 24e, follow-up: the first study showed the coarse late time step
      is not converged. This runs the same cases with ONE time step throughout
      (0.02, 0.01, 0.005 s) to find the converged values.
      Writes water_release/chap24e_uniform_step.json.

    usage: python tools/convergence_uniform_step.py
"""
import os, sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, os.fspath(ROOT)); sys.path.insert(0, os.fspath(ROOT / 'tools'))
import convergence_spray as C
from water_release.parallel import run_cases

STEPS = [0.01, 0.005]


def main():
    jobs, keys = [], []
    for dt in STEPS:
        for c in C.CASES:
            jobs.append(dict(case=c, kw=dict(C.BASE, dt=dt, dt_late=dt))); keys.append((dt, c))
    order = sorted(range(len(jobs)), key=lambda i: jobs[i]['kw']['dt'])
    out = run_cases(C.job, [jobs[i] for i in order], progress=lambda i, n: print(f'  {i}/{n}', flush=True))
    res = {keys[i]: o for i, o in zip(order, out)}
    prev = json.load(open(C.WR / 'chap24e_convergence.json'))['values']
    Q = {'0.02 then 0.1 (old baseline)': prev['baseline'], '0.02 throughout': prev['late dt 0.02']}
    for dt in STEPS:
        Q[f'{dt} throughout'] = C.quantities({c: res[(dt, c)] for c in C.CASES})
    json.dump(dict(values=Q), open(C.WR / 'chap24e_uniform_step.json', 'w'), indent=1)
    cols = list(Q)
    print(f"{'quantity':46s} " + ' '.join(f'{c[:16]:>16s}' for c in cols) + '   0.01 vs 0.005')
    for nm in Q[cols[0]]:
        a, b = Q['0.01 throughout'][nm], Q['0.005 throughout'][nm]
        print(f"{nm:46s} " + ' '.join(f'{Q[c][nm]:16.2f}' for c in cols) + f'   {100 * (a - b) / b:+6.1f} %')


if __name__ == '__main__':
    main()

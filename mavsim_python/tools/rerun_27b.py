"""
rerun_27b
    - chapter 27b: run the affected benchmarks again with the repaired code and
      keep their output apart. Plan: water_release/chap27b_plan.json.

      Each benchmark script writes to its usual files; this script moves what
      it wrote to water_release/chap27b/ and puts the originally reported
      files back, so the earlier record stays as it was.

    usage: python tools/rerun_27b.py [name ...]      (default: all, in order)
"""
import os, sys, json, shutil, subprocess
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, os.fspath(ROOT))
WR, OUT = ROOT / 'water_release', ROOT / 'water_release' / 'chap27b'
RUNS = {'27': ['tools/test_variable_rate.py'], '24h': ['tools/test_agdisp_cases.py'], '24g': ['tools/test_stoneville.py'],
        '24f': ['tools/retest_physics.py', '--only', 'decay'], '25': ['tools/test_mixed_boom.py'], '26': ['tools/test_swath.py']}


def git(*a):
    return subprocess.run(['git', *a], cwd=ROOT, capture_output=True, text=True).stdout


def dirty():
    """files under water_release (outside chap27b) that differ from the commit: [(flag, path)]"""
    top = Path(git('rev-parse', '--show-toplevel').strip())
    out = []
    for line in git('status', '--porcelain', '--untracked-files=all', 'water_release').splitlines():
        f = top / line[3:].strip()
        if OUT not in f.parents:
            out.append((line[:2].strip(), f))
    return out


def flow_investigation():
    from water_release import variable_rate as VR
    D = json.load(open(WR / 'agri' / 'thomson_at402b_variable_rate.json'))['flow_profiles']
    tr = {k: (0.1 * np.arange(len(v['command_L_min'])), np.array(v['command_L_min'], float), np.array(v['actual_L_min'], float)) for k, v in D.items() if k != 'note'}
    t6, c6, a6 = tr['fig6']; t7, c7, a7 = tr['fig7']
    tau, delay, _ = VR.fit_lag(t6, c6, a6)
    out = dict(tau_s=tau, delay_s=delay, changes=[])
    for name, (t, c, a) in tr.items():
        for i in np.where(np.diff(c) != 0)[0] + 1:
            out['changes'].append(dict(trace=name, t_s=float(t[i]), command_from=float(c[i - 1]), command_to=float(c[i]), flow_before=float(a[i - 1]), flow_same_sample=float(a[i]),
                                       moved_fraction=float((a[i] - a[i - 1]) / (c[i] - a[i - 1]))))
    pred = VR.predict_trace(t7, c7, tau, delay)
    on = c7 > 0
    e2 = (pred - a7) ** 2
    changed = np.zeros(len(c7), bool); changed[np.where(np.diff(c7) != 0)[0] + 1] = True
    mean_cmd = c7[on].mean()
    out['original_mark'] = dict(rms_pct=float(100 * np.sqrt(e2[on].mean()) / mean_cmd), area_ratio_model=float(pred.sum() / c7.sum()), area_ratio_measured=float(a7.sum() / c7.sum()))
    order = np.argsort(e2[on])[::-1][:3]
    out['largest_samples'] = [dict(t_s=float(t7[on][j]), share_of_squared_error=float(e2[on][j] / e2[on].sum())) for j in order]
    out['rms_pct_without_change_samples'] = float(100 * np.sqrt(e2[on & ~changed].mean()) / mean_cmd)
    # if the time of each change within its sample were known: one free time per change, tau and delay as fitted
    dt = 0.01
    tt = np.arange(0.0, t7[-1] + dt / 2, dt); idx = np.round(t7 / dt).astype(int)
    steps = np.where(np.diff(c7) != 0)[0] + 1
    shift = np.zeros(len(steps))
    def build(sh):
        cmd = np.zeros(len(tt)); edges = [t7[i] - s for i, s in zip(steps, sh)]
        for k, i in enumerate(steps):
            hi = edges[k + 1] if k + 1 < len(steps) else tt[-1] + 1
            cmd[(tt >= edges[k] - 1e-9) & (tt < hi - 1e-9)] = c7[i]
        return VR.boom_flow(cmd, dt, tau, delay)[idx]
    for _ in range(3):
        for k in range(len(steps)):
            best = min(np.arange(0.0, 0.1001, 0.01), key=lambda s: np.sum((build(np.r_[shift[:k], s, shift[k + 1:]]) - a7)[on] ** 2))
            shift[k] = best
    p2 = build(shift)
    out['bound_known_change_times'] = dict(rms_pct=float(100 * np.sqrt(((p2 - a7) ** 2)[on].mean()) / mean_cmd), change_earlier_by_s=shift.tolist())
    tau7, delay7, rms7 = VR.fit_lag(t7, c7, a7)
    p7 = VR.predict_trace(t7, c7, tau7, delay7)
    out['best_single_lag_on_the_held_back_pass'] = dict(tau_s=tau7, delay_s=delay7, rms_pct=float(100 * np.sqrt(((p7 - a7) ** 2)[on].mean()) / mean_cmd))
    for name, (t, c, a) in tr.items():
        i0 = int(np.argmax(c > 0)); i1 = i0 + int(np.argmax(c[i0:] != c[i0]))
        out.setdefault('first_zone_after_settling', {})[name] = dict(command=float(c[i0]), mean_flow=float(a[i0 + 3:i1].mean()), over_command_pct=float(100 * (a[i0 + 3:i1].mean() / c[i0] - 1)))
    return out


def main():
    OUT.mkdir(exist_ok=True)
    names = sys.argv[1:] or list(RUNS)
    json.dump(flow_investigation(), open(OUT / 'flow_investigation.json', 'w'), indent=1)
    print('flow investigation written', flush=True)
    for name in names:
        assert not dirty(), 'water_release must be clean before a rerun'
        print('==', name, flush=True)
        p = subprocess.run([sys.executable, *RUNS[name]], cwd=ROOT, capture_output=True, text=True)
        (OUT / f'chap{name}_rerun.log').write_text(p.stdout + ('\n--- stderr ---\n' + p.stderr[-4000:] if p.returncode else ''))
        print(p.stdout[-1500:], flush=True)
        for flag, f in dirty():
            shutil.copy(f, OUT / f.name)
            if flag == '??':
                f.unlink()
            else:
                git('checkout', '--', os.fspath(f))
        if p.returncode:
            print('FAILED', name, p.stderr[-2000:], flush=True)


if __name__ == '__main__':
    main()

"""
sweep_spectrum
    - chapter 23.3: what drop-size spectrum would the breakup have to produce
      for the cloud model to match the drop tests? A diagnostic sweep, not a
      test; see water_release/chap23c_spectrum_plan.json (commit 7a4eb11).
      Writes water_release/chap23c_spectrum.json.

    usage: python tools/sweep_spectrum.py [--quick] [--final <label>]
"""
import sys, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'tools'))
from water_release.cloud_model import run, line_lengths, MODES, GAL, FT, KNOT
import drift_ground_pattern as D

WR = ROOT / 'water_release'
N = 2000 if '--quick' in sys.argv else 20000
N_FINAL = 100000
LEV = [0.5, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
GRID_L, GRID_W = 2010.0 * FT, 225.0 * FT
logerr = D.logerr


def spectra():
    """the two families of the plan"""
    out = {}
    for f in (0.5, 0.7, 1.0, 1.4, 2.0, 3.0):
        out[f'scaled x{f}'] = [(n, k, f * r) for n, k, r in MODES]
    for phi in (0.1, 0.2, 0.35, 0.5):
        for f in (1.0, 2.0):
            out[f'mist {phi:.2f} + scaled x{f}'] = ([('mist', 4.0, 50e-6, phi)] +
                                                    [(n, k, f * r, (1 - phi) / 3) for n, k, r in MODES])
    return out


def one(d, modes, n):
    w = d['wind_mph'] * 0.44704
    th = np.radians(d['wind_dir_deg'])
    return run(d['volume_gal'] * GAL, d['flow_gps'] * GAL, d['speed_kn'] * KNOT, d['height_ft'] * FT,
               wind=(-w * np.cos(th), -w * np.sin(th)), T_a=293.15, RH=0.3,
               n_drops=n, mass='load', modes=modes, history=True)


def on_grid(res):
    x, y, w = res['x'], res['y'], res['w']
    if len(x) == 0:
        return 0.0
    xc = np.average(x, weights=w)
    ins = (np.abs(x - xc) <= GRID_L / 2) & (np.abs(y) <= GRID_W / 2)
    return float(w[ins].sum() / res['volume_m3'])


def evaluate(drops, modes, n):
    rows, bracket, widths, recs = [], 0, [], []
    for d in drops:
        r = one(d, modes, n)
        lo, hi = 100 * on_grid(r), 100 * r['recovered']
        m = d['recovered_pct']
        bracket += (lo - 3 <= m <= hi + 3)
        widths.append(float((r['y'].max() - r['y'].min()) / FT) if len(r['y']) else 0.0)
        recs.append(dict(drop=d['drop'], measured=m, grid=lo, all=hi))
        ll5 = line_lengths(r, LEV, 5.0, 5.0); ll15 = line_lengths(r, LEV, 15.0, 15.0)
        for c, L in d['line_length_ft'].items():
            if c != 'source':
                rows.append((float(L), ll5.get(float(c), 0.0), ll15.get(float(c), 0.0)))
    meas = np.array([a for a, _, _ in rows])
    e5 = logerr(np.array([b for _, b, _ in rows]), meas)
    e15 = logerr(np.array([c for _, _, c in rows]), meas)
    return dict(bracketed=int(bracket), n_drops=len(drops),
                rms_log_5=float(np.sqrt(np.mean(e5 ** 2))), rms_log_15=float(np.sqrt(np.mean(e15 ** 2))),
                within2_5=float(np.mean(np.abs(e5) < np.log(2))),
                mean_width_ft=float(np.mean(widths)),
                recovery_all_bias=float(np.mean([x['all'] - x['measured'] for x in recs])),
                recovery_grid_bias=float(np.mean([x['grid'] - x['measured'] for x in recs])),
                recoveries=recs)


def main():
    drops = [x for x in json.load(open(WR / 'gum_study_drops.json'))['drops']
             if x['chemical'].lower() == 'water' or x['chemical'].lower().startswith('unthick')]
    if '--final' in sys.argv:
        label = sys.argv[sys.argv.index('--final') + 1]
        res = json.load(open(WR / 'chap23c_spectrum.json'))
        modes = spectra()[label]
        out = evaluate(drops, modes, N_FINAL)
        res.setdefault('final', {})[label] = out
        res['passes'] = sorted({k for k, v in res.get('final', {}).items() if v['rms_log_5'] <= 0.60}
                               & set(res.get('shortlist', [])))
        json.dump(res, open(WR / 'chap23c_spectrum.json', 'w'), indent=1)
        print(label, 'at', N_FINAL, {k: round(v, 3) for k, v in out.items() if k != 'recoveries'})
        return
    res = {}
    for label, modes in spectra().items():
        s = evaluate(drops, modes, N)
        res[label] = s
        print(f"{label:26s} bracketed {s['bracketed']:2d}/24  width {s['mean_width_ft']:4.0f} ft  "
              f"bias all {s['recovery_all_bias']:+5.1f} grid {s['recovery_grid_bias']:+5.1f}  "
              f"rms log 5ft {s['rms_log_5']:.2f} 15ft {s['rms_log_15']:.2f}", flush=True)
    # the sweep's own 5 ft line lengths are under-sampled (the plan reruns
    # survivors at 100 000 before judging them), so shortlist on bracketing
    # only and apply the line-length half of the pass mark in --final
    shortlist = [k for k, s in res.items() if s['bracketed'] >= 18]
    json.dump(dict(plan='water_release/chap23c_spectrum_plan.json', n_simulated=N,
                   pass_mark='bracketed >= 18/24 (here) and RMS log (5 ft) <= 0.60 at 100 000 drops (--final)',
                   shortlist=shortlist, passes=[], sweep=res), open(WR / 'chap23c_spectrum.json', 'w'), indent=1)
    print('\nshortlist (bracketing):', shortlist if shortlist else 'none')


if __name__ == '__main__':
    main()

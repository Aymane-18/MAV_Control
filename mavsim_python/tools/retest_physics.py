"""
retest_physics
    - chapter 24f: the field tests of chapter 24 run again with one piece of
      missing wake physics at a time (vortex decay, measured wind profile,
      propeller swirl, wake turbulence). Plan: water_release/chap24f_plan.json.
      Writes water_release/chap24f_results.json and chap24f_retest.png.

    usage: python tools/retest_physics.py
"""
import os, sys, json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, os.fspath(ROOT)); sys.path.insert(0, os.fspath(ROOT / 'tools'))
import test_spray_field as TA
import test_spray_field_b as TB
from water_release.cloud_model import Wake, RHO_A
from water_release.parallel import run_cases

WR = ROOT / 'water_release'
D = TA.D
# planform area m2, propeller radius m, rpm, rated power W; keyed by wingspan
AIRCRAFT = {15.57: (27.31, 1.37, 2000.0, 507e3), 12.70: (19.05, 1.09, 2400.0, 231e3), 14.48: (33.9, 1.37, 2080.0, 597e3)}
ABL = dict(fritz=dict(z_ref=2.5, z0=0.03), sdtf=dict(z_ref=3.0, z0=0.015), thrush=dict(z_ref=2.0, z0=0.0078))
VARIANTS = {'baseline': {}, 'decay': dict(decay=True), 'wind profile': dict(abl=True), 'decay + wind profile': dict(decay=True, abl=True),
            'AGDISP ambient': dict(decay=True, agd=True), 'AGDISP ambient + propeller jet': dict(decay=True, agd=True, jet=True),
            'AGDISP ambient + jet + swirl': dict(decay=True, agd=True, jet=True, swirl=True),
            'propeller 1 s': dict(prop=1.0), 'propeller 5 s': dict(prop=5.0), 'wake turbulence 0.1': dict(wturb=0.1), 'wake turbulence 0.3': dict(wturb=0.3)}


def swirl(span, U):
    S, R, rpm, rated = AIRCRAFT[span]
    P = min(0.5 * RHO_A * U ** 2 * S * 0.1 * U / 0.8, rated)
    Q = P / (rpm * 2 * np.pi / 60)
    return R, 2 * Q / (np.pi * RHO_A * U * R ** 4)


def agdisp_prop(span, U):
    """MOD 6.0 Eqs. 30 and 33: slipstream speed excess and tip swirl, C_D 0.1, efficiency 0.8"""
    S, R, rpm, _ = AIRCRAFT[span]
    dU = 0.5 * U * (-1 + np.sqrt(1 + 0.1 * S / (np.pi * R ** 2)))
    return R, dU, U ** 3 * 0.1 * S / (np.pi * 0.8 * (rpm * 2 * np.pi / 60) * R ** 3 * (U + dU))


SECOND = [v for v in VARIANTS if v.startswith('AGDISP')]


def job(kind, study, var, kw):
    v = VARIANTS[var]

    def make(span, mass, U, **k):
        extra = {}
        if v.get('decay'):
            extra['decay_b'] = 0.56
        if v.get('prop'):
            R, om = swirl(round(span, 2), U)
            extra['prop'] = dict(R=R, omega=om, z_off=0.0, tau=v['prop'])
        if v.get('wturb'):
            extra['turb_frac'] = v['wturb']
        if v.get('swirl'):
            R, dU, vt = agdisp_prop(round(span, 2), U)
            extra['prop'] = dict(R=R, v_tip=vt, z_off=0.0)
        w = Wake(span, mass, U, **k, **extra)
        if v.get('jet'):
            R, dU, vt = agdisp_prop(round(span, 2), U)
            w.jet = dict(R=R, dU=dU)
        return w
    TA.Wake = TB.Wake = make
    if v.get('abl'):
        kw = dict(kw, abl=ABL[study])
    if v.get('agd'):
        kw = dict(kw, abl=dict(ABL[study], model='agdisp'))
    return (TA.one if kind == 'a' else TB.one)(**kw)


def main():
    jobs, keys = [], []
    cols = D['replicates_columns']; reps = [dict(zip(cols, r)) for r in D['replicates'] if r[cols.index('rep')] in D['valid_replicates']]
    first = json.load(open(WR / 'chap24f_results.json'))['variants'] if ('--second' in sys.argv or '--only' in sys.argv) else {}
    todo = SECOND if '--second' in sys.argv else [v for v in VARIANTS if v not in SECOND]
    if '--only' in sys.argv:                              # one variant again, the others kept as they are in the file
        todo = [sys.argv[sys.argv.index('--only') + 1]]
    for var in todo:
        for r in reps:
            keys.append((var, 'fritz', r['treatment'], r['rep']))
            jobs.append(dict(kind='a', study='fritz', var=var, kw=dict(treatment=r['treatment'], wind_speed=r['wind_m_s'], angle_deg=r['angle_off_ideal_deg'],
                                                                         temp_C=r['temp_C'], RH_pct=r['RH_percent'])))
        for k, j in (('control', TB.a_job('control')), ('fine', TB.a_job('fine')), ('high', TB.a_job('control', height=6.7))):
            keys.append((var, 'sdtf', k)); jobs.append(dict(kind='b', study='sdtf', var=var, kw=j))
        keys.append((var, 'thrush')); jobs.append(dict(kind='b', study='thrush', var=var, kw=dict(TB.b_job(), tower_y=-(TB.SW / 2 + 50.0))))
    print(len(jobs), 'runs', flush=True)
    res = dict(zip(keys, run_cases(job, jobs, progress=lambda i, n: print(f'  {i}/{n}', flush=True) if i % 10 == 0 else None)))
    out = dict(plan='water_release/chap24f_plan.json', swirl_rad_s={str(s): swirl(s, u)[1] for s, u in ((15.57, TA.U), (12.70, 48.0), (14.48, TB.B['speed_m_s']))}, variants={})
    for var in VARIANTS:
        if var not in todo:
            if var in first:
                out['variants'][var] = first[var]
            continue
        e = {}
        for k in ('downwind', 'tower'):
            vals = [TA.reduction(res[(var, 'fritz', 'reference', i)][k], res[(var, 'fritz', 'DRT', i)][k]) for i in D['valid_replicates']]
            e['fritz_reduction_' + k] = float(np.mean(vals))
        e['fritz_reference_tower_share'] = [res[(var, 'fritz', 'reference', i)]['tower'] for i in D['valid_replicates']]
        e['fritz_reference_downwind_share'] = [res[(var, 'fritz', 'reference', i)]['downwind'] for i in D['valid_replicates']]
        m = {k: TB.a_metrics(res[(var, 'sdtf', k)]) for k in ('control', 'fine', 'high')}
        e['sdtf_fine_over_control'] = m['fine']['at_23m'] / m['control']['at_23m']
        e['sdtf_high_over_low'] = m['high']['at_23m'] / m['control']['at_23m']
        e['sdtf_control_pct'] = 100 * m['control']['at_23m']
        e['sdtf_near_over_23m'] = m['control']['at_7m6'] / m['control']['at_23m']
        t = res[(var, 'thrush')]; b = TB.b_metrics(t)
        tw = np.array(t['tower']); t2, t5, t10 = tw[1:3].mean(), tw[4:6].mean(), tw[9:11].mean()
        e.update(thrush_r=b['r'], thrush_ratio_20_0=b['ratio_20_0'], thrush_ratio_50_0=b['ratio_50_0'], thrush_peak_m=b['peak_station_m'], thrush_profile=b['profile_scaled'],
                 thrush_tower_2_over_5=float(t2 / t5) if t5 > 0 else None, thrush_tower_10_over_5=float(t10 / t5) if t5 > 0 else None, thrush_tower_per_m=t['tower'])
        e['pass'] = dict(fritz_downwind=bool(25.8 <= e['fritz_reduction_downwind'] <= 87.8), fritz_tower=bool(57.6 <= e['fritz_reduction_tower'] <= 94.6),
                         sdtf_fine=bool(2 / 1.5 <= e['sdtf_fine_over_control'] <= 3.0), sdtf_height=bool(2.5 / 1.5 <= e['sdtf_high_over_low'] <= 3.75),
                         sdtf_level=bool(3.75 <= e['sdtf_control_pct'] <= 15), thrush_r=bool(b['r'] >= 0.8), thrush_20=bool(0.175 <= b['ratio_20_0'] <= 0.70))
        out['variants'][var] = e
        print(f"{var:22s} Fritz {e['fritz_reduction_downwind']:5.1f} / {e['fritz_reduction_tower']:5.1f}  ref tower {np.round(e['fritz_reference_tower_share'], 1).tolist()}"
              f" | TF f/c {e['sdtf_fine_over_control']:.2f} h/l {e['sdtf_high_over_low']:.2f} ctl {e['sdtf_control_pct']:.1f} % 7.6/23 {e['sdtf_near_over_23m']:.1f}"
              f" | Thrush r {b['r']:.2f} 20/0 {b['ratio_20_0']:.2f} 50/0 {b['ratio_50_0']:.3f} peak {b['peak_station_m']:+.0f} tower 2/5 {e['thrush_tower_2_over_5']} 10/5 {e['thrush_tower_10_over_5']}"
              f" | passes {sum(e['pass'].values())}/7", flush=True)
    out['measured'] = dict(fritz_reduction_downwind=56.8, fritz_reduction_tower=76.1, fritz_reference_tower_share=[20.7, 8.9, 8.8], sdtf_fine_over_control=2.0, sdtf_high_over_low=2.5,
                           sdtf_control_pct=7.5, thrush_ratio_20_0=0.35, thrush_ratio_50_0=0.043, thrush_peak_m=5.0, thrush_tower_2_over_5=37.24 / 47.35, thrush_tower_10_over_5=31.4 / 47.35)
    json.dump(out, open(WR / 'chap24f_results.json', 'w'), indent=1)

    names = [n for n in VARIANTS if n in out['variants']]; V = out['variants']; M = out['measured']
    panels = [('fritz_reduction_downwind', 'Fritz: reduction downwind (%)', (25.8, 87.8)), ('sdtf_high_over_low', 'Task Force: high / low release', (1.67, 3.75)),
              ('sdtf_control_pct', 'Task Force: control at 23 m (% of rate)', (3.75, 15)), ('thrush_r', 'Thrush: profile correlation', (0.8, 1.0)),
              ('thrush_ratio_20_0', 'Thrush: 20 m / edge', (0.175, 0.70)), ('thrush_tower_10_over_5', 'Thrush tower: 10 m / 5 m (no pass mark)', None)]
    fig, axs = plt.subplots(2, 3, figsize=(17, 9))
    for ax, (k, title, band) in zip(axs.ravel(), panels):
        vals = [V[n][k] or 0 for n in names]
        ax.barh(range(len(names)), vals, color=['tab:gray' if n == 'baseline' else 'tab:green' if n in SECOND else 'tab:orange' if n[:4] in ('prop', 'wake') else 'tab:blue' for n in names])
        if band:
            ax.axvspan(band[0], band[1], color='tab:green', alpha=.15)
        if k in M:
            ax.axvline(M[k], color='k', ls='--')
        ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=8); ax.invert_yaxis(); ax.set_title(title, fontsize=10); ax.grid(alpha=.3, axis='x')
    fig.suptitle('Chapter 24f: one wake term at a time (green: pass band; dashed: measured or stated; blue: documented constants; dark green: AGDISP turbulence closure; orange: exploratory brackets)')
    fig.tight_layout(); fig.savefig(WR / 'chap24f_retest.png', dpi=110)


if __name__ == '__main__':
    main()

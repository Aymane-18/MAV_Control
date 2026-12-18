"""
retest_turbulence
    - chapter 24c: chapters 23.1, 24a and 24b run again with the wind profile
      and turbulence switched on in the drop flight, following
      water_release/chap24c_plan.json. The pass marks are the original ones.
      Writes water_release/chap24c_results.json and chap24c_retest.png.

    usage: python tools/retest_turbulence.py [--quick] [--only 24a,24b,23]
"""
import os, sys, json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, os.fspath(ROOT)); sys.path.insert(0, os.fspath(ROOT / 'tools'))
argv = list(sys.argv)
ONLY = argv[argv.index('--only') + 1].split(',') if '--only' in argv else ['24a', '24b', '23']
QUICK = '--quick' in argv
sys.argv = [argv[0]] + (['--quick'] if QUICK else [])      # the imported tests read sys.argv
import test_spray_field as TA
import test_spray_field_b as TB
import test_cloud_model as TC
from water_release.cloud_model import line_lengths
from water_release.parallel import run_cases

WR = ROOT / 'water_release'
Z0V = dict(base=1.0, z0_x3=3.0, z0_div3=1 / 3.0)


OLD = dict(gwake=False, impact_interp=False, dt=0.02, dt_late=0.1)     # as published in 24c
def job_a(kw): return TA.one(**kw, **OLD)
def job_b(kw): return TB.one(**kw, **OLD)


def job_c(kw):
    d = kw['d']
    r = TC.predict(d, mass='load', abl=kw['abl'])
    ll = line_lengths(r, TC_LEV, dx_ft=5.0, dy_ft=5.0)
    return dict(ll={str(k): float(v) for k, v in ll.items()}, recovered=100 * r['recovered'])


TC_LEV = [0.5, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]


def any_job(kind, kw):
    return dict(a=job_a, b=job_b, c=job_c)[kind](kw)


def main():
    jobs, keys = [], []
    D = TA.D
    if '24a' in ONLY:
        cols = D['replicates_columns']; reps = [dict(zip(cols, r)) for r in D['replicates']]
        for vn, f in Z0V.items():
            for r in reps:
                if vn != 'base' and r['rep'] not in D['valid_replicates']:
                    continue
                jobs.append(dict(kind='a', kw=dict(treatment=r['treatment'], wind_speed=r['wind_m_s'], angle_deg=r['angle_off_ideal_deg'],
                                                   temp_C=r['temp_C'], RH_pct=r['RH_percent'], abl=dict(z_ref=2.0, z0=0.03 * f))))
                keys.append(('24a', vn, r['treatment'], r['rep']))
    if '24b' in ONLY:
        for vn, f in Z0V.items():
            ab = dict(z_ref=3.0, z0=0.015 * f)
            for k, j in (('control', TB.a_job('control')), ('fine', TB.a_job('fine')), ('high', TB.a_job('control', height=6.7)),
                         ('coarse', TB.a_job('coarse')), ('boom82', TB.a_job('control', boom=0.82))):
                if vn != 'base' and k in ('coarse', 'boom82'):
                    continue
                jobs.append(dict(kind='b', kw=dict(j, abl=ab))); keys.append(('24bA', vn, k))
            jobs.append(dict(kind='b', kw=dict(TB.b_job(), abl=dict(z_ref=2.0, z0=0.03 * f)))); keys.append(('24bB', vn))
    if '23' in ONLY:
        data = json.load(open(WR / 'gum_study_drops.json'))['drops']
        low = [d for d in data if d['chemical'].lower() == 'water' or d['chemical'].lower().startswith('unthick')]
        for vn, ab in (('base', dict(z_ref=2.0, z0=0.01)), ('z0_x3', dict(z_ref=2.0, z0=0.03)), ('z0_div3', dict(z_ref=2.0, z0=0.0033)),
                       ('wind_at_6m', dict(z_ref=6.0, z0=0.01))):
            for d in low:
                jobs.append(dict(kind='c', kw=dict(d=d, abl=ab))); keys.append(('23', vn, d['drop']))
    print(len(jobs), 'runs', flush=True)
    res = dict(zip(keys, run_cases(any_job, jobs, progress=lambda i, n: print(f'  {i}/{n}', flush=True) if i % 8 == 0 else None)))
    out = dict(plan='water_release/chap24c_plan.json', quick=QUICK)

    if '24a' in ONLY:
        fr = D['field_reduction_percent']; old = json.load(open(WR / 'chap24_results.json'))
        o = {}
        for vn in Z0V:
            e = {}
            for k in ('downwind', 'tower'):
                v = [TA.reduction(res[('24a', vn, 'reference', i)][k], res[('24a', vn, 'DRT', i)][k]) for i in D['valid_replicates']]
                e[k] = dict(per_rep=v, mean=float(np.mean(v)), sd=float(np.std(v, ddof=1)))
            o[vn] = e
        b = o['base']
        pm = dict(downwind=bool(25.8 <= b['downwind']['mean'] <= 87.8), tower=bool(57.6 <= b['tower']['mean'] <= 94.6))
        out['24a'] = dict(reductions=o, field=fr, without_turbulence={k: old['reductions']['model'][k]['mean'] for k in ('downwind', 'tower')},
                          pass_mark=dict(**pm, passed=all(pm.values())),
                          replicates=[dict(treatment=r['treatment'], rep=r['rep'], measured=dict(in_swath=r['in_swath_pct'], downwind=r['downwind_pct'], tower=r['tower_50m_pct']),
                                           model={k: v for k, v in res[('24a', 'base', r['treatment'], r['rep'])].items() if k != 'profile'}) for r in reps])
        print('\n24a  reduction downwind / tower (field 56.8 +- 31.0 / 76.1 +- 18.5; without turbulence 36.3 / 92.5)')
        for vn, e in o.items():
            print(f"  {vn:8s} {e['downwind']['mean']:.1f} +- {e['downwind']['sd']:.1f} / {e['tower']['mean']:.1f} +- {e['tower']['sd']:.1f}")
        print('  pass:', pm)
        for r in out['24a']['replicates']:
            m, q = r['measured'], r['model']
            print(f"   {r['treatment']:9s} {r['rep']}  {m['in_swath']:5.1f} {m['downwind']:5.1f} {m['tower']:5.1f} | {q['in_swath']:5.1f} {q['downwind']:5.1f} {q['tower']:5.1f}  on ground {q['on_ground']:.0f} %")

    if '24b' in ONLY:
        old = json.load(open(WR / 'chap24b_results.json'))
        oa, ob = {}, {}
        for vn in Z0V:
            m = {k: TB.a_metrics(res[('24bA', vn, k)]) for k in ('control', 'fine', 'high')}
            oa[vn] = dict(fine_over_control=m['fine']['at_23m'] / m['control']['at_23m'], high_over_low=m['high']['at_23m'] / m['control']['at_23m'],
                          control_at_23m_pct_of_rate=100 * m['control']['at_23m'], near_over_23m=m['control']['at_7m6'] / m['control']['at_23m'],
                          landed_beyond_edge_pct=m['control']['landed_beyond_edge_pct'], never_landed_pct=m['control']['never_landed_pct'])
            ob[vn] = TB.b_metrics(res[('24bB', vn)])
        c = TB.a_metrics(res[('24bA', 'base', 'control')])
        oa['base']['coarse_over_control'] = TB.a_metrics(res[('24bA', 'base', 'coarse')])['at_23m'] / c['at_23m']
        oa['base']['boom82_over_boom68'] = TB.a_metrics(res[('24bA', 'base', 'boom82')])['at_23m'] / c['at_23m']
        a, b = oa['base'], ob['base']
        pm = dict(fine_over_control=bool(2 / 1.5 <= a['fine_over_control'] <= 3.0), high_over_low=bool(2.5 / 1.5 <= a['high_over_low'] <= 3.75),
                  control_level=bool(3.75 <= a['control_at_23m_pct_of_rate'] <= 15), correlation=bool(b['r'] >= 0.8), ratio_20_0=bool(0.175 <= b['ratio_20_0'] <= 0.70))
        out['24b'] = dict(study_A=oa, study_B=ob, stations_m=TB.STN.tolist(),
                          measured_B_scaled=(np.array(TB.B['table3']['no_VG_mean']) / np.mean(TB.B['table3']['no_VG_mean'])).tolist(),
                          without_turbulence=dict(A=old['study_A']['base'] | dict(near_over_23m=old['study_A']['control_near_over_23m']), B=old['study_B']['runs']['base']),
                          pass_mark=dict(**pm, passed=all(pm.values())))
        print('\n24b A (stated 2.0 / 2.5 / 7.5 %; without turbulence 2.06 / 7.93 / 4.5 %)')
        for vn, e in oa.items():
            print(f"  {vn:8s} fine/control {e['fine_over_control']:.2f}  high/low {e['high_over_low']:.2f}  control {e['control_at_23m_pct_of_rate']:.1f} %  7.6/23 m {e['near_over_23m']:.2f}"
                  f"  beyond edge {e['landed_beyond_edge_pct']:.1f} %  never lands {e['never_landed_pct']:.1f} %")
        print(f"  coarse/control {a['coarse_over_control']:.2f}  boom82/68 {a['boom82_over_boom68']:.2f}")
        print('24b B (measured peak +5 m, 20/0 0.35, 50/0 0.043; without turbulence r 0.34, 20/0 0.04)')
        for vn, e in ob.items():
            print(f"  {vn:8s} r {e['r']:.2f}  peak {e['peak_station_m']:+.0f} m  20/0 {e['ratio_20_0']:.2f}  50/0 {e['ratio_50_0']:.3f}  landed {e['landed_pct']:.0f} %")
        print('  pass:', pm)

    if '23' in ONLY:
        old = json.load(open(WR / 'chap23_cloud_results.json'))
        oc = {}
        for vn in ('base', 'z0_x3', 'z0_div3', 'wind_at_6m'):
            p, m, rec = [], [], []
            for d in low:
                q = res[('23', vn, d['drop'])]
                rec.append((d['recovered_pct'] - q['recovered']) ** 2)
                for c_, L in d['line_length_ft'].items():
                    if c_ == 'source':
                        continue
                    p.append(q['ll'].get(str(float(c_)), q['ll'].get(str(int(float(c_))), 0.0))); m.append(float(L))
            e = TC.logerr(np.array(p), np.array(m))
            oc[vn] = dict(rms_log=float(np.sqrt(np.mean(e ** 2))), within2=float(np.mean(np.abs(e) < np.log(2))), recovery_rms_points=float(np.sqrt(np.mean(rec))),
                          mean_recovered=float(np.mean([res[('23', vn, d['drop'])]['recovered'] for d in low])))
        out['23'] = dict(with_turbulence=oc, without_turbulence=dict(rms_log=old['scores']['cloud_5ft']['rms_log'], within2=old['scores']['cloud_5ft']['within2'],
                                                                     recovery_rms_points=old['recovery_rms_points']),
                         mean_measured_recovery=float(np.mean([d['recovered_pct'] for d in low])))
        print(f"\n23.1 on 5 ft cells (without turbulence: RMS log {old['scores']['cloud_5ft']['rms_log']:.3f}, within x2 {100 * old['scores']['cloud_5ft']['within2']:.0f} %, recovery RMS {old['recovery_rms_points']:.1f})")
        for vn, e in oc.items():
            print(f"  {vn:10s} RMS log {e['rms_log']:.3f}  within x2 {100 * e['within2']:.0f} %  recovery RMS {e['recovery_rms_points']:.1f}  mean recovered {e['mean_recovered']:.0f} % (measured {out['23']['mean_measured_recovery']:.0f} %)")

    name = 'chap24c_results.json' if len(ONLY) == 3 and not QUICK else 'chap24c_partial_%s.json' % '_'.join(ONLY)
    json.dump(out, open(WR / name, 'w'), indent=1)


if __name__ == '__main__':
    main()

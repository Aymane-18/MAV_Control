"""
retest_wake
    - chapter 24d: chapters 24a and 24b run again with the repaired wake
      (vortex pair released at the boom height, with ground images, carried by
      the crosswind), and then the Thrush case with the nozzle layout and the
      per-pass winds the paper reports. Plan: water_release/chap24d_plan.json.
      The pass marks are the original ones.
      Writes water_release/chap24d_results.json and chap24d_retest.png.

    usage: python tools/retest_wake.py [--quick]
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
QUICK = '--quick' in sys.argv
D = TA.D


def any_job(kind, kw):
    kw = dict(kw, impact_interp=False)          # as published in 24d, before impact interpolation existed
    return (TA.one if kind == 'a' else TB.one)(**kw)


def thrush_nozzles(boom_frac=0.75, span=14.48, mirror=False):
    """the 34 nozzle positions of Martin & Latheef (2024); +y is upwind unless mirrored"""
    tip = boom_frac * span / 2
    pos = lambda i: 0.6 + (tip - 0.6) * (i - 1) / 30.0            # 31 positions from the fuselage side to the tip
    left = [1, 3, 5, 8, 10, 12, 14, 17, 19, 21, 23, 25, 27, 29, 31]
    right = [1, 3, 4, 5, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 31]
    y = np.array([-pos(i) for i in left] + [pos(i) for i in right] + [-0.1, 0.5])
    return (-y if mirror else y).tolist()


W5 = np.array(TB.B['weather']['wind_2m_no_VG_m_s'])
DIR5 = np.array([173.5, 181.9, 188.4, 151.0, 175.7])              # Table 1, no vortex generators, 2 m
DEV = np.radians(DIR5 - DIR5.mean())


def main():
    jobs, keys = [], []
    def add(k, kind, kw): keys.append(k); jobs.append(dict(kind=kind, kw=kw))
    cols = D['replicates_columns']; reps = [dict(zip(cols, r)) for r in D['replicates']]
    AV = dict(base={}, boom_065=dict(boom=0.65), boom_085=dict(boom=0.85), mass_2500=dict(mass=2500.0), mass_3500=dict(mass=3500.0))
    for vn, kw in AV.items():
        for r in reps:
            if vn != 'base' and r['rep'] not in D['valid_replicates']:
                continue
            add(('24a', vn, r['treatment'], r['rep']), 'a', dict(treatment=r['treatment'], wind_speed=r['wind_m_s'], angle_deg=r['angle_off_ideal_deg'],
                                                               temp_C=r['temp_C'], RH_pct=r['RH_percent'], gwake=True, **kw))
    BV = dict(base={}, mass_1100=dict(mass=1100.0), mass_1700=dict(mass=1700.0), wind_3p4=dict(wind=3.4), wind_5p4=dict(wind=5.4))
    for vn, kw in BV.items():
        for k, j in (('control', TB.a_job('control', **kw)), ('fine', TB.a_job('fine', **kw)), ('high', TB.a_job('control', height=6.7, **kw))):
            add(('24bA', vn, k), 'b', dict(j, gwake=True))
    add(('24bA', 'base', 'coarse'), 'b', dict(TB.a_job('coarse'), gwake=True))
    add(('24bA', 'base', 'boom82'), 'b', dict(TB.a_job('control', boom=0.82), gwake=True))
    TV = dict(base={}, boom_065=dict(boom=0.65), boom_085=dict(boom=0.85), mass_3000=dict(mass=3000.0), mass_4000=dict(mass=4000.0))
    for vn, kw in TV.items():
        add(('24bB', 'wake', vn), 'b', dict(TB.b_job(**kw), gwake=True))
    for mir in (False, True):
        tag = 'mirrored' if mir else 'as_listed'
        add(('24bB', 'layout', tag), 'b', dict(TB.b_job(), gwake=True, nozzle_y=thrush_nozzles(mirror=mir)))
        for i in range(5):
            add(('24bB', 'both', tag, i), 'b', dict(TB.b_job(wind=float(W5[i] * np.cos(DEV[i]))), gwake=True, wind_along=float(W5[i] * np.sin(DEV[i])),
                                                   nozzle_y=thrush_nozzles(mirror=mir), seed=11 + i))
    for i in range(5):
        add(('24bB', 'winds', i), 'b', dict(TB.b_job(wind=float(W5[i] * np.cos(DEV[i]))), gwake=True, wind_along=float(W5[i] * np.sin(DEV[i])), seed=11 + i))
    print(len(jobs), 'runs', flush=True)
    res = dict(zip(keys, run_cases(any_job, jobs, progress=lambda i, n: print(f'  {i}/{n}', flush=True) if i % 8 == 0 else None)))
    ec = json.load(open(WR / 'evaporation_correction.json'))['after']
    out = dict(plan='water_release/chap24d_plan.json', quick=QUICK)

    # ---- 24a
    o = {}
    for vn in AV:
        e = {}
        for k in ('downwind', 'tower'):
            v = [TA.reduction(res[('24a', vn, 'reference', i)][k], res[('24a', vn, 'DRT', i)][k]) for i in D['valid_replicates']]
            e[k] = dict(per_rep=v, mean=float(np.mean(v)), sd=float(np.std(v, ddof=1)))
        o[vn] = e
    b = o['base']
    pa = dict(downwind=bool(25.8 <= b['downwind']['mean'] <= 87.8), tower=bool(57.6 <= b['tower']['mean'] <= 94.6))
    out['24a'] = dict(reductions=o, old_wake=dict(downwind=ec['ch24a']['downwind']['mean'], tower=ec['ch24a']['tower']['mean']), pass_mark=pa,
                      replicates=[dict(treatment=r['treatment'], rep=r['rep'], measured=dict(in_swath=r['in_swath_pct'], downwind=r['downwind_pct'], tower=r['tower_50m_pct']),
                                       model={k: v for k, v in res[('24a', 'base', r['treatment'], r['rep'])].items() if k != 'profile'}) for r in reps])
    print(f"\n24a  reduction downwind / tower (field 56.8 +- 31.0 / 76.1 +- 18.5; old wake {ec['ch24a']['downwind']['mean']:.1f} / {ec['ch24a']['tower']['mean']:.1f})")
    for vn, e in o.items():
        print(f"  {vn:10s} {e['downwind']['mean']:.1f} +- {e['downwind']['sd']:.1f} / {e['tower']['mean']:.1f} +- {e['tower']['sd']:.1f}")
    print('  pass:', pa)
    for r in out['24a']['replicates']:
        m, q = r['measured'], r['model']
        print(f"   {r['treatment']:9s} {r['rep']}  {m['in_swath']:5.1f} {m['downwind']:5.1f} {m['tower']:5.1f} | {q['in_swath']:5.1f} {q['downwind']:5.1f} {q['tower']:5.1f}  on ground {q['on_ground']:.0f} %")

    # ---- 24b A
    oa = {}
    for vn in BV:
        m = {k: TB.a_metrics(res[('24bA', vn, k)]) for k in ('control', 'fine', 'high')}
        oa[vn] = dict(fine_over_control=m['fine']['at_23m'] / m['control']['at_23m'], high_over_low=m['high']['at_23m'] / m['control']['at_23m'],
                      control_at_23m_pct_of_rate=100 * m['control']['at_23m'], near_over_23m=m['control']['at_7m6'] / m['control']['at_23m'],
                      landed_beyond_edge_pct=m['control']['landed_beyond_edge_pct'], never_landed_pct=m['control']['never_landed_pct'])
    c = TB.a_metrics(res[('24bA', 'base', 'control')])
    oa['base']['coarse_over_control'] = TB.a_metrics(res[('24bA', 'base', 'coarse')])['at_23m'] / c['at_23m']
    oa['base']['boom82_over_boom68'] = TB.a_metrics(res[('24bA', 'base', 'boom82')])['at_23m'] / c['at_23m']
    a = oa['base']
    pb = dict(fine_over_control=bool(2 / 1.5 <= a['fine_over_control'] <= 3.0), high_over_low=bool(2.5 / 1.5 <= a['high_over_low'] <= 3.75),
              control_level=bool(3.75 <= a['control_at_23m_pct_of_rate'] <= 15))
    out['24b_A'] = dict(runs=oa, old_wake=ec['ch24b']['A'], pass_mark=pb)
    print(f"\n24b A (stated 2.0 / 2.5 / 7.5 %; old wake {ec['ch24b']['A']['fine_over_control']:.2f} / {ec['ch24b']['A']['high_over_low']:.2f} / {ec['ch24b']['A']['control_at_23m_pct_of_rate']:.1f} %)")
    for vn, e in oa.items():
        print(f"  {vn:10s} fine/control {e['fine_over_control']:.2f}  high/low {e['high_over_low']:.2f}  control {e['control_at_23m_pct_of_rate']:.1f} %  7.6/23 m {e['near_over_23m']:.2f}"
              f"  beyond edge {e['landed_beyond_edge_pct']:.1f} %  never lands {e['never_landed_pct']:.1f} %")
    print(f"  coarse/control {a['coarse_over_control']:.2f}  boom82/68 {a['boom82_over_boom68']:.2f}   pass: {pb}")

    # ---- 24b B
    def mean_f(ks):
        return dict(f=np.mean([res[k]['f'] for k in ks], axis=0).tolist(), landed=float(np.mean([res[k]['landed'] for k in ks])))
    ob = {('wake ' + vn): TB.b_metrics(res[('24bB', 'wake', vn)]) for vn in TV}
    for tag in ('as_listed', 'mirrored'):
        ob['layout ' + tag] = TB.b_metrics(res[('24bB', 'layout', tag)])
    ob['per-pass winds'] = TB.b_metrics(mean_f([('24bB', 'winds', i) for i in range(5)]))
    for tag in ('as_listed', 'mirrored'):
        ob['layout + winds ' + tag] = TB.b_metrics(mean_f([('24bB', 'both', tag, i) for i in range(5)]))
    ok = lambda e: dict(correlation=bool(e['r'] >= 0.8), ratio_20_0=bool(0.175 <= e['ratio_20_0'] <= 0.70))
    s1 = ok(ob['wake base']); s2a, s2b = ok(ob['layout + winds as_listed']), ok(ob['layout + winds mirrored'])
    out['24b_B'] = dict(runs=ob, stations_m=TB.STN.tolist(), measured_scaled=(np.array(TB.B['table3']['no_VG_mean']) / np.mean(TB.B['table3']['no_VG_mean'])).tolist(),
                        old_wake=ec['ch24b']['B'], pass_mark=dict(stage_1=s1, stage_2={k: bool(s2a[k] and s2b[k]) for k in s2a}),
                        passes=dict(wind_m_s=W5.tolist(), deviation_deg=np.degrees(DEV).tolist()))
    print(f"\n24b B (measured peak +5 m, 20/0 0.35, 50/0 0.043; old wake r {ec['ch24b']['B']['r']:.2f}, 20/0 {ec['ch24b']['B']['ratio_20_0']:.2f})")
    for vn, e in ob.items():
        print(f"  {vn:28s} r {e['r']:.2f}  peak {e['peak_station_m']:+.0f} m  20/0 {e['ratio_20_0']:.2f}  50/0 {e['ratio_50_0']:.3f}  landed {e['landed_pct']:.0f} %")
    print('  pass stage 1:', s1, ' stage 2:', out['24b_B']['pass_mark']['stage_2'])
    json.dump(out, open(WR / ('chap24d_quick.json' if QUICK else 'chap24d_results.json'), 'w'), indent=1)
    if QUICK:
        return

    fig, axs = plt.subplots(1, 3, figsize=(17, 5))
    ax = axs[0]
    fr = D['field_reduction_percent']
    xs = np.arange(2); wd = 0.25
    for i, (lab, vals, errs, col) in enumerate((('field (reps 2-4)', [fr['downwind']['mean'], fr['tower_50m']['mean']], [fr['downwind']['sd'], fr['tower_50m']['sd']], 'k'),
                                               ('old wake', [out['24a']['old_wake']['downwind'], out['24a']['old_wake']['tower']], [0, 0], 'tab:gray'),
                                               ('repaired wake', [b['downwind']['mean'], b['tower']['mean']], [b['downwind']['sd'], b['tower']['sd']], 'tab:blue'))):
        ax.bar(xs + (i - 1) * wd, vals, wd, yerr=errs, capsize=4, label=lab, color=col, alpha=.85)
    ax.set_xticks(xs); ax.set_xticklabels(['on the ground,\n0-20 m downwind', 'airborne at 50 m\n(tower)'])
    ax.set_ylabel('drift reduction of the coarse nozzle (%)'); ax.legend(fontsize=8); ax.grid(alpha=.3, axis='y'); ax.set_title('24a. Fritz et al. (2011)', fontsize=10)
    ax = axs[1]
    labs = ['fine / control', 'high / low release', 'control deposit\n(% of rate / 7.5)']
    stated = [2.0, 2.5, 1.0]; band = [1.5, 1.5, 2.0]
    oldv = [out['24b_A']['old_wake']['fine_over_control'], out['24b_A']['old_wake']['high_over_low'], out['24b_A']['old_wake']['control_at_23m_pct_of_rate'] / 7.5]
    newv = [a['fine_over_control'], a['high_over_low'], a['control_at_23m_pct_of_rate'] / 7.5]
    x3 = np.arange(3)
    ax.bar(x3 - wd, stated, wd, color='k', alpha=.85, label='stated', yerr=[[s - s / f for s, f in zip(stated, band)], [s * f - s for s, f in zip(stated, band)]], capsize=4)
    ax.bar(x3, oldv, wd, color='tab:gray', alpha=.85, label='old wake'); ax.bar(x3 + wd, newv, wd, color='tab:blue', alpha=.85, label='repaired wake')
    ax.set_xticks(x3); ax.set_xticklabels(labs); ax.legend(fontsize=8); ax.grid(alpha=.3, axis='y'); ax.set_title('24b-A. Spray Drift Task Force (whiskers: pass band)', fontsize=10)
    ax = axs[2]
    ax.errorbar(TB.STN, out['24b_B']['measured_scaled'], yerr=np.array(TB.B['table3']['no_VG_sd']) / np.mean(TB.B['table3']['no_VG_mean']), fmt='ko-', capsize=3, label='measured')
    ax.plot(TB.STN, out['24b_B']['old_wake']['profile_scaled'], '-', color='tab:gray', label=f"old wake (r = {out['24b_B']['old_wake']['r']:.2f})")
    ax.plot(TB.STN, ob['wake base']['profile_scaled'], 's-', color='tab:blue', label=f"repaired wake (r = {ob['wake base']['r']:.2f})")
    for tag, ls in (('as_listed', '--'), ('mirrored', ':')):
        e = ob['layout + winds ' + tag]
        ax.plot(TB.STN, e['profile_scaled'], ls, color='tab:red', label=f"+ real nozzles and per-pass wind, {tag.replace('_', ' ')} (r = {e['r']:.2f})")
    ax.axvspan(-20, 0, color='tab:green', alpha=.08)
    ax.set_xlabel('distance from the downwind edge of the swath (m)'); ax.set_ylabel('deposit, scaled to its own mean'); ax.legend(fontsize=7); ax.grid(alpha=.3)
    ax.set_title('24b-B. Thrush 510G (Martin & Latheef 2024)', fontsize=10)
    fig.suptitle('Chapter 24d: the repaired wake, and the Thrush trial as it was flown')
    fig.tight_layout(); fig.savefig(WR / 'chap24d_retest.png', dpi=110)


if __name__ == '__main__':
    main()

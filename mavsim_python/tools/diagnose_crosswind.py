"""
diagnose_crosswind
    - chapter 24i: which part of the crosswind handling accounts for the
      difference between the model and AGDISP on the two AT-802 cases of 24h.
      Plan: water_release/chap24i_plan.json. Diagnostic; nothing is adopted.
      Writes water_release/chap24i_results.json and chap24i_crosswind.png.

    usage: python tools/diagnose_crosswind.py
"""
import os, sys, json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, os.fspath(ROOT)); sys.path.insert(0, os.fspath(ROOT / 'tools'))
import test_agdisp_cases as T
from water_release import physics_config as PC
from water_release.parallel import run_cases

NOTURB = (1e-6, 1e-6, 1e-6)            # effectively none; exactly zero divides by zero in the time scale
VARIANTS = {
    'baseline': None,
    'no_wake': dict(wake='none'),
    'wake_not_carried': dict(wake='not_carried'),
    'log_profile_bare': dict(abl=dict(z_ref=2.0, z0=0.0075, sigma_over_ustar=NOTURB)),
    'log_profile_canopy': dict(abl=dict(z_ref=2.0, z0=0.128, sigma_over_ustar=NOTURB)),
    'log_profile_canopy_wake_not_carried': dict(wake='not_carried', abl=dict(z_ref=2.0, z0=0.128, sigma_over_ustar=NOTURB)),
    'agdisp_ambient': dict(abl=dict(z_ref=2.0, z0=0.0075, model='agdisp')),
}


def main():
    A = T.A; i = A['at802_boom']['inputs']; cb = A['class_boundaries_um']
    d10 = float(np.sqrt(cb['fine_to_medium']['Dv10'] * cb['medium_to_coarse']['Dv10']))
    d90 = float(np.sqrt(cb['fine_to_medium']['Dv90'] * cb['medium_to_coarse']['Dv90']))
    base = dict(span=18.06, mass=5100.0, U=i['airspeed_mph'] * 0.44704, height=i['release_height_ft'] * 0.3048,
                cross=i['wind_mph'] * 0.44704, temp_C=(i['temp_degF'] - 32) / 1.8, RH_pct=i['rh_pct'],
                rate_L_ha=i['application_gal_acre'] * 9.3540, swath=i['swath_width_ft'] * 0.3048, solids=0.03, P_kPa=276.0, defl=0.0,
                aircraft='AT-802', dv10=d10, dv90=d90)
    jobs, keys = [], []
    for v, spec in VARIANTS.items():
        for case, c in A['at802_boom']['cases'].items():
            jobs.append(dict(base, boom=c['boom_pct_wingspan'] / 100.0, nozzles=c['nozzles'], variant=spec)); keys.append((v, case))
    print(len(jobs), 'runs', flush=True)
    res = dict(zip(keys, run_cases(T.one, jobs, progress=lambda k, n: print(f'  {k}/{n}', flush=True))))
    ag = {c: A['at802_boom']['cases'][c] for c in A['at802_boom']['cases']}
    ag_fall = 100 * (ag['boom75']['downwind_deposition_pct'] - ag['boom65']['downwind_deposition_pct']) / ag['boom75']['downwind_deposition_pct']
    out = dict(plan='water_release/chap24i_plan.json', agdisp=ag, agdisp_fall_pct=ag_fall, variants={})
    print(f"\n{'variant':38s} boom75: block down air  mean  width | boom65: block down air | fall  accounts")
    print(f"{'AGDISP 8.28':38s} {ag['boom75']['application_efficiency_pct']:5.1f} {ag['boom75']['downwind_deposition_pct']:5.1f} {ag['boom75']['airborne_drift_pct']:4.2f}"
          f"              | {ag['boom65']['application_efficiency_pct']:5.1f} {ag['boom65']['downwind_deposition_pct']:5.1f} {ag['boom65']['airborne_drift_pct']:4.2f} | {ag_fall:4.1f}")
    for v in VARIANTS:
        a, b = res[(v, 'boom75')], res[(v, 'boom65')]
        fall = 100 * (a['downwind'] - b['downwind']) / a['downwind']
        ok = bool(all(ag[c]['downwind_deposition_pct'] / 2 <= res[(v, c)]['downwind'] <= 2 * ag[c]['downwind_deposition_pct'] for c in ag)
                  and ag_fall / 2 <= fall <= 2 * ag_fall)
        out['variants'][v] = dict(boom75=a, boom65=b, fall_pct=fall, accounts_for_gap=ok)
        print(f"{v:38s} {a['efficiency']:5.1f} {a['downwind']:5.1f} {a['airborne']:4.2f} {a['mean_y_m']:6.1f} {a['y90_m'] - a['y10_m']:5.1f}"
              f"  | {b['efficiency']:5.1f} {b['downwind']:5.1f} {b['airborne']:4.2f} | {fall:4.1f}  {ok}")
    json.dump(out, open(T.WR / 'chap24i_results.json', 'w'), indent=1)

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    names = list(VARIANTS); x = np.arange(len(names))
    ax[0].bar(x - 0.2, [res[(v, 'boom75')]['downwind'] for v in names], 0.4, color='#1f77b4', label='model, boom 75 %')
    ax[0].bar(x + 0.2, [res[(v, 'boom65')]['downwind'] for v in names], 0.4, color='#17becf', label='model, boom 65 %')
    for c, col in (('boom75', '#1f77b4'), ('boom65', '#17becf')):
        ax[0].axhline(ag[c]['downwind_deposition_pct'], color=col, ls='--', lw=1.2)
    ax[0].text(len(names) - 0.5, ag['boom75']['downwind_deposition_pct'] + 0.8, 'AGDISP 8.28 (dashed)', ha='right', fontsize=8)
    ax[0].set_ylabel('deposited downwind of the block, % of sprayed'); ax[0].legend(fontsize=8)
    ax[1].bar(x, [out['variants'][v]['fall_pct'] for v in names], 0.5, color='0.4')
    ax[1].axhline(ag_fall, color='k', ls='--', lw=1.2); ax[1].axhspan(ag_fall / 2, ag_fall * 2, color='g', alpha=0.08)
    ax[1].set_ylabel('fall in downwind deposition, boom 75 -> 65 % (%)')
    for a_ in ax:
        a_.set_xticks(x); a_.set_xticklabels([n.replace('_', ' ') for n in names], rotation=30, ha='right', fontsize=8); a_.grid(alpha=0.3, axis='y')
    fig.suptitle('Chapter 24i: crosswind diagnostic on the two AT-802 cases (model against published AGDISP; nothing adopted)')
    fig.tight_layout(); fig.savefig(T.WR / 'chap24i_crosswind.png', dpi=110)


if __name__ == '__main__':
    main()

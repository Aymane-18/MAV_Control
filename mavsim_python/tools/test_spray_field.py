"""
test_spray_field
    - chapter 24: the spray-boom model against the aerial treatments of the
      Fritz et al. (2011) field drift study, following
      water_release/chap24_plan.json (commit 457c4fd).
      Writes water_release/chap24_results.json and chap24_field.png.

    usage: python tools/test_spray_field.py [--quick]
"""
import os, sys, json, csv
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, os.fspath(ROOT))
from water_release.spray_boom import spray, rosin_rammler, rr_volume_below
from water_release.cloud_model import Wake
from water_release.parallel import run_cases
from water_release import physics_config as PC

LEGACY = '--legacy' in sys.argv      # the wake and impact handling of the first published runs

WR = ROOT / 'water_release'
D = json.load(open(WR / 'agri' / 'fritz2011_aerial.json'))
C = D['common']
N = 20000 if '--quick' in sys.argv else 200000
SPAN, MASS, BOOM = 15.57, 3000.0, 0.75            # Air Tractor 402B; assumptions of the plan
U, H, SWATH, LEN = C['airspeed_m_s'], C['release_height_m'], C['swath_width_m'], C['swath_length_m']
FLOW = C['application_rate_L_ha'] * 1e-3 / 1e4 * SWATH * U          # m3/s off the boom
BAND = (LEN / 2 - 10.0, LEN / 2 + 10.0)                             # collectors at mid-swath
TOWER_S, TOWER_H = 50.0, 12.5
SOLIDS = 0.0025                                  # 0.25 % v/v non-volatile adjuvant in the tank mix


def one(treatment, wind_speed, angle_deg, temp_C, RH_pct, wake=True, boom=BOOM, mass=MASS, n=N, seed=1, abl=None, gwake=None,
        dt=PC.DT, dt_late=PC.DT_LATE, impact_interp=None):
    """one pass; returns in-swath, downwind (0-20 m) and 50 m tower shares, % of applied"""
    t = D['treatments'][treatment]
    spec = rosin_rammler(t['Dv10_um'] * 1e-6, t['Dv90_um'] * 1e-6)
    a = np.radians(angle_deg)
    wind = (wind_speed * np.sin(a), -wind_speed * np.cos(a))        # along track, across (downwind is -y)
    gwake = (not LEGACY) if gwake is None else gwake
    impact_interp = (PC.IMPACT_INTERP and not LEGACY) if impact_interp is None else impact_interp
    r = spray(U=U, height_m=H, n_nozzles=t['nozzle_count'], span_m=boom * SPAN, P_pa=t['pressure_kPa'] * 1e3,
              deflection_deg=90.0, pass_length_m=LEN, spectrum=spec, wind=wind, T_a=273.15 + temp_C, RH=RH_pct / 100.0,
              n_drops=n, wake=Wake(SPAN, mass, U, ground_effect=gwake, crosswind=wind[1] if gwake else 0.0) if wake else None, flow_m3s=FLOW, seed=seed,
              crossing_y=-(SWATH / 2 + TOWER_S), solids=SOLIDS, dt=dt, dt_late=dt_late, y_stop=-(SWATH / 2 + 300.0), abl=abl,
              impact_interp=impact_interp)
    applied = FLOW / U * (BAND[1] - BAND[0])                        # m3 put down on that length of swath
    x, y, w = r['x'], r['y'], r['w_tracer']                       # the study measures dye, not water
    band = (x >= BAND[0]) & (x < BAND[1])
    s = -y - SWATH / 2                                              # distance beyond the downwind edge
    cr = r['crossing']
    tow = (cr['x'] >= BAND[0]) & (cr['x'] < BAND[1]) & (cr['z'] <= TOWER_H)
    prof_edges = np.array([-40, -20, -15, -10, -5, 0, 1, 2, 5, 10, 20, 50, 100, 200.0])
    prof = [float(w[band & (s >= lo) & (s < hi)].sum() / applied * 100) for lo, hi in zip(prof_edges[:-1], prof_edges[1:])]
    return dict(in_swath=float(w[band & (s >= -SWATH) & (s < 0)].sum() / applied * 100),
                downwind=float(w[band & (s >= 0) & (s < 20)].sum() / applied * 100),
                beyond_20=float(w[band & (s >= 20)].sum() / applied * 100),
                tower=float(r['w_start'][tow].sum() / applied * 100),
                on_ground=float(100 * w.sum() / r['applied_m3']), profile=prof, fate=r['fate'])


def reduction(ref, drt):
    return 100.0 * (ref - drt) / ref if ref > 0 else float('nan')


def main():
    cols = D['replicates_columns']
    reps = [dict(zip(cols, r)) for r in D['replicates']]
    jobs, keys = [], []
    for r in reps:
        jobs.append(dict(treatment=r['treatment'], wind_speed=r['wind_m_s'], angle_deg=r['angle_off_ideal_deg'],
                         temp_C=r['temp_C'], RH_pct=r['RH_percent']))
        keys.append(('field', r['treatment'], r['rep']))
    for t in ('reference', 'DRT'):                                  # the conditions AGDISP was run at
        jobs.append(dict(treatment=t, wind_speed=1.3, angle_deg=0.0, temp_C=28.5, RH_pct=81.0)); keys.append(('agdisp', t, 0))
    VAR = dict(no_wake=dict(wake=False), boom_065=dict(boom=0.65), boom_085=dict(boom=0.85),
               mass_2500=dict(mass=2500.0), mass_3500=dict(mass=3500.0))
    for vn, kw in VAR.items():
        for r in reps:
            if r['rep'] in D['valid_replicates']:
                jobs.append(dict(treatment=r['treatment'], wind_speed=r['wind_m_s'], angle_deg=r['angle_off_ideal_deg'],
                                 temp_C=r['temp_C'], RH_pct=r['RH_percent'], **kw))
                keys.append((vn, r['treatment'], r['rep']))
    print(len(jobs), 'runs of', N, 'drops', flush=True)
    res = dict(zip(keys, run_cases(one, jobs, progress=lambda i, n: print(f'  {i}/{n}', flush=True) if i % 6 == 0 else None)))

    def reds(tag):
        out = {}
        for k in ('downwind', 'tower'):
            v = [reduction(res[(tag, 'reference', i)][k], res[(tag, 'DRT', i)][k]) for i in D['valid_replicates']]
            out[k] = dict(per_rep=v, mean=float(np.mean(v)), sd=float(np.std(v, ddof=1)))
        return out

    fr = D['field_reduction_percent']
    model = reds('field')
    lo_hi = {k: (fr[k]['mean'] - fr[k]['sd'], fr[k]['mean'] + fr[k]['sd']) for k in ('downwind', 'tower_50m')}
    ok_d = lo_hi['downwind'][0] <= model['downwind']['mean'] <= lo_hi['downwind'][1]
    ok_t = lo_hi['tower_50m'][0] <= model['tower']['mean'] <= lo_hi['tower_50m'][1]
    ag = dict(reference=res[('agdisp', 'reference', 0)], DRT=res[('agdisp', 'DRT', 0)])
    out = dict(plan='water_release/chap24_plan.json', n_simulated=N,
               spectra={t: dict(**rosin_rammler(v['Dv10_um'] * 1e-6, v['Dv90_um'] * 1e-6),
                                below_100um_pct=100 * rr_volume_below(rosin_rammler(v['Dv10_um'] * 1e-6, v['Dv90_um'] * 1e-6), 100e-6))
                        for t, v in D['treatments'].items()},
               replicates=[dict(treatment=r['treatment'], rep=r['rep'], measured=dict(in_swath=r['in_swath_pct'], downwind=r['downwind_pct'],
                                tower=r['tower_50m_pct']), model=res[('field', r['treatment'], r['rep'])]) for r in reps],
               reductions=dict(model=model, field=fr, agdisp={k: D['agdisp'][k]['reduction'] for k in ('downwind_deposition_pct', 'airborne_drift_pct')}),
               pass_mark=dict(downwind=bool(ok_d), tower=bool(ok_t), passed=bool(ok_d and ok_t), bands=lo_hi),
               at_agdisp_conditions=dict(model=ag, agdisp=D['agdisp'],
                                         model_reduction=dict(downwind=reduction(ag['reference']['downwind'], ag['DRT']['downwind']),
                                                              tower=reduction(ag['reference']['tower'], ag['DRT']['tower']),
                                                              all_downwind=reduction(ag['reference']['downwind'] + ag['reference']['beyond_20'],
                                                                                     ag['DRT']['downwind'] + ag['DRT']['beyond_20']))),
               sensitivity={vn: reds(vn) for vn in VAR})
    json.dump(out, open(WR / ('chap24_results.json' if LEGACY else 'chap24_baseline_a.json'), 'w'), indent=1)
    print('\nreduction, DRT against reference (valid replicates 2, 3, 4):')
    print(f"  downwind 0-20 m : model {model['downwind']['mean']:.1f} +- {model['downwind']['sd']:.1f} %   field {fr['downwind']['mean']} +- {fr['downwind']['sd']}   AGDISP 74.9   in band: {ok_d}")
    print(f"  50 m tower      : model {model['tower']['mean']:.1f} +- {model['tower']['sd']:.1f} %   field {fr['tower_50m']['mean']} +- {fr['tower_50m']['sd']}   AGDISP 99.3   in band: {ok_t}")
    print('per replicate (measured | model): in-swath, downwind, tower')
    for r in out['replicates']:
        m, q = r['measured'], r['model']
        print(f"  {r['treatment']:9s} {r['rep']}  {m['in_swath']:5.1f} {m['downwind']:5.1f} {m['tower']:5.1f} | {q['in_swath']:5.1f} {q['downwind']:5.1f} {q['tower']:5.1f}   on ground {q['on_ground']:.0f} %")
    a = out['at_agdisp_conditions']
    print(f"at AGDISP's conditions: downwind 0-20 m ref {ag['reference']['downwind']:.1f} DRT {ag['DRT']['downwind']:.1f}; beyond 20 m ref {ag['reference']['beyond_20']:.1f} DRT {ag['DRT']['beyond_20']:.1f}; "
          f"tower ref {ag['reference']['tower']:.2f} DRT {ag['DRT']['tower']:.2f}  (AGDISP: deposition 35.4 / 8.9, airborne 2.96 / 0.02)")
    print('sensitivity (mean reduction downwind / tower):', {k: (round(v['downwind']['mean'], 1), round(v['tower']['mean'], 1)) for k, v in out['sensitivity'].items()})

    fig, axs = plt.subplots(1, 3, figsize=(17, 5))
    ax = axs[0]
    xs = np.arange(2); wd = 0.25
    for i, (lab, vals, errs, col) in enumerate((('field (reps 2-4)', [fr['downwind']['mean'], fr['tower_50m']['mean']], [fr['downwind']['sd'], fr['tower_50m']['sd']], 'k'),
                                               ('this model', [model['downwind']['mean'], model['tower']['mean']], [model['downwind']['sd'], model['tower']['sd']], 'tab:blue'),
                                               ('AGDISP (in the paper)', [74.9, 99.3], [0, 0], 'tab:gray'))):
        ax.bar(xs + (i - 1) * wd, vals, wd, yerr=errs, capsize=4, label=lab, color=col, alpha=.8)
    ax.set_xticks(xs); ax.set_xticklabels(['on the ground,\n0-20 m downwind', 'airborne at 50 m\n(tower)'])
    ax.set_ylabel('drift reduction of the coarse nozzle (%)'); ax.legend(fontsize=8); ax.grid(alpha=.3, axis='y')
    ax.set_title('the result the authors trust: how much the coarse nozzle helps', fontsize=10)
    ax = axs[1]
    for t, col in (('reference', 'tab:red'), ('DRT', 'tab:green')):
        mm = [r for r in out['replicates'] if r['treatment'] == t]
        for k, mk in (('in_swath', 'o'), ('downwind', 's'), ('tower', '^')):
            ax.plot([r['measured'][k] for r in mm], [r['model'][k] for r in mm], mk, color=col, label=f'{t}: {k.replace("_", " ")}')
    ax.plot([0.5, 100], [0.5, 100], 'k:'); ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xlabel('measured (% of applied; poor dye recovery)'); ax.set_ylabel('model (% of applied)'); ax.legend(fontsize=7); ax.grid(alpha=.3)
    ax.set_title('absolute values, all ten runs (read with the recovery caveat)', fontsize=10)
    ax = axs[2]
    edges = np.array([-40, -20, -15, -10, -5, 0, 1, 2, 5, 10, 20, 50, 100, 200.0])
    mid = 0.5 * (edges[:-1] + edges[1:]); wdt = np.diff(edges)
    for t, col in (('reference', 'tab:red'), ('DRT', 'tab:green')):
        p = np.array(ag[t]['profile']) / wdt
        ax.step(mid, np.maximum(p, 1e-4), where='mid', color=col, label=f'{t}: {ag[t]["on_ground"]:.0f} % lands')
    ax.axvspan(-20, 0, color='tab:green', alpha=.08); ax.set_yscale('log'); ax.set_xlim(-40, 200)
    ax.set_xlabel('distance from the downwind edge of the swath (m)'); ax.set_ylabel('% of applied per metre'); ax.legend(fontsize=8); ax.grid(alpha=.3)
    ax.set_title('model deposit across and beyond the swath (1.3 m/s crosswind)', fontsize=10)
    fig.suptitle('Chapter 24: spray-boom model against the aerial field study of Fritz et al. (2011)')
    fig.tight_layout(); fig.savefig(WR / ('chap24_field.png' if LEGACY else 'chap24_baseline_a.png'), dpi=110)


if __name__ == '__main__':
    main()

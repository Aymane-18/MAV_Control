"""
test_agdisp_cases
    - chapter 24h: the model, fixed as in physics_config, against published
      AGDISP predictions (two AT-802 boom cases; the two Fritz 2011 aerial
      treatments). Plan: water_release/chap24h_plan.json. A comparison of two
      models, not a validation against measurements.
      Writes water_release/chap24h_results.json and chap24h_agdisp.png.

    usage: python tools/test_agdisp_cases.py
"""
import os, sys, json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, os.fspath(ROOT))
from water_release import physics_config as PC
from water_release.spray_boom import spray, rosin_rammler, fate_by_release
from water_release.parallel import run_cases

WR = ROOT / 'water_release'
A = json.load(open(WR / 'agri' / 'agdisp_published_cases.json'))
F = json.load(open(WR / 'agri' / 'fritz2011_aerial.json'))
LEN, BAND, GRID, N = 100.0, (30.0, 70.0), 795.0, PC.N_DROPS
EDGES = np.array([0, 5, 10, 20, 30, 50, 75, 100, 150, 200, 300, 500, 795.0])


def one(span, mass, U, height, boom, nozzles, dv10, dv90, cross, temp_C, RH_pct, rate_L_ha, swath, solids, P_kPa, defl, aircraft, seed=1, variant=None):
    """one pass on y = 0, wind towards -y; tracer shares (% of sprayed) by where they end"""
    flow = rate_L_ha * 1e-7 * swath * U
    wind = (0.0, -cross)
    wake, abl = PC.make_model(span, mass, U, wind, aircraft=aircraft, z_ref=2.0, z0=0.0075)
    v = variant or {}                                     # chapter 24i diagnostics; None is the fixed model
    if v.get('wake') == 'none':
        wake = None
    elif v.get('wake') == 'not_carried':
        wake = PC.make_wake(span, mass, U, (0.0, 0.0))
    if 'abl' in v:
        abl = v['abl']
    r = spray(U=U, height_m=height, n_nozzles=nozzles, span_m=boom * span, P_pa=P_kPa * 1e3, deflection_deg=defl, pass_length_m=LEN,
              spectrum=rosin_rammler(dv10 * 1e-6, dv90 * 1e-6), wind=wind, T_a=273.15 + temp_C, RH=RH_pct / 100.0, n_drops=N,
              wake=wake, abl=abl, flow_m3s=flow, seed=seed, solids=solids, y_stop=-(swath / 2 + GRID), **PC.flight_kwargs())
    applied = flow / U * (BAND[1] - BAND[0])
    band = (r['x'] >= BAND[0]) & (r['x'] < BAND[1])
    y, w = r['y'][band], r['w_tracer'][band]
    s = -y - swath / 2                                    # metres beyond the downwind edge of the block
    block = 100 * w[(s >= -swath) & (s < 0)].sum() / applied
    down = 100 * w[(s >= 0) & (s <= GRID)].sum() / applied
    upwind = 100 * w[s < -swath].sum() / applied
    prof = [float(100 * w[(s >= lo) & (s < hi)].sum() / applied / (hi - lo)) for lo, hi in zip(EDGES[:-1], EDGES[1:])]
    q = np.argsort(y); cw = np.cumsum(w[q]) / w.sum()
    y10, y50, y90 = (float(y[q][np.searchsorted(cw, f)]) for f in (0.1, 0.5, 0.9))
    # chapter 27b: the same shares counted on the drops released in the band, so that they sum to 100 exactly
    f = fate_by_release(r, BAND, [-(swath / 2 + GRID), -swath / 2, swath / 2])
    by_release = dict(efficiency=100 * f['landed_in'][1], downwind=100 * f['landed_in'][0], upwind=100 * f['landed_elsewhere'], airborne=100 * f['not_landed'])
    return dict(by_release=by_release, mean_y_m=float((y * w).sum() / w.sum()), y10_m=y10, y50_m=y50, y90_m=y90,
                efficiency=float(block), downwind=float(down), upwind=float(upwind), airborne=float(100 - block - down - upwind),
                profile_pct_per_m=prof, fate=r['fate'], Dv50_um=1e6 * rosin_rammler(dv10 * 1e-6, dv90 * 1e-6)['Dv50'])


def main():
    i = A['at802_boom']['inputs']
    cb = A['class_boundaries_um']
    fm, mc = cb['fine_to_medium'], cb['medium_to_coarse']
    spectra = dict(primary=(float(np.sqrt(fm['Dv10'] * mc['Dv10'])), float(np.sqrt(fm['Dv90'] * mc['Dv90']))),
                   fine_to_medium=(fm['Dv10'], fm['Dv90']), medium_to_coarse=(mc['Dv10'], mc['Dv90']))
    base = dict(span=18.06, mass=5100.0, U=i['airspeed_mph'] * 0.44704, height=i['release_height_ft'] * 0.3048,
                cross=i['wind_mph'] * 0.44704, temp_C=(i['temp_degF'] - 32) / 1.8, RH_pct=i['rh_pct'],
                rate_L_ha=i['application_gal_acre'] * 9.3540, swath=i['swath_width_ft'] * 0.3048, solids=0.03, P_kPa=276.0, defl=0.0,
                aircraft='AT-802')
    jobs, keys = [], []
    for case, c in A['at802_boom']['cases'].items():
        geo = dict(boom=c['boom_pct_wingspan'] / 100.0, nozzles=c['nozzles'])
        for name, (d10, d90) in spectra.items():
            jobs.append(dict(base, **geo, dv10=d10, dv90=d90)); keys.append((case, name))
        d10, d90 = spectra['primary']
        jobs.append(dict(base, **geo, dv10=d10, dv90=d90, height=base['height'] - i['canopy_ft'] * 0.3048)); keys.append((case, 'canopy_top'))
        for m in (4100.0, 6100.0):
            jobs.append(dict(base, **geo, dv10=d10, dv90=d90, mass=m)); keys.append((case, f'mass_{m:.0f}'))
    C = F['common']
    for t in ('reference', 'DRT'):
        tr = F['treatments'][t]
        jobs.append(dict(span=15.57, mass=3000.0, U=C['airspeed_m_s'], height=C['release_height_m'], boom=0.75, nozzles=tr['nozzle_count'],
                         dv10=tr['Dv10_um'], dv90=tr['Dv90_um'], cross=1.3, temp_C=28.5, RH_pct=81.0, rate_L_ha=C['application_rate_L_ha'],
                         swath=C['swath_width_m'], solids=0.0025, P_kPa=tr['pressure_kPa'], defl=90.0, aircraft='AT-402B'))
        keys.append(('fritz', t))
    print(len(jobs), 'runs', flush=True)
    res = dict(zip(keys, run_cases(one, jobs, progress=lambda k, n: print(f'  {k}/{n}', flush=True))))

    out = dict(plan='water_release/chap24h_plan.json', model=PC.describe(), profile_edges_m=EDGES.tolist(),
               spectra_um={k: [round(v[0], 1), round(v[1], 1)] for k, v in spectra.items()})
    at = {}
    for case, c in A['at802_boom']['cases'].items():
        at[case] = dict(agdisp=dict(efficiency=c['application_efficiency_pct'], downwind=c['downwind_deposition_pct'], airborne=c['airborne_drift_pct']),
                        model={k[1]: res[k] for k in keys if k[0] == case})
    fall = lambda a, b: 100.0 * (a - b) / a if a > 0 else float('nan')
    ag_fall = fall(at['boom75']['agdisp']['downwind'], at['boom65']['agdisp']['downwind'])
    falls = {v: fall(at['boom75']['model'][v]['downwind'], at['boom65']['model'][v]['downwind']) for v in at['boom75']['model']}
    within2 = lambda m, a: bool(a / 2 <= m <= a * 2)
    pA = dict(downwind_level=bool(all(within2(at[c]['model']['primary']['downwind'], at[c]['agdisp']['downwind']) for c in at)),
              boom_effect=bool(ag_fall / 2 <= falls['primary'] <= ag_fall * 2))
    out['at802'] = dict(cases=at, agdisp_fall_pct=ag_fall, model_fall_pct=falls, pass_marks=pA)
    fa = F['agdisp']
    fr = {t: res[('fritz', t)] for t in ('reference', 'DRT')}
    red = fall(fr['reference']['downwind'], fr['DRT']['downwind'])
    pB = dict(downwind_level=bool(within2(fr['reference']['downwind'], fa['downwind_deposition_pct']['reference'])
                                  and within2(fr['DRT']['downwind'], fa['downwind_deposition_pct']['DRT'])),
              reduction=bool(abs(red - fa['downwind_deposition_pct']['reduction']) <= 15.0))
    out['fritz'] = dict(agdisp=fa, model=fr, model_reduction_downwind_pct=red,
                        model_reduction_airborne_pct=fall(fr['reference']['airborne'], fr['DRT']['airborne']), pass_marks=pB)
    json.dump(out, open(WR / 'chap24h_results.json', 'w'), indent=1)

    print('\nAT-802 (efficiency / downwind / airborne, % of sprayed)')
    for c in at:
        a = at[c]['agdisp']
        print(f"  {c}  AGDISP           {a['efficiency']:6.2f} {a['downwind']:6.2f} {a['airborne']:5.2f}")
        for v, m in at[c]['model'].items():
            print(f"  {c}  {v:16s} {m['efficiency']:6.2f} {m['downwind']:6.2f} {m['airborne']:5.2f}   upwind {m['upwind']:.2f}  Dv50 {m['Dv50_um']:.0f}")
    print(f"  fall in downwind deposition, 75 -> 65 % boom: AGDISP {ag_fall:.1f} %, model " + ', '.join(f'{k} {v:.1f}' for k, v in falls.items()))
    print('  pass:', pA)
    print('Fritz at the AGDISP conditions (downwind / airborne)')
    for t in fr:
        print(f"  {t:10s} AGDISP {fa['downwind_deposition_pct'][t]:5.1f} {fa['airborne_drift_pct'][t]:5.2f}   model {fr[t]['downwind']:5.1f} {fr[t]['airborne']:5.2f}  efficiency {fr[t]['efficiency']:.1f}")
    print(f"  reduction downwind: AGDISP {fa['downwind_deposition_pct']['reduction']} %, model {red:.1f} %   pass: {pB}")

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    lab, x = ['in block', 'downwind', 'airborne'], np.arange(3)
    for j, c in enumerate(at):
        a = at[c]['agdisp']
        ax[j].bar(x - 0.3, [a['efficiency'], a['downwind'], a['airborne']], 0.2, color='k', label='AGDISP 8.28 (published)')
        for k, (v, col) in enumerate((('fine_to_medium', '#17becf'), ('primary', '#1f77b4'), ('medium_to_coarse', '#9467bd'))):
            m = at[c]['model'][v]
            ax[j].bar(x - 0.1 + 0.2 * k, [m['efficiency'], m['downwind'], m['airborne']], 0.2, color=col, label='model, ' + v.replace('_', ' '))
        ax[j].set_yscale('log'); ax[j].set_ylim(0.01, 150); ax[j].set_xticks(x); ax[j].set_xticklabels(lab)
        ax[j].set_title(f"AT-802, boom {A['at802_boom']['cases'][c]['boom_pct_wingspan']} % of span", fontsize=10)
        ax[j].set_ylabel('% of active sprayed'); ax[j].grid(alpha=0.3, which='both', axis='y'); ax[j].legend(fontsize=7)
    xx = np.arange(2)
    ax[2].bar(xx - 0.3, [fa['downwind_deposition_pct'][t] for t in fr], 0.2, color='k', label='AGDISP downwind')
    ax[2].bar(xx - 0.1, [fr[t]['downwind'] for t in fr], 0.2, color='#1f77b4', label='model downwind')
    ax[2].bar(xx + 0.1, [fa['airborne_drift_pct'][t] for t in fr], 0.2, color='0.55', label='AGDISP airborne')
    ax[2].bar(xx + 0.3, [max(fr[t]['airborne'], 1e-3) for t in fr], 0.2, color='#17becf', label='model airborne')
    ax[2].set_yscale('log'); ax[2].set_ylim(0.01, 150); ax[2].set_xticks(xx); ax[2].set_xticklabels(['reference (fine)', 'DRT (coarse)'])
    ax[2].set_title('Fritz 2011 treatments at the AGDISP conditions', fontsize=10); ax[2].grid(alpha=0.3, which='both', axis='y'); ax[2].legend(fontsize=7)
    fig.suptitle('Chapter 24h: this model against published AGDISP predictions (model comparison, not field data)')
    fig.tight_layout(); fig.savefig(WR / 'chap24h_agdisp.png', dpi=110)


if __name__ == '__main__':
    main()

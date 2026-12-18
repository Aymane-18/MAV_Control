"""
test_mixed_boom
    - chapter 25: the mixed-nozzle boom (water_release/mixed_boom.py) on the
      Air Tractor 802A trial of Butts et al. (2022). Plan:
      water_release/chap25_plan.json. Writes water_release/chap25_results.json
      and chap25_mixed_boom.png.

    usage: python tools/test_mixed_boom.py
"""
import os, sys, json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, os.fspath(ROOT))
from water_release import physics_config as PC
from water_release.spray_boom import rosin_rammler
from water_release.mixed_boom import layout, area_flow_shares, composite, spray_mixed
from water_release.parallel import run_cases

WR = ROOT / 'water_release'
D = json.load(open(WR / 'agri' / 'butts2022_at802a.json'))
I = D['inputs']
SPAN, MASS, NNOZ, N = 18.06, 5100.0, 60, 600000
U, H, SWATH = I['airspeed_km_h'] / 3.6, I['flight_height_m'], I['swath_width_m']
WINDC, RATE = I['wind_km_h'] / 3.6, I['spray_volume_L_ha'] * 1e-7        # m/s, m of liquid on the ground
FLOW = RATE * SWATH * U
LEN, BAND = 100.0, (30.0, 70.0)
FIG5 = np.array([[np.nan if v is None else v for v in row] for row in D['figure5']], float)
ST = FIG5[:, 0]
G = {g['orifice']: g for g in D['nozzle_groups']}
SPEC = {o: rosin_rammler(g['Dv10_um'] * 1e-6, g['Dv90_um'] * 1e-6) for o, g in G.items()}
SHARES = {o: g['flow_share'] for o, g in G.items()}
CR = D['composite_reported']
SPEC_COMP = rosin_rammler(CR['Dv10_um'] * 1e-6, CR['Dv90_um'] * 1e-6)


def one(pattern=(0.078, 0.078, 0.125), spectra=None, shares='published', boom=0.75, mass=MASS, wake=True, seed=1, n=None):
    """one pass on y = 0, wind towards -y. Deposit at the stations in % of the application rate"""
    n = N if n is None else n
    y, orifice = layout(NNOZ, boom * SPAN, list(pattern))
    spectra = SPEC if spectra is None else {float(k): v for k, v in spectra.items()}
    sh = {o: SHARES[o] for o in np.unique(orifice)} if shares == 'published' else None
    if sh is not None and len(sh) == 1:
        sh = {k: 1.0 for k in sh}
    wind = (0.0, -WINDC)
    wk = PC.make_model(SPAN, mass, U, wind, aircraft='AT-802A')[0] if wake else None
    r = spray_mixed(y, orifice, spectra, FLOW, shares=sh, n_drops=n, seed=seed, U=U, height_m=H, P_pa=I['pressure_kPa'] * 1e3,
                    deflection_deg=float(I['deflection_deg']), pass_length_m=LEN, wind=wind, T_a=273.15 + I['temp_C'], RH=I['RH_pct'] / 100.0,
                    wake=wk, solids=0.01, y_stop=-(SWATH + ST.max() + 60.0), **PC.flight_kwargs())
    band = (r['x'] >= BAND[0]) & (r['x'] < BAND[1])
    s, w, g = -r['y'][band] - SWATH, r['w_tracer'][band], r['group'][band]      # s: metres beyond the datum
    L = BAND[1] - BAND[0]
    half = np.where(ST <= 4, 0.5, 1.0)
    dep = [float(100 * w[np.abs(s - a) < h].sum() / (2 * h * L) / RATE) for a, h in zip(ST, half)]
    sprayed = RATE * SWATH * L
    edges = np.arange(-40.0, 62.0, 2.0)
    prof = {float(o): [float(100 * w[(g == o) & (s >= lo) & (s < lo + 2)].sum() / (2 * L) / RATE) for lo in edges[:-1]] for o in np.unique(g)}
    landed = 100 * w.sum() / sprayed
    return dict(station_pct=dep, to_61m_pct=float(100 * w[(s >= 0) & (s <= 61)].sum() / sprayed),
                before_datum_pct=float(100 * w[s < 0].sum() / sprayed), beyond_61m_or_aloft_pct=float(100 - 100 * w[s <= 61].sum() / sprayed),
                landed_pct=float(landed), profile_edges_m=edges.tolist(), profile_by_orifice=prof, shares=r['shares'],
                median_s_m=float(np.median(np.repeat(s, 1))) if len(s) else float('nan'))


def score(model, field):
    r = np.array(model) / np.array(field)
    return int(((r >= 0.5) & (r <= 2.0)).sum()), [round(float(v), 2) for v in r]


def shape(v):
    v = np.array(v)
    return float(v[ST >= 23].mean() / v[ST <= 8].mean())


def main():
    out = dict(plan='water_release/chap25_plan.json', model=PC.describe(), stations_m=ST.tolist())
    # A, B: no simulation needed
    _, orifice = layout(NNOZ, 0.75 * SPAN, [0.078, 0.078, 0.125])
    area = area_flow_shares(orifice)
    out['A_flow_shares'] = dict(from_orifice_area=area, published=SHARES, passed=bool(all(abs(area[o] - SHARES[o]) <= 0.03 for o in SHARES)))
    comp = composite(SPEC, SHARES)
    rel = {k: 1e6 * comp[k] / CR[k + '_um'] - 1 for k in ('Dv10', 'Dv50', 'Dv90')}
    out['B_composite'] = dict(model_um={k: 1e6 * comp[k] for k in ('Dv10', 'Dv50', 'Dv90')}, below_100um_pct=100 * comp['below_100um'], reported=CR,
                              relative_error=rel, fitted_Dv50_um={str(o): 1e6 * SPEC[o]['Dv50'] for o in SPEC},
                              measured_Dv50_um={str(o): G[o]['Dv50_um'] for o in G}, passed=bool(all(abs(v) <= 0.05 for v in rel.values())))
    jobs = dict(mixed=dict(), all_078=dict(pattern=(0.078,)), all_125=dict(pattern=(0.125,)),
                composite=dict(pattern=(0.125,), spectra={0.125: SPEC_COMP}),
                boom_65=dict(boom=0.65), boom_85=dict(boom=0.85), mass_6100=dict(mass=6100.0), no_wake=dict(wake=False), mixed_seed2=dict(seed=11))
    print(len(jobs), 'runs', flush=True)
    res = dict(zip(jobs, run_cases(one, list(jobs.values()), progress=lambda k, n: print(f'  {k}/{n}', flush=True))))
    out['runs'] = res
    field, ag = FIG5[:, 1], FIG5[:, 3]
    nC, rC = score(res['mixed']['station_pct'], field); nA, rA = score(ag, field)
    out['C_field'] = dict(field=field.tolist(), field_se=[None if np.isnan(v) else v for v in FIG5[:, 2]], agdisp=ag.tolist(), model=res['mixed']['station_pct'],
                          model_over_field=rC, model_within_factor_2=nC, agdisp_over_field=rA, agdisp_within_factor_2=nA, passed=bool(nC >= 6),
                          sensitivities={k: score(res[k]['station_pct'], field)[0] for k in ('boom_65', 'boom_85', 'mass_6100', 'no_wake', 'mixed_seed2')})
    sh = {k: shape(v) for k, v in dict(field=field, agdisp=ag, model=res['mixed']['station_pct'], no_wake=res['no_wake']['station_pct']).items()}
    out['D_shape'] = dict(far_over_near=sh, passed=bool(0.08 <= sh['model'] <= 0.31))
    json.dump(out, open(WR / 'chap25_results.json', 'w'), indent=1)

    print('\nA flow shares from orifice area', {k: round(v, 3) for k, v in area.items()}, 'published', SHARES, 'pass', out['A_flow_shares']['passed'])
    print('B composite', {k: round(v) for k, v in out['B_composite']['model_um'].items()}, 'reported', CR['Dv10_um'], CR['Dv50_um'], CR['Dv90_um'],
          'fitted Dv50', {k: round(v) for k, v in out['B_composite']['fitted_Dv50_um'].items()}, 'pass', out['B_composite']['passed'])
    print('C stations', ST.tolist())
    print('  field ', field.tolist()); print('  AGDISP', ag.tolist(), f'within x2: {nA}/9')
    for k in res:
        print(f"  {k:12s}", [round(v, 2) for v in res[k]['station_pct']], f"within x2: {score(res[k]['station_pct'], field)[0]}/9  to 61 m {res[k]['to_61m_pct']:.1f} %"
              f"  before datum {res[k]['before_datum_pct']:.1f} %  beyond/aloft {res[k]['beyond_61m_or_aloft_pct']:.2f} %")
    print('  pass', out['C_field']['passed']); print('D far/near', {k: round(v, 3) for k, v in sh.items()}, 'pass', out['D_shape']['passed'])

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    se = np.nan_to_num(FIG5[:, 2])
    ax[0].errorbar(ST, field, yerr=se, fmt='ko', capsize=3, label='field, mean of ten passes (Butts 2022)')
    ax[0].plot(ST, ag, 'k--', label="the paper's AGDISP 8.29 curve")
    ax[0].plot(ST, res['mixed']['station_pct'], 's-', color='#1f77b4', label='model, mixed boom as flown')
    ax[0].plot(ST, res['no_wake']['station_pct'], ':', color='0.5', label='model without wake (diagnostic)')
    ax[0].set_yscale('log'); ax[0].set_xlabel('distance beyond the datum (m)'); ax[0].set_ylabel('deposit, % of application rate')
    ax[0].set_title('field test', fontsize=10); ax[0].legend(fontsize=7); ax[0].grid(alpha=0.3, which='both')
    e = np.array(res['mixed']['profile_edges_m']); c = (e[:-1] + e[1:]) / 2
    for o, col in ((0.078, '#d62728'), (0.125, '#1f77b4')):
        ax[1].plot(c, res['mixed']['profile_by_orifice'][str(o)] if str(o) in res['mixed']['profile_by_orifice'] else res['mixed']['profile_by_orifice'][o],
                   color=col, label=f'orifice {o} ({100 * SHARES[o]:.0f} % of the flow)')
    ax[1].axvline(0, color='k', lw=0.8); ax[1].axvline(-SWATH, color='g', lw=0.8, ls=':')
    ax[1].set_xlabel('distance beyond the datum (m); flight line at -21.9 m'); ax[1].set_ylabel('deposit, % of application rate')
    ax[1].set_title('where each orifice size lands (mixed boom)', fontsize=10); ax[1].legend(fontsize=8); ax[1].grid(alpha=0.3)
    names = ['mixed', 'composite', 'all_078', 'all_125']; x = np.arange(4)
    ax[2].bar(x - 0.2, [res[k]['to_61m_pct'] for k in names], 0.4, color='#1f77b4', label='lands between the datum and 61 m')
    ax[2].bar(x + 0.2, [res[k]['beyond_61m_or_aloft_pct'] for k in names], 0.4, color='#d62728', label='beyond 61 m or still aloft')
    ax[2].set_xticks(x); ax[2].set_xticklabels(['mixed\n(as flown)', 'composite\nspectrum', 'all 0.078', 'all 0.125'])
    ax[2].set_ylabel('% of the sprayed amount'); ax[2].set_title('what if: same flow, different nozzles', fontsize=10); ax[2].legend(fontsize=8); ax[2].grid(alpha=0.3, axis='y')
    fig.suptitle('Chapter 25: mixed-nozzle boom on an Air Tractor 802A')
    fig.tight_layout(); fig.savefig(WR / 'chap25_mixed_boom.png', dpi=110)


if __name__ == '__main__':
    main()

"""
test_stoneville
    - chapter 24g: two Air Tractor 402B trials the model has not been
      compared with before (Huang & Thomson 2011, Stoneville, 2008 and 2009).
      Screening only; plan in water_release/chap24g_plan.json. The model is
      the one in water_release/physics_config.py.
      Writes water_release/chap24g_results.json and chap24g_stoneville.png.

    usage: python tools/test_stoneville.py
"""
import os, sys, json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, os.fspath(ROOT))
from water_release import physics_config as PC
from water_release.spray_boom import spray, rosin_rammler
from water_release.parallel import run_cases

WR = ROOT / 'water_release'
D = json.load(open(WR / 'agri' / 'huang2011_stoneville.json'))
SPAN, MASS, BOOM, NNOZ = 15.57, 3000.0, 0.75, 31
LEN, BAND = 100.0, (30.0, 70.0)


def one(U, height, rate_L_ha, swath, P_kPa, defl, dv10, dv90, cross, along, z_ref, temp_C, RH_pct, solids, stations, seed=1):
    """one pass on y = 0, downwind towards -y. Returns the deposit (m3 per m2 over the
    application rate) and the volume median diameter of what lands within 1 m of each station"""
    flow = rate_L_ha * 1e-7 * swath * U
    wind = (along, -cross)
    wake, abl = PC.make_model(SPAN, MASS, U, wind, aircraft='AT-402B', z_ref=z_ref, z0=0.03)
    r = spray(U=U, height_m=height, n_nozzles=NNOZ, span_m=BOOM * SPAN, P_pa=P_kPa * 1e3, deflection_deg=defl, pass_length_m=LEN,
              spectrum=rosin_rammler(dv10 * 1e-6, dv90 * 1e-6), wind=wind, T_a=273.15 + temp_C, RH=RH_pct / 100.0, n_drops=PC.N_DROPS,
              wake=wake, abl=abl, flow_m3s=flow, seed=seed, solids=solids, y_stop=-400.0, **PC.flight_kwargs())
    band = (r['x'] >= BAND[0]) & (r['x'] < BAND[1])
    y, w, d = r['y'][band], r['w_tracer'][band], r['d_land'][band]
    dep, vmd = [], []
    for s in stations:                                   # s: metres downwind of the centre line
        m = np.abs(-y - s) < 1.0
        dep.append(float(w[m].sum() / (2.0 * (BAND[1] - BAND[0])) / (rate_L_ha * 1e-7)))
        if m.sum() > 20:
            o = np.argsort(d[m]); c = np.cumsum(w[m][o])
            vmd.append(float(d[m][o][np.searchsorted(c, 0.5 * c[-1])] * 1e6))
        else:
            vmd.append(None)
    return dict(deposit=dep, vmd_um=vmd, fate=r['fate'])


def main():
    jobs, keys = [], []
    t9 = D['trial_2009']; st9 = np.array(t9['stations']['offset_from_edge_m']) + t9['swath_m'] / 2
    for U in (65.0, 60.0, 70.0):
        for run, h, wd, ws, T, RH in t9['runs']:
            keys.append(('2009', U, run))
            jobs.append(dict(U=U, height=h, rate_L_ha=t9['rate_L_ha'], swath=t9['swath_m'], P_kPa=207.0, defl=38.0, dv10=179.0, dv90=375.0,
                             cross=ws * np.cos(np.radians(wd + 45.0)), along=ws * np.cos(np.radians(wd - 45.0)), z_ref=2.0, temp_C=T, RH_pct=RH,
                             solids=0.011, stations=st9.tolist(), seed=run))
    t8 = D['trial_2008']; G = {(g[1], g[2]): g for g in t8['groups']}
    for row, rate, tip, ang, h, U, P, wd, ws, T, RH in t8['passes']:
        g = G[(tip, ang)]
        cross = ws * np.cos(np.radians(wd))              # north-south part of the wind; the flight line runs east-west
        keys.append(('2008', tip, ang, h))
        jobs.append(dict(U=U, height=h, rate_L_ha=rate, swath=t8['swath_m'], P_kPa=P, defl=float(ang), dv10=g[5], dv90=g[7], cross=abs(cross),
                         along=ws * np.sin(np.radians(wd)), z_ref=1.5, temp_C=T, RH_pct=RH, solids=0.0025,
                         stations=(np.array(t8['card_positions_m']) * np.sign(cross if cross else 1.0)).tolist(), seed=row))
    print(len(jobs), 'runs', flush=True)
    res = dict(zip(keys, run_cases(one, jobs, progress=lambda i, n: print(f'  {i}/{n}', flush=True) if i % 12 == 0 else None)))
    out = dict(plan='water_release/chap24g_plan.json', model=PC.describe())

    hi, lo = np.array(t9['stations']['highest']), np.array(t9['stations']['lowest'])
    o9 = {}
    for U in (65.0, 60.0, 70.0):
        dep = np.array([res[('2009', U, r[0])]['deposit'] for r in t9['runs']])
        mx, mn = dep.max(0), dep.min(0)
        c = hi[1:6].mean() / mx[1:6].mean()
        ratio = c * mx[6:] / hi[6:]
        o9[str(U)] = dict(model_max_scaled=(c * mx).tolist(), model_min_scaled=(c * mn).tolist(), model_over_measured_beyond_edge=ratio.tolist(),
                          within_factor_2_of_5=int(np.sum((ratio >= 0.5) & (ratio <= 2.0))), within_factor_2_last_4=int(np.sum((ratio[1:] >= 0.5) & (ratio[1:] <= 2.0))),
                          model_max_as_fraction_of_rate=mx.tolist(), landed_mean=float(np.mean([res[('2009', U, r[0])]['fate']['landed'] for r in t9['runs']])))
    b = o9['65.0']
    out['trial_2009'] = dict(offset_from_edge_m=t9['stations']['offset_from_edge_m'], measured_highest=hi.tolist(), measured_lowest=lo.tolist(), runs=o9,
                             pass_mark=dict(four_of_five=bool(b['within_factor_2_of_5'] >= 4), last_four=b['within_factor_2_last_4']))
    print('\n2009: highest marker beyond the edge, model / measured (stations at 4.6, 15.2, 22.4, 29.9, 44.2 m)')
    for U, e in o9.items():
        print(f"  {U} m/s  {np.round(e['model_over_measured_beyond_edge'], 2).tolist()}  within x2: {e['within_factor_2_of_5']}/5, last four {e['within_factor_2_last_4']}/4  landed {100 * e['landed_mean']:.0f} %")
    print('  pass:', out['trial_2009']['pass_mark'])

    o8 = []
    for g in t8['groups']:
        v = [x for h in (3.7, 4.9, 6.1) for x in res[('2008', g[1], g[2], h)]['vmd_um'] if x is not None]
        m = float(np.mean(v))
        o8.append(dict(tip=g[1], angle_deg=g[2], card_vmd=g[3], card_sd=g[4], released_dv50=g[6], model_vmd=m, within_one_sd=bool(abs(m - g[3]) <= g[4])))
    rk = lambda a: np.argsort(np.argsort(a))
    rho = float(np.corrcoef(rk([e['model_vmd'] for e in o8]), rk([e['card_vmd'] for e in o8]))[0, 1])
    n_in = int(sum(e['within_one_sd'] for e in o8))
    out['trial_2008'] = dict(groups=o8, within_one_sd=n_in, rank_correlation=rho, pass_mark=bool(n_in >= 7))
    print('\n2008: volume median diameter on the cards (um): tip, angle, cards +- sd, released, model')
    for e in o8:
        print(f"  {e['tip']} {e['angle_deg']:2d}  {e['card_vmd']} +- {e['card_sd']}   {e['released_dv50']}   {e['model_vmd']:.0f}   {'in' if e['within_one_sd'] else 'out'}")
    print(f"  within one sd: {n_in}/9   rank correlation {rho:.2f}   pass: {out['trial_2008']['pass_mark']}")
    json.dump(out, open(WR / 'chap24g_results.json', 'w'), indent=1)

    fig, axs = plt.subplots(1, 2, figsize=(14, 5))
    ax = axs[0]; x = np.array(t9['stations']['offset_from_edge_m'])
    ax.fill_between(x, lo, hi, color='k', alpha=.15, label='measured: lowest to highest marker, 15 runs')
    ax.plot(x, hi, 'ko-', ms=4)
    for U, col in (('65.0', 'tab:blue'), ('60.0', 'tab:cyan'), ('70.0', 'tab:purple')):
        ax.plot(x, o9[U]['model_max_scaled'], 's-', color=col, ms=4, label=f'model, highest of 15 runs, {U} m/s')
    ax.plot(x, b['model_min_scaled'], ':', color='tab:blue', label='model, lowest of 15 runs, 65 m/s')
    ax.axvspan(-18.28, 0, color='tab:green', alpha=.08); ax.set_yscale('log'); ax.set_ylim(0.02, 30)
    ax.set_xlabel('distance from the downwind edge of the swath (m)'); ax.set_ylabel('RbCl in rinse (ug/L); model scaled on stations 2-6')
    ax.legend(fontsize=8); ax.grid(alpha=.3, which='both'); ax.set_title('2009 height trial', fontsize=10)
    ax = axs[1]; k = np.arange(9)
    ax.errorbar(k, [e['card_vmd'] for e in o8], yerr=[e['card_sd'] for e in o8], fmt='ko', capsize=4, label='cards (mean and sd)')
    ax.plot(k, [e['released_dv50'] for e in o8], 'x', color='tab:gray', label='released (atomisation model)')
    ax.plot(k, [e['model_vmd'] for e in o8], 's', color='tab:blue', label='model, landing at the card positions')
    ax.set_xticks(k); ax.set_xticklabels([f"{e['tip']}\n{e['angle_deg']} deg" for e in o8], fontsize=8); ax.set_ylabel('volume median diameter (um)')
    ax.legend(fontsize=8); ax.grid(alpha=.3); ax.set_title('2008 nozzle trial', fontsize=10)
    fig.suptitle('Chapter 24g: Air Tractor 402B at Stoneville (Huang & Thomson 2011), screening')
    fig.tight_layout(); fig.savefig(WR / 'chap24g_stoneville.png', dpi=110)


if __name__ == '__main__':
    main()

"""
test_spray_field_b
    - chapter 24b: the spray-boom model, unchanged from 24a, against two more
      fixed-wing studies, following water_release/chap24b_plan.json:
        A. the Spray Drift Task Force aerial studies (stated results)
        B. Martin & Latheef (2024), Thrush 510G, treatment without vortex
           generators (shape of the ground deposit)
      Writes water_release/chap24b_results.json and chap24b_field.png.

    usage: python tools/test_spray_field_b.py [--quick]
"""
import os, sys, json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, os.fspath(ROOT))
from water_release.spray_boom import spray, rosin_rammler_points, rr_volume_below
from water_release.cloud_model import Wake
from water_release.parallel import run_cases
from water_release import physics_config as PC

LEGACY = '--legacy' in sys.argv      # the wake and impact handling of the first published runs

WR = ROOT / 'water_release'
A = json.load(open(WR / 'agri' / 'sdtf_aerial.json'))
B = json.load(open(WR / 'agri' / 'martin_latheef2024.json'))
N = 20000 if '--quick' in sys.argv else 200000
LEN, BAND = 100.0, (30.0, 70.0)
YE = np.arange(-420.0, 40.0001, 0.5)             # across-track bins; downwind is -y
YM = 0.5 * (YE[:-1] + YE[1:])


def one(U, height, span, mass, boom, n_noz, P_kPa, defl, flow, spec, wind, temp_C, RH_pct, solids, wake=True, seed=1, abl=None, gwake=None, wind_along=0.0, nozzle_y=None,
        n=None, dt=PC.DT, dt_late=PC.DT_LATE, impact_interp=None, tower_y=None):
    """one pass on y = 0; returns the landing density across track, 1/m of the applied tracer"""
    gwake = (not LEGACY) if gwake is None else gwake
    impact_interp = (PC.IMPACT_INTERP and not LEGACY) if impact_interp is None else impact_interp
    r = spray(U=U, height_m=height, n_nozzles=n_noz, span_m=boom * span, P_pa=P_kPa * 1e3, deflection_deg=defl,
              pass_length_m=LEN, spectrum=spec, wind=(wind_along, -wind), nozzle_y=nozzle_y, T_a=273.15 + temp_C, RH=RH_pct / 100.0, n_drops=N if n is None else n,
              wake=Wake(span, mass, U, ground_effect=gwake, crosswind=-wind if gwake else 0.0) if wake else None, flow_m3s=flow, seed=seed, solids=solids, dt=dt, dt_late=dt_late, y_stop=-400.0, abl=abl, impact_interp=impact_interp, crossing_y=tower_y)
    applied = flow / U * (BAND[1] - BAND[0])
    band = (r['x'] >= BAND[0]) & (r['x'] < BAND[1])
    h, _ = np.histogram(r['y'][band], YE, weights=r['w_tracer'][band])
    out = dict(f=(h / applied / 0.5).tolist(), landed=float(r['w_tracer'][band].sum() / applied), fate=r['fate'])
    if tower_y is not None:                      # airborne tracer passing a vertical line, per metre of height (24f)
        cr = r['crossing']; ok = (cr['x'] >= BAND[0]) & (cr['x'] < BAND[1])
        hz, _ = np.histogram(cr['z'][ok], np.arange(0.0, 30.5, 1.0), weights=r['w_start'][ok])
        out['tower'] = (hz / applied).tolist()
    return out


def at(f, y, half):
    """mean landing density in a band of half-width `half` centred on y"""
    m = (YM >= y - half) & (YM < y + half)
    return float(np.mean(f[m]))


# ---- study A
LANE = A['layout']['lane_separation_m']
EDGE_A = -LANE / 2


def block(f):
    """four passes 13.7 m apart, the first on the downwind side; deposit as a fraction of the application rate"""
    k = int(round(LANE / 0.5 * 1000)) / 1000
    out = np.zeros_like(f)
    for i in range(4):
        out += np.interp(YM - i * LANE, YM, f, left=0.0, right=0.0)
    return out * LANE


def a_job(treat, height=2.4, mass=1400.0, boom=0.68, wind=4.36, wake=True):
    t = A['treatments'][treat]
    spec = rosin_rammler_points(t['Dv50_um'] * 1e-6, 0.5, 141e-6, t['below_141_pct'] / 100)
    return dict(U=48.0, height=height, span=12.70, mass=mass, boom=boom, n_noz=40, P_kPa=t['pressure_kPa'],
                defl=0.0 if treat == 'coarse' else 45.0, flow=t['rate_L_ha'] * 1e-7 * LANE * 48.0, spec=spec,
                wind=wind, temp_C=24.7, RH_pct=57.3, solids=0.004, wake=wake)


def a_metrics(res):
    d = block(np.array(res['f']))
    off = float(np.sum(d[YM < EDGE_A]) * 0.5 / (4 * LANE))          # share of the four passes landing beyond the edge
    return dict(at_7m6=at(d, EDGE_A - 7.6, 1.5), at_23m=at(d, EDGE_A - 23.0, 1.5), at_76m=at(d, EDGE_A - 76.0, 3.0),
                landed_beyond_edge_pct=100 * off, never_landed_pct=100 * (1 - res['landed']))


# ---- study B
SW = B['swath_m']
STN = np.array(B['table3']['distance_m'], float)
HALF = np.where(np.isin(STN, [0, 1, 2]), 0.5, 1.0)


def b_job(q=2.70, mass=3500.0, boom=0.75, wind=2.44, wake=True):
    X = B['nozzles']['Dv50_um'] * 1e-6 / np.log(2.0) ** (1 / q)
    spec = dict(kind='rosin_rammler', X=float(X), q=float(q))
    return dict(U=B['speed_m_s'], height=B['boom_height_m'], span=14.48, mass=mass, boom=boom, n_noz=B['nozzles']['count'],
                P_kPa=B['nozzles']['pressure_kPa'], defl=B['nozzles']['deflection_deg'],
                flow=B['rate_L_ha'] * 1e-7 * SW * B['speed_m_s'], spec=spec, wind=wind,
                temp_C=B['weather']['temp_C'], RH_pct=B['weather']['RH_pct'], solids=0.0025, wake=wake)


def b_metrics(res):
    f = np.array(res['f'])
    p = np.array([at(f, -SW / 2 - s, h) for s, h in zip(STN, HALF)])
    meas = np.array(B['table3']['no_VG_mean'])
    pn, mn = p / p.mean(), meas / meas.mean()
    i0, i20, i50 = [int(np.where(STN == v)[0][0]) for v in (0, 20, 50)]
    return dict(profile_scaled=pn.tolist(), r=float(np.corrcoef(pn, mn)[0, 1]), peak_station_m=float(STN[np.argmax(p)]),
                ratio_20_0=float(p[i20] / p[i0]), ratio_50_0=float(p[i50] / p[i0]), landed_pct=100 * res['landed'])


def main():
    jobs, keys = [], []
    def add(k, j): keys.append(k); jobs.append(j)
    add(('A', 'base', 'control'), a_job('control')); add(('A', 'base', 'fine'), a_job('fine'))
    add(('A', 'base', 'coarse'), a_job('coarse')); add(('A', 'base', 'high'), a_job('control', height=6.7))
    add(('A', 'base', 'boom82'), a_job('control', boom=0.82))
    AV = dict(mass_1100=dict(mass=1100.0), mass_1700=dict(mass=1700.0), no_wake=dict(wake=False), wind_3p4=dict(wind=3.4), wind_5p4=dict(wind=5.4))
    for vn, kw in AV.items():
        add(('A', vn, 'control'), a_job('control', **kw)); add(('A', vn, 'fine'), a_job('fine', **kw))
        add(('A', vn, 'high'), a_job('control', height=6.7, **kw))
    BV = dict(base={}, q_2p06=dict(q=2.06), boom_065=dict(boom=0.65), boom_085=dict(boom=0.85), mass_3000=dict(mass=3000.0),
              mass_4000=dict(mass=4000.0), no_wake=dict(wake=False), wind_2p16=dict(wind=2.16), wind_2p74=dict(wind=2.74))
    for vn, kw in BV.items():
        add(('B', vn), b_job(**kw))
    print(len(jobs), 'runs of', N, 'drops', flush=True)
    res = dict(zip(keys, run_cases(one, jobs, progress=lambda i, n: print(f'  {i}/{n}', flush=True) if i % 4 == 0 else None)))

    def a_set(vn):
        m = {k: a_metrics(res[('A', vn, k)]) for k in ('control', 'fine', 'high') }
        return dict(control_at_23m_pct_of_rate=100 * m['control']['at_23m'], fine_over_control=m['fine']['at_23m'] / m['control']['at_23m'],
                    high_over_low=m['high']['at_23m'] / m['control']['at_23m'], detail=m)
    a = a_set('base')
    extra = {k: a_metrics(res[('A', 'base', k)]) for k in ('coarse', 'boom82')}
    c = a['detail']['control']
    st = A['stated_results']
    pa = dict(fine_over_control=bool(2.0 / 1.5 <= a['fine_over_control'] <= 2.0 * 1.5),
              high_over_low=bool(2.5 / 1.5 <= a['high_over_low'] <= 2.5 * 1.5),
              control_level=bool(3.75 <= a['control_at_23m_pct_of_rate'] <= 15.0))
    b = {vn: b_metrics(res[('B', vn)]) for vn in BV}
    pb = dict(correlation=bool(b['base']['r'] >= 0.8), ratio_20_0=bool(0.35 / 2 <= b['base']['ratio_20_0'] <= 0.35 * 2))
    spec_check = {k: dict(q=rosin_rammler_points(t['Dv50_um'] * 1e-6, 0.5, 141e-6, t['below_141_pct'] / 100)['q'],
                          below_105_model=100 * rr_volume_below(rosin_rammler_points(t['Dv50_um'] * 1e-6, 0.5, 141e-6, t['below_141_pct'] / 100), 105e-6),
                          below_105_stated=t['below_105_pct']) for k, t in A['treatments'].items()}
    out = dict(plan='water_release/chap24b_plan.json', n_simulated=N,
               study_A=dict(spectrum_check=spec_check, base=a, pass_mark=dict(**pa, passed=all(pa.values())),
                            control_near_over_23m=c['at_7m6'] / c['at_23m'], control_leaving_field_pct=dict(landed_beyond_edge=c['landed_beyond_edge_pct'], never_landed=c['never_landed_pct']),
                            coarse_over_control=extra['coarse']['at_23m'] / c['at_23m'], boom82_over_boom68=extra['boom82']['at_23m'] / c['at_23m'],
                            sensitivity={vn: {k: v for k, v in a_set(vn).items() if k != 'detail'} for vn in AV}),
               study_B=dict(stations_m=STN.tolist(), measured_scaled=(np.array(B['table3']['no_VG_mean']) / np.mean(B['table3']['no_VG_mean'])).tolist(),
                            measured_VG_scaled=(np.array(B['table3']['VG_mean']) / np.mean(B['table3']['VG_mean'])).tolist(),
                            runs=b, pass_mark=dict(**pb, passed=all(pb.values()))))
    json.dump(out, open(WR / ('chap24b_results.json' if LEGACY else 'chap24_baseline_b.json'), 'w'), indent=1)

    print('\nA. Spray Drift Task Force (deposit at the 23 m station)')
    print(f"  fine / control       : model {a['fine_over_control']:.2f}   stated 2.0   pass {pa['fine_over_control']}")
    print(f"  high / low release   : model {a['high_over_low']:.2f}   stated 2.5   pass {pa['high_over_low']}")
    print(f"  control, % of rate   : model {a['control_at_23m_pct_of_rate']:.1f}   stated 7.5   pass {pa['control_level']}")
    print(f"  also: 7.6 m / 23 m {out['study_A']['control_near_over_23m']:.2f} (about 3.5); leaving field: landed beyond edge {c['landed_beyond_edge_pct']:.1f} % + never landed {c['never_landed_pct']:.1f} % (stated 8);"
          f" coarse/control {out['study_A']['coarse_over_control']:.2f}; boom 82/68 {out['study_A']['boom82_over_boom68']:.2f}")
    print('  spectrum check (<105 um model / stated):', {k: (round(v['below_105_model'], 1), v['below_105_stated']) for k, v in spec_check.items()})
    for vn, v in out['study_A']['sensitivity'].items():
        print(f"    {vn:10s} fine/control {v['fine_over_control']:.2f}  high/low {v['high_over_low']:.2f}  control {v['control_at_23m_pct_of_rate']:.1f} %")
    print('B. Martin & Latheef (2024), no vortex generators')
    for vn, v in b.items():
        print(f"    {vn:10s} r {v['r']:.2f}  peak at {v['peak_station_m']:+.0f} m  20/0 {v['ratio_20_0']:.2f}  50/0 {v['ratio_50_0']:.3f}  landed {v['landed_pct']:.0f} %")
    print(f"  measured: peak at +5 m, 20/0 0.35, 50/0 0.043.  pass: r {pb['correlation']}, 20/0 {pb['ratio_20_0']}")

    fig, axs = plt.subplots(1, 3, figsize=(17, 5))
    ax = axs[0]
    labs = ['fine / control\n(drop size)', 'high / low\n(release height)', 'control deposit\n(% of rate / 7.5)']
    stated = [2.0, 2.5, 1.0]; mod = [a['fine_over_control'], a['high_over_low'], a['control_at_23m_pct_of_rate'] / 7.5]
    band = [1.5, 1.5, 2.0]
    xs = np.arange(3)
    ax.bar(xs - 0.18, stated, 0.36, color='k', alpha=.8, label='stated by the Task Force',
           yerr=[[s - s / f for s, f in zip(stated, band)], [s * f - s for s, f in zip(stated, band)]], capsize=5)
    ax.bar(xs + 0.18, mod, 0.36, color='tab:blue', alpha=.85, label='this model')
    sv = out['study_A']['sensitivity']
    for i, k in enumerate(('fine_over_control', 'high_over_low', 'control_at_23m_pct_of_rate')):
        v = [s[k] / (7.5 if i == 2 else 1.0) for s in sv.values()]
        ax.plot([i + 0.18] * len(v), v, 'o', color='navy', ms=4, label='sensitivity runs' if i == 0 else None)
    ax.set_xticks(xs); ax.set_xticklabels(labs); ax.set_ylabel('ratio'); ax.legend(fontsize=8); ax.grid(alpha=.3, axis='y')
    ax.set_title('A. Spray Drift Task Force: deposit 23 m beyond the field edge\n(whiskers: the pass band)', fontsize=10)
    ax = axs[1]
    f = block(np.array(res[('A', 'base', 'control')]['f']))
    for k, col, lab in (('control', 'tab:red', 'control (263 um)'), ('fine', 'tab:orange', 'fine (173 um)'), ('coarse', 'tab:green', 'coarse (340 um)'), ('high', 'tab:purple', 'control, released at 6.7 m')):
        d = block(np.array(res[('A', 'base', k)]['f']))
        s = EDGE_A - YM
        o = np.argsort(s); sm = np.convolve(d[o], np.ones(6) / 6, mode='same')
        ax.plot(s[o], np.maximum(100 * sm, 1e-3), color=col, label=lab)
    ax.axvline(23, color='k', ls=':'); ax.set_xlim(-60, 300); ax.set_yscale('log'); ax.set_ylim(1e-2, 300)
    ax.set_xlabel('distance beyond the downwind edge of the block (m)'); ax.set_ylabel('deposit (% of the application rate)'); ax.legend(fontsize=8); ax.grid(alpha=.3)
    ax.set_title('A. model deposit, four passes, 4.4 m/s crosswind', fontsize=10)
    ax = axs[2]
    ax.errorbar(STN, out['study_B']['measured_scaled'], yerr=np.array(B['table3']['no_VG_sd']) / np.mean(B['table3']['no_VG_mean']), fmt='ko-', capsize=3, label='measured (no vortex generators)')
    ax.plot(STN, b['base']['profile_scaled'], 's-', color='tab:blue', label=f"this model (r = {b['base']['r']:.2f})")
    for vn, v in b.items():
        if vn != 'base':
            ax.plot(STN, v['profile_scaled'], '-', color='tab:blue', alpha=.25, lw=1)
    ax.axvspan(-20, 0, color='tab:green', alpha=.08)
    ax.set_xlabel('distance from the downwind edge of the swath (m)'); ax.set_ylabel('deposit, scaled to its own mean'); ax.legend(fontsize=8); ax.grid(alpha=.3)
    ax.set_title('B. Thrush 510G (Martin & Latheef 2024): shape of the deposit\n(faint lines: sensitivity runs)', fontsize=10)
    fig.suptitle('Chapter 24b: the same model against two more fixed-wing studies')
    fig.tight_layout(); fig.savefig(WR / ('chap24b_field.png' if LEGACY else 'chap24_baseline_b.png'), dpi=110)


if __name__ == '__main__':
    main()

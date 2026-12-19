"""
test_rotary_patterns
    - chapter 28c: the fixed spray model against eight field passes with
      rotary atomizers (Zhang et al. 2015). Plan:
      water_release/chap28c_plan.json. Writes water_release/chap28c_results.json
      and chap28c_patterns.png.

    usage: python tools/test_rotary_patterns.py
"""
import os, sys, json, csv
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, os.fspath(ROOT))
from water_release import physics_config as PC
from water_release.spray_boom import spray, rosin_rammler
from water_release.parallel import run_cases

WR = ROOT / 'water_release'; Z = WR / 'agri' / 'zhang2015'
PLAN = json.load(open(WR / 'chap28c_plan.json'))
N, LEN, BAND = 80000, 100.0, (30.0, 70.0)
CACHE = Path(os.environ.get('CHAP28C_CACHE', WR / 'chap28c_runs'))      # one file per finished run: a restart loses nothing
SPEC = {'primary': (100.0, 320.0), 'fine': (65.0, 210.0), 'coarse': (150.0, 480.0)}
MASS = {'M-18B': 4200.0, 'Thrush 510G': 3500.0}
ANG = {'0': 0.0, '7.5': 7.5, '15': 15.0}
VARIANTS = [('primary', '7.5', 10), ('primary', '0', 10), ('primary', '15', 10), ('fine', '15', 10), ('fine', '7.5', 10), ('coarse', '7.5', 10), ('primary', '7.5', 8)]


def load():
    P = {r['pass_id']: r for r in csv.DictReader(open(Z / 'Zhang2015_passes.csv'))}
    S = {}
    for r in csv.DictReader(open(Z / 'Zhang2015_stations.csv')):
        S.setdefault(r['pass_id'], []).append((float(r['offset_m']), float(r['wsp_coverage_pct']), float(r['deposition_uL']) if r['deposition_uL'] else np.nan))
    return P, {k: np.array(v) for k, v in S.items()}


def atomizers(span, n):
    half = np.linspace(0.12, 0.78, n // 2) * span / 2
    return np.concatenate((-half[::-1], half))


def one(span, mass, U, height, wind_speed, angle_deg, spec, n_units, temp_C, rh, flow_L_min, seed=1, key=None):
    """one pass: drops landed in the middle of the pass, as (y, volume, volume/diameter). The crosswind carries towards +y."""
    f = CACHE / (key.replace('|', '_') + f'_{N}.json') if key else None
    if f is not None and f.exists():
        return json.load(open(f))
    head, cross = wind_speed * np.cos(np.radians(angle_deg)), wind_speed * np.sin(np.radians(angle_deg))
    wind = (-head, -cross)
    wake = PC.make_model(span, mass, U, wind)[0]
    r = spray(U=U, height_m=height, P_pa=1.0, deflection_deg=0.0, pass_length_m=LEN, wind=wind, T_a=273.15 + temp_C, RH=rh / 100.0, wake=wake, solids=0.03, y_stop=-300.0,
              nozzle_y=atomizers(span, n_units), span_m=0.78 * span, spectrum=rosin_rammler(spec[0] * 1e-6, spec[1] * 1e-6), flow_m3s=flow_L_min / 6e4, n_drops=N, seed=seed, **PC.flight_kwargs())
    m = (r['x_release'] >= BAND[0]) & (r['x_release'] <= BAND[1])
    edges = np.arange(-150.25, 150.3, 0.5)
    vol, _ = np.histogram(-r['y'][m], bins=edges, weights=r['w_tracer'][m])
    cov, _ = np.histogram(-r['y'][m], bins=edges, weights=r['w_tracer'][m] / r['d_land'][m].clip(5e-6))
    released = r['applied_m3'] * (BAND[1] - BAND[0]) / LEN
    out = dict(y=(0.5 * (edges[1:] + edges[:-1])).tolist(), volume=(vol / released).tolist(), coverage=(cov / cov.sum()).tolist() if cov.sum() > 0 else cov.tolist(),
                landed=float(vol.sum() / released))
    if f is not None:
        CACHE.mkdir(exist_ok=True); json.dump(out, open(f, 'w'))
    return out


def centroid(y, c):
    return float(np.sum(y * c) / np.sum(c))


def w80(y, c, step):
    """distance between the 10 % and 90 % points of the running total; each value stands for a cell `step` wide"""
    e = np.append(y - step / 2, y[-1] + step / 2); cum = np.concatenate(([0.0], np.cumsum(c))) / np.sum(c)
    return float(np.interp(0.9, cum, e) - np.interp(0.1, cum, e))


def at_stations(run, key, stations, shift=0.0):
    """the model's profile summed into 3 m cells centred on the stations, after moving it by `shift`"""
    y = np.array(run['y']) + shift; v = np.array(run[key])
    return np.array([v[(y >= s - 1.5) & (y < s + 1.5)].sum() for s in stations])


def half_peak_width(y, v):
    k = np.where(v >= 0.5 * v.max())[0]
    return float(y[k[-1]] - y[k[0]])


if __name__ == '__main__':
    P, S = load()
    jobs, keys = [], []
    for pid, p in P.items():
        for spec, ang, n in VARIANTS:
            keys.append(f'{pid}|{spec}|{ang}|{n}')
            jobs.append(dict(span=float(p['wingspan_m']), mass=MASS[p['aircraft']], U=float(p['speed_km_h']) / 3.6, height=float(p['flight_height_m']) - 0.6, wind_speed=float(p['weather_wind_m_s']),
                             angle_deg=ANG[ang], spec=SPEC[spec], n_units=n, temp_C=float(p['weather_temp_C']), rh=float(p['weather_rh_pct']), flow_L_min=float(p['flow_L_min']), key=keys[-1]))
    print(len(jobs), 'runs', flush=True)
    runs = dict(zip(keys, run_cases(one, jobs, progress=lambda k, n: print(f'  {k}/{n}', flush=True) if k % 4 == 0 else None)))
    CV = {}
    for r in csv.DictReader(open(Z / 'Zhang2015_deposition_CV.csv')):
        CV.setdefault(r['pass_id'], []).append(r)
    out = dict(plan=PLAN, model=PC.describe(), passes={}, runs=runs)
    for pid, p in P.items():
        st = S[pid]; y, cov, dep = st[:, 0], st[:, 1], st[:, 2]
        R = dict(aircraft=p['aircraft'], wind_m_s=float(p['weather_wind_m_s']), stations=y.tolist(), coverage=cov.tolist(), deposition=[None if np.isnan(d) else float(d) for d in dep],
                 measured=dict(centroid_m=centroid(y, cov), w80_m=w80(y, cov, 3.0)), model={})
        a, b = float(p['deposition_swath_start_m']), float(p['deposition_swath_end_m'])
        R['measured']['swath_interval_m'] = [a, b]; R['measured']['deposition_cv_pct'] = float(p['recomputed_deposition_cv_pct']); R['measured']['half_peak_width_paper_m'] = float(p['deposition_swath_width_m'])
        for spec, ang, n in VARIANTS:
            run = runs[f'{pid}|{spec}|{ang}|{n}']; yy = np.array(run['y']); cc = np.array(run['coverage'])
            c0 = centroid(yy, cc)
            free = at_stations(run, 'coverage', y)                                  # as simulated, at the stations
            shift = R['measured']['centroid_m'] - (centroid(y, free) if free.sum() > 0 else c0)
            al_c = at_stations(run, 'coverage', y, shift); al_v = at_stations(run, 'volume', y, shift)
            ins = (y >= a) & (y <= b); has = ~np.isnan(dep)
            M = dict(centroid_m=c0, w80_m=w80(yy, cc, 0.5), w80_at_stations_m=w80(y, al_c, 3.0) if al_c.sum() > 0 else None, landed_share=run['landed'],
                     shape_r=float(np.corrcoef(al_c, cov)[0, 1]), cv_volume_in_swath_pct=float(100 * al_v[ins].std(ddof=1) / al_v[ins].mean()),
                     deposition_r=float(np.corrcoef(al_v[has], dep[has])[0, 1]), half_peak_width_m=half_peak_width(y, al_v),
                     coverage_at_stations=(al_c / al_c.sum() * cov.sum()).tolist(), volume_at_stations=(al_v / al_v[has].sum() * np.nansum(dep)).tolist())
            R['model'][f'{spec}|{ang}|{n}'] = M
        out['passes'][pid] = R
    prim = {pid: R['model']['primary|7.5|10'] for pid, R in out['passes'].items()}; meas = {pid: R['measured'] for pid, R in out['passes'].items()}
    ids = list(P)
    s1 = [abs(prim[i]['w80_m'] / meas[i]['w80_m'] - 1) <= 0.30 for i in ids]
    ratio = lambda d, k: np.mean([d[i][k] for i in ids if i.startswith('T510G')]) / np.mean([d[i][k] for i in ids if i.startswith('M18B')])
    five = ['M18B_1', 'M18B_2', 'M18B_3', 'M18B_4', 'T510G_1']
    reach = {i: abs(out['passes'][i]['model']['fine|15|10']['centroid_m']) for i in five}
    s3 = [abs(meas[i]['centroid_m']) <= reach[i] for i in five]
    s5 = [0.5 <= prim[i]['cv_volume_in_swath_pct'] / meas[i]['deposition_cv_pct'] <= 2.0 for i in ids]
    out['summary'] = dict(S1_within_30pct=dict(zip(ids, map(bool, s1))), S2_ratio_measured=float(ratio(meas, 'w80_m')), S2_ratio_model=float(ratio(prim, 'w80_m')),
                          S3_reach_m=reach, S3_measured_shift_m={i: meas[i]['centroid_m'] for i in five}, S3_within_reach=dict(zip(five, map(bool, s3))),
                          S4_shape_r={i: prim[i]['shape_r'] for i in ids}, S4_median=float(np.median([prim[i]['shape_r'] for i in ids])),
                          S5_cv_model={i: prim[i]['cv_volume_in_swath_pct'] for i in ids}, S5_cv_measured={i: meas[i]['deposition_cv_pct'] for i in ids}, S5_within_factor_two=dict(zip(ids, map(bool, s5))))
    sm = out['summary']
    out['pass'] = dict(S1_width=bool(sum(s1) >= 6), S2_two_aircraft=bool(abs(sm['S2_ratio_model'] / sm['S2_ratio_measured'] - 1) <= 0.25), S3_displacement=bool(sum(s3) >= 4),
                       S4_shape=bool(sm['S4_median'] >= 0.6), S5_uniformity=bool(sum(s5) >= 5))
    json.dump(out, open(WR / 'chap28c_results.json', 'w'))
    for i in ids:
        print(i, 'wind', meas and out['passes'][i]['wind_m_s'], '| measured centroid %.1f W80 %.1f | primary centroid %.1f W80 %.1f r %.2f cv %.0f (meas %.0f) | W80 fine %.1f coarse %.1f eight %.1f | reach %s' % (
            meas[i]['centroid_m'], meas[i]['w80_m'], prim[i]['centroid_m'], prim[i]['w80_m'], prim[i]['shape_r'], prim[i]['cv_volume_in_swath_pct'], meas[i]['deposition_cv_pct'],
            out['passes'][i]['model']['fine|7.5|10']['w80_m'], out['passes'][i]['model']['coarse|7.5|10']['w80_m'], out['passes'][i]['model']['primary|7.5|8']['w80_m'],
            ('%.1f' % reach[i]) if i in reach else '-'))
    print('S2 ratio measured %.2f model %.2f   S4 median r %.2f' % (sm['S2_ratio_measured'], sm['S2_ratio_model'], sm['S4_median'])); print('pass', out['pass'])

    fig, ax = plt.subplots(2, 4, figsize=(19, 8.5))
    for a_, i in zip(ax.ravel(), ids):
        R = out['passes'][i]; y = np.array(R['stations'])
        a_.bar(y, R['coverage'], width=2.2, color='0.75', label='cards: coverage (%)')
        for key, col, lab in (('primary|7.5|10', 'tab:blue', 'model, median near 200 um'), ('fine|7.5|10', 'tab:green', 'fine, near 130 um'), ('coarse|7.5|10', 'tab:red', 'coarse, near 300 um')):
            a_.plot(y, R['model'][key]['coverage_at_stations'], 'o-', ms=3, lw=1.4 if key.startswith('primary') else 0.9, color=col, label=lab + ' (moved to the measured centre)')
        a_.axvline(R['measured']['centroid_m'], color='k', ls=':', lw=0.8); a_.axvline(R['model']['primary|7.5|10']['centroid_m'], color='tab:blue', ls=':', lw=0.8)
        a_.set_title(f"{i.replace('_', ' pass ')}: wind {R['wind_m_s']} m/s · W80 {R['measured']['w80_m']:.0f} m measured, {R['model']['primary|7.5|10']['w80_m']:.0f} m model · r {R['model']['primary|7.5|10']['shape_r']:.2f}", fontsize=9)
        a_.grid(alpha=.3); a_.set_xlabel('across the flight line (m)')
        if i == ids[0]: a_.legend(fontsize=6.5)
    fig.suptitle('Chapter 28c: card coverage across the flight line, eight passes with rotary atomizers (Zhang et al. 2015). Dotted: centre of the cards (black) and of the model as simulated (blue).', fontsize=11)
    fig.tight_layout(); fig.savefig(WR / 'chap28c_patterns.png', dpi=110)

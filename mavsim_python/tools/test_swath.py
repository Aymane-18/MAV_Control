"""
test_swath
    - chapter 26: the pattern test (water_release/swath.py) on the simulated
      aircraft, against two published summaries. Plan:
      water_release/chap26_plan.json. Writes water_release/chap26_results.json
      and chap26_swath.png.

    usage: python tools/test_swath.py
"""
import os, sys, json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, os.fspath(ROOT))
from water_release import physics_config as PC
from water_release import swath as SW
from water_release.spray_boom import spray, rosin_rammler
from water_release.mixed_boom import layout, spray_mixed
from water_release.parallel import run_cases

WR = ROOT / 'water_release'
D = json.load(open(WR / 'agri' / 'swath_calibration.json'))
B25 = json.load(open(WR / 'agri' / 'butts2022_at802a.json'))
N, LEN, BAND = 400000, 100.0, (30.0, 70.0)
MEDIUM, FINE, CP09 = (134.0, 499.0), (62.0, 237.0), (148.0, 656.0)
FLEET = {'Cessna AG-188': (1500.0, 50.0), 'Embraer Ipanema 202': (1550.0, 50.0), 'Embraer Ipanema 203': (1700.0, 52.0),
         'Air Tractor AT-402A': (3200.0, 62.0), 'Air Tractor AT-502B': (3600.0, 65.0)}
SPACINGS = np.arange(4.0, 60.01, 0.25)


def one(span, mass, U, boom=0.75, height=3.0, spec=MEDIUM, rate_L_ha=30.0, cross=0.0, head=2.0, temp_C=28.0, RH_pct=60.0,
        nozzles=40, mixed=False, seed=1, n=None, _reverse=False):
    """a pattern test: one pass along +x on y = 0, crosswind towards -y. Returns the pattern and what follows from it"""
    wind = (-head, -cross)
    flow = rate_L_ha * 1e-7 * (0.75 * span * 1.3) * U                 # nominal; the pattern is normalised, the amount does not matter
    wake = PC.make_model(span, mass, U, wind)[0]
    kw = dict(U=U, height_m=height, P_pa=276e3, deflection_deg=0.0, pass_length_m=LEN, wind=wind, T_a=273.15 + temp_C, RH=RH_pct / 100.0,
              wake=wake, solids=0.01, y_stop=-200.0, **PC.flight_kwargs())
    if mixed:
        G = {g['orifice']: g for g in B25['nozzle_groups']}
        yy, orifice = layout(60, boom * span, [0.078, 0.078, 0.125])
        r = spray_mixed(yy, orifice, {o: rosin_rammler(g['Dv10_um'] * 1e-6, g['Dv90_um'] * 1e-6) for o, g in G.items()}, flow,
                        shares={o: g['flow_share'] for o, g in G.items()}, n_drops=n or N, seed=seed, **kw)
    else:
        r = spray(n_nozzles=nozzles, span_m=boom * span, spectrum=rosin_rammler(spec[0] * 1e-6, spec[1] * 1e-6), flow_m3s=flow,
                  n_drops=n or N, seed=seed, **kw)
    y, dep = SW.pattern(r, 0.5, BAND)
    dep = dep / dep.sum() / 0.5 if dep.sum() > 0 else dep            # per metre, integral 1
    out = dict(y=y.tolist(), pattern=dep.tolist(), **SW.pattern_stats(y, dep))
    # the reversed pass in the same wind, on the ground (chapter 27b): seen from the aircraft the wind is
    # turned round, so simulate that and mirror it. Without crosswind the aircraft is symmetric and it is the mirror of dep.
    if cross != 0.0 and not _reverse:
        rev = SW.mirrored(y, np.array(one(span, mass, U, boom, height, spec, rate_L_ha, -cross, -head, temp_C, RH_pct, nozzles, mixed, seed + 100, n, _reverse=True)['pattern']))
    else:
        rev = SW.mirrored(y, dep)
    out['reverse_pattern'] = rev.tolist()
    for mode in ('racetrack', 'back_and_forth'):
        c = SW.cv_curve(y, dep, SPACINGS, mode, rev)
        out[mode] = dict(cv=c.tolist(), swath_cv15=float(SPACINGS[np.where(c <= 0.15)[0][-1]]) if (c <= 0.15).any() else 0.0,
                         swath_cv20=float(SPACINGS[np.where(c <= 0.20)[0][-1]]) if (c <= 0.20).any() else 0.0)
    return out


def check_A():
    y = np.arange(-60, 60, 0.05) + 0.025
    W = 20.0
    top = (np.abs(y) < W / 2).astype(float)
    tri = np.clip(1 - np.abs(y) / W, 0, None)
    s = 5.0
    gau = np.exp(-y ** 2 / (2 * s ** 2))
    L = np.array([10.0, 15.0, 20.0])
    g_num = np.array([SW.cv(y, gau, l) for l in L]); g_exact = np.sqrt(2) * np.exp(-2 * np.pi ** 2 * s ** 2 / L ** 2)
    one_sided = np.where((y > 0) & (y < W), y / W, 0.0)
    r = dict(top_hat_cv_at_W=SW.cv(y, top, W), triangle_cv_at_W=SW.cv(y, tri, W),
             gaussian_cv=g_num.tolist(), gaussian_exact=g_exact.tolist(),
             one_sided_racetrack=SW.cv(y, one_sided, W), one_sided_back_and_forth=SW.cv(y, one_sided, W, 'back_and_forth', SW.mirrored(y, one_sided)))
    r['passed'] = bool(r['top_hat_cv_at_W'] < 0.01 and r['triangle_cv_at_W'] < 0.01 and np.all(np.abs(g_num / g_exact - 1) < 0.02)
                       and abs(r['one_sided_racetrack'] - r['one_sided_back_and_forth']) > 0.05)
    return r


def main():
    out = dict(plan='water_release/chap26_plan.json', model=PC.describe(), spacings_m=SPACINGS.tolist())
    out['A_algorithm'] = check_A()
    print('A', {k: (np.round(v, 4).tolist() if isinstance(v, list) else round(v, 4) if isinstance(v, float) else v) for k, v in out['A_algorithm'].items()}, flush=True)
    jobs = {}
    for row in D['antuniassi2022']['aircraft']:
        name, span = row[0], row[1]
        m, U = FLEET[name]
        base = dict(span=span, mass=m, U=U)
        jobs[('B', name, 'base')] = base
        jobs[('B', name, 'boom_65')] = dict(base, boom=0.65)
        jobs[('B', name, 'boom_85')] = dict(base, boom=0.85)
        jobs[('B', name, 'height_4')] = dict(base, height=4.0)
        jobs[('B', name, 'fine')] = dict(base, spec=FINE, rate_L_ha=10.0)
        jobs[('B', name, 'cross_1')] = dict(base, cross=1.0)
    at = dict(span=18.06, mass=5100.0, U=64.7, spec=CP09, rate_L_ha=70.0, temp_C=10.0, RH_pct=71.0, nozzles=60)
    for b in (0.50, 0.60, 0.65, 0.75, 0.85):
        jobs[('W', 'boom', b)] = dict(at, boom=b)
    for h in (2.0, 4.6, 6.0):
        jobs[('W', 'height', h)] = dict(at, height=h)
    for c in (1.0, 2.0, 3.6):
        jobs[('W', 'cross', c)] = dict(at, cross=c, height=4.6)
    jobs[('W', 'mixed', 0)] = dict(at, height=4.6, mixed=True)
    jobs[('W', 'seed', 2)] = dict(at, seed=7)
    keys = list(jobs)
    print(len(keys), 'runs', flush=True)
    res = dict(zip(keys, run_cases(one, [jobs[k] for k in keys], progress=lambda k, n: print(f'  {k}/{n}', flush=True) if k % 5 == 0 else None)))
    out['runs'] = {'|'.join(str(v) for v in k): res[k] for k in keys}

    rows, n_ok = [], 0
    for row in D['antuniassi2022']['aircraft']:
        name, span, _, meas, meas_low = row
        r = {v: res[('B', name, v)]['racetrack']['swath_cv20'] for v in ('base', 'boom_65', 'boom_85', 'height_4', 'fine', 'cross_1')}
        ok = bool(abs(r['base'] / meas - 1) <= 0.25); n_ok += ok
        rows.append(dict(aircraft=name, span_m=span, survey_m=meas, survey_low_rate_m=meas_low, model_m=r['base'], model_over_span=r['base'] / span,
                         survey_over_span=meas / span, within_25pct=ok, sensitivities=r, width90_m=res[('B', name, 'base')]['width90_m']))
    rank = lambda v: np.argsort(np.argsort(v))
    rho = float(np.corrcoef(rank([r['survey_m'] for r in rows]), rank([r['model_m'] for r in rows]))[0, 1])
    out['B_survey'] = dict(rows=rows, within_25pct=n_ok, rank_correlation=rho, passed=bool(n_ok >= 4))
    ill = {int(p['boom_pct_wingspan']): p['effective_swath_ft'] * 0.3048 for p in D['illinois2019']['pairs']}
    m75, m50 = res[('W', 'boom', 0.75)]['racetrack'], res[('W', 'boom', 0.50)]['racetrack']
    ratio = m50['swath_cv15'] / m75['swath_cv15'] if m75['swath_cv15'] > 0 else float('nan')
    out['C_boom'] = dict(measured_m=ill, measured_ratio=ill[50] / ill[75], model_cv15_m={75: m75['swath_cv15'], 50: m50['swath_cv15']},
                         model_cv20_m={75: m75['swath_cv20'], 50: m50['swath_cv20']}, model_ratio=ratio,
                         passed=bool(0.50 <= ratio <= 0.78 and abs(m75['swath_cv15'] / ill[75] - 1) <= 0.25 and abs(m50['swath_cv15'] / ill[50] - 1) <= 0.25))
    wi = dict(boom={str(b): res[('W', 'boom', b)]['racetrack']['swath_cv15'] for b in (0.50, 0.60, 0.65, 0.75, 0.85)},
              height={str(h): res[('W', 'height', h)]['racetrack']['swath_cv15'] for h in (2.0, 4.6, 6.0)} | {'3.0': m75['swath_cv15']},
              crosswind={str(c): dict(racetrack=res[('W', 'cross', c)]['racetrack']['swath_cv15'], back_and_forth=res[('W', 'cross', c)]['back_and_forth']['swath_cv15'],
                                      centre_m=res[('W', 'cross', c)]['centre_m']) for c in (1.0, 2.0, 3.6)},
              mixed=dict(mixed=res[('W', 'mixed', 0)]['racetrack']['swath_cv15'], composite=res[('W', 'height', 4.6)]['racetrack']['swath_cv15']),
              second_seed=res[('W', 'seed', 2)]['racetrack']['swath_cv15'])
    out['what_if_at802a'] = wi
    json.dump(out, open(WR / 'chap26_results.json', 'w'), indent=1)

    print('B survey (effective swath at CV 20 %, m)')
    for r in rows:
        print(f"  {r['aircraft']:22s} span {r['span_m']:5.2f}  survey {r['survey_m']:5.1f}  model {r['model_m']:5.1f}  ({r['model_over_span']:.2f} x span, survey {r['survey_over_span']:.2f})"
              f"  within 25 %: {r['within_25pct']}   sens {r['sensitivities']}")
    print(f"  {n_ok}/5 within 25 %, rank correlation {rho:.2f}, pass {out['B_survey']['passed']}")
    print('C boom', out['C_boom'])
    print('what if', json.dumps(wi))

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    r75, r50 = res[('W', 'boom', 0.75)], res[('W', 'boom', 0.50)]
    ax[0].plot(r75['y'], r75['pattern'], label='boom 75 % of span'); ax[0].plot(r50['y'], r50['pattern'], label='boom 50 % of span')
    ax[0].set_xlim(-30, 30); ax[0].set_xlabel('across the track (m)'); ax[0].set_ylabel('share of the deposit per metre')
    ax[0].set_title('single-pass pattern, AT-802A, no crosswind', fontsize=10); ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3)
    ax[1].plot(SPACINGS, 100 * np.array(r75['racetrack']['cv']), label='boom 75 %'); ax[1].plot(SPACINGS, 100 * np.array(r50['racetrack']['cv']), label='boom 50 %')
    ax[1].axhline(15, color='k', ls='--', lw=0.8); ax[1].axhline(20, color='k', ls=':', lw=0.8)
    for b, colr in ((75, 'C0'), (50, 'C1')):
        ax[1].axvline(ill[b], color=colr, ls='--', lw=1)
    ax[1].set_ylim(0, 80); ax[1].set_xlim(4, 45); ax[1].set_xlabel('lane spacing (m)'); ax[1].set_ylabel('CV of the overlapped deposit (%)')
    ax[1].set_title('overlap; vertical dashes: swaths reported in Illinois', fontsize=10); ax[1].legend(fontsize=8); ax[1].grid(alpha=0.3)
    sp = [r['span_m'] for r in rows]
    ax[2].plot(sp, [r['survey_m'] for r in rows], 'ko', label='survey mean, all rates (Antuniassi 2022)')
    ax[2].plot(sp, [r['survey_low_rate_m'] for r in rows], 'k^', mfc='none', label='survey mean, up to 10 L/ha')
    ax[2].plot(sp, [r['model_m'] for r in rows], 's', color='#1f77b4', label='model, generic setup')
    for r in rows:
        v = [r['sensitivities'][k] for k in r['sensitivities']]
        ax[2].plot([r['span_m']] * 2, [min(v), max(v)], color='#1f77b4', lw=1)
    xs = np.array([10.5, 16.5]); ax[2].plot(xs, xs, color='0.6', lw=0.8); ax[2].text(16.0, 15.2, 'swath = span', fontsize=7, color='0.4', ha='right')
    ax[2].set_xlabel('wing span (m)'); ax[2].set_ylabel('effective swath at CV 20 % (m)')
    ax[2].set_title('five aircraft types; bars: model sensitivities', fontsize=10); ax[2].legend(fontsize=8); ax[2].grid(alpha=0.3)
    fig.suptitle('Chapter 26: pattern test on the simulated aircraft')
    fig.tight_layout(); fig.savefig(WR / 'chap26_swath.png', dpi=110)


if __name__ == '__main__':
    main()

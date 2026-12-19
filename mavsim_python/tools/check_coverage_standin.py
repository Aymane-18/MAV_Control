"""Chapter 28c, after the report: the eight primary cases with three ways of turning landed drops into card coverage
(original volume / landed diameter, as the chapter did; remaining liquid / landed diameter; plain volume), two seeds.
Exploratory: run after the results were known. usage: python tools/check_coverage_standin.py"""
import sys, json, numpy as np
sys.path.insert(0, '.'); sys.path.insert(0, 'tools')
import test_rotary_patterns as TR
from water_release import physics_config as PC
from water_release.spray_boom import spray, rosin_rammler
from water_release.parallel import run_cases
P, S = TR.load()

def one(pid, seed):
    p = P[pid]; span = float(p['wingspan_m']); U = float(p['speed_km_h']) / 3.6; W = float(p['weather_wind_m_s'])
    head, cross = W * np.cos(np.radians(7.5)), W * np.sin(np.radians(7.5)); wind = (-head, -cross)
    r = spray(U=U, height_m=float(p['flight_height_m']) - 0.6, P_pa=1.0, deflection_deg=0.0, pass_length_m=TR.LEN, wind=wind, T_a=273.15 + float(p['weather_temp_C']), RH=float(p['weather_rh_pct']) / 100.0,
              wake=PC.make_model(span, TR.MASS[p['aircraft']], U, wind)[0], solids=0.03, y_stop=-300.0, nozzle_y=TR.atomizers(span, 10), span_m=0.78 * span,
              spectrum=rosin_rammler(100e-6, 320e-6), flow_m3s=float(p['flow_L_min']) / 6e4, n_drops=80000, seed=seed, **PC.flight_kwargs())
    m = (r['x_release'] >= TR.BAND[0]) & (r['x_release'] <= TR.BAND[1]); e = np.arange(-150.25, 150.3, 0.5); y = 0.5 * (e[1:] + e[:-1])
    d = r['d_land'][m].clip(5e-6); out = {}
    for name, wt in (('tracer', r['w_tracer'][m] / d), ('remaining', r['w'][m] / d), ('volume', r['w_tracer'][m])):
        h, _ = np.histogram(-r['y'][m], bins=e, weights=wt); out[name] = dict(w80=TR.w80(y, h, 0.5), centroid=TR.centroid(y, h))
        st = S[pid]; ys, cov = st[:, 0], st[:, 1]
        at = np.array([h[(y >= s - 1.5) & (y < s + 1.5)].sum() for s in ys]); out[name]['r_unaligned'] = float(np.corrcoef(at, cov)[0, 1])
    out['shrink'] = float(np.average(r['w'][m] / r['w_tracer'][m].clip(1e-30), weights=r['w_tracer'][m])); out['meas'] = TR.w80(S[pid][:, 0], S[pid][:, 1], 3.0)
    return out

if __name__ == '__main__':
    jobs = [dict(pid=i, seed=s) for s in (1, 2) for i in P]
    res = run_cases(one, jobs)
    json.dump([dict(j, **r) for j, r in zip(jobs, res)], open('water_release/chap28c_standin_check.json', 'w'))
    for s in (1, 2):
        rr = [r for j, r in zip(jobs, res) if j['seed'] == s]
        for k in ('tracer', 'remaining', 'volume'):
            w = np.array([r[k]['w80'] for r in rr]); me = np.array([r['meas'] for r in rr])
            print('seed', s, k, 'W80', np.round(w, 1).tolist(), 'median %.1f' % np.median(w), 'within 30%%: %d/8' % np.sum(np.abs(w / me - 1) <= 0.3), 'r unaligned median %.3f' % np.median([r[k]['r_unaligned'] for r in rr]))
        print('  measured', np.round(me, 1).tolist(), 'median %.2f' % np.median(me), ' liquid left at landing (share of tracer volume):', np.round([r['shrink'] for r in rr], 2).tolist())

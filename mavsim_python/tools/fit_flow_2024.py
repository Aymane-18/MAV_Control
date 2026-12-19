"""Chapter 28b, development step: the flow model fitted to the 2024 AT-502B
log only. The 2018 log is not opened here. Writes
water_release/chap28b_development.json with the structure chosen and the
parameters to be frozen."""
import json, os, sys
import numpy as np
from scipy.optimize import minimize
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from water_release import flight_log as FL, flow_model as FM

A = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'water_release', 'agri', 'chap28')
REC = 'WPR24FA201_AT502B'
log = FL.read(os.path.join(A, f'flow_inputs_{REC}.csv'), os.path.join(A, f'flow_responses_{REC}.csv'))
WS = [w for w in FM.windows(log) if not FM.zero_interval(log, w)]
blk = FL.blocks(log['t'])
early = [w for w in WS if blk[w['first']] <= 2]
late = [w for w in WS if blk[w['first']] >= 3]

STRUCT = {            # which parameters are free
    'lag, point meter': (('gain', 'd_on', 'd_off', 'tau'), 'point'),
    'lag, mean meter': (('gain', 'd_on', 'd_off', 'tau'), 'mean'),
    'lag and start-up surge, point meter': (('gain', 'd_on', 'd_off', 'tau', 'A', 'tau_o'), 'point'),
    'lag and start-up surge, mean meter': (('gain', 'd_on', 'd_off', 'tau', 'A', 'tau_o'), 'mean'),
}
START = dict(gain=1.0, d_on=0.05, d_off=0.2, tau=0.05, A=0.0, tau_o=0.15)
LO = dict(gain=0.8, d_on=-0.2, d_off=-0.2, tau=0.0, A=0.0, tau_o=0.02)
HI = dict(gain=1.2, d_on=0.6, d_off=0.8, tau=0.6, A=1.5, tau_o=1.0)


def sse(p, ws):
    return sum(float(np.sum((FM.predict_window(log, w, p) - log['applied_L_min'][w['rows']]) ** 2)) for w in ws)


def fit(free, meter, ws):
    def full(x):
        p = dict(START, meter=meter)
        for k, v in zip(free, x):
            p[k] = float(np.clip(v, LO[k], HI[k]))
        return p
    best = None
    for A0 in ([0.0] if 'A' not in free else [0.2, 0.6]):
        for d0 in (0.0, 0.1):
            x0 = [dict(START, A=A0, d_on=d0)[k] for k in free]
            r = minimize(lambda x: sse(full(x), ws), x0, method='Nelder-Mead', options=dict(xatol=1e-3, fatol=1.0, maxiter=1500))
            if best is None or r.fun < best.fun:
                best = r
    return full(best.x)


out = dict(record=REC, n_windows=len(WS), split='blocks 1-2 to fit, blocks 3-4 to check', structures={})
for name, (free, meter) in STRUCT.items():
    p = fit(free, meter, early)
    out['structures'][name] = dict(fitted_on_early=p, rms_early_pct=FM.score(log, p, ws=early)['rms_pct'], rms_late_pct=FM.score(log, p, ws=late)['rms_pct'])
    print(name, {k: round(v, 3) for k, v in p.items() if k != 'meter'}, 'early %.2f late %.2f' % (out['structures'][name]['rms_early_pct'], out['structures'][name]['rms_late_pct']), flush=True)
chosen = min(out['structures'], key=lambda k: out['structures'][k]['rms_late_pct'])
free, meter = STRUCT[chosen]
p = fit(free, meter, WS)
out['chosen'] = chosen
out['frozen'] = p
out['score_2024'] = {k: v for k, v in FM.score(log, p).items()}
out['baselines_2024'] = {'instant': FM.score(log, FM.INSTANT), 'chapter_27_lag': FM.score(log, FM.CH27)}
out['with_zero_intervals_2024'] = FM.score(log, p, include_zero=True)
out['blank_states_carried_2024'] = FM.score(log, p, carry=True)
json.dump(out, open(os.path.join(A, '..', '..', 'chap28b_development.json'), 'w'), indent=1)
print('chosen', chosen, p)
for k in ('score_2024',):
    print({a: round(b, 2) for a, b in out[k].items() if not isinstance(b, list)})

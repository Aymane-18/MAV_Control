"""
closed_loop_validation
    - chapter 19 (closed loop): the model flown by the rebuilt INAV autopilot against the
      real flights it never saw, over long horizons and whole laps
"""
import numpy as np
from flight_data.closed_loop import simulate
from flight_data.identification import segments, simulate as open_loop, outputs, wrap
from flight_data.validation import hold_prediction

HORIZONS = (5.0, 10.0, 30.0, 60.0)
QUANTITIES = dict(position='m', altitude='m', speed='m/s', roll='deg', pitch='deg', heading='deg')


def _errors(Ys, Yr, dt):
    out = {q: [] for q in QUANTITIES}
    for h in HORIZONS:
        j = int(round(h / dt))
        e = Ys[j] - Yr[j]
        e[3:6] = wrap(e[3:6])
        out['position'].append(np.hypot(e[9], e[10]))
        out['altitude'].append(np.abs(e[11]))
        out['speed'].append(np.abs(np.hypot(Ys[j, 6], Ys[j, 7]) - np.hypot(Yr[j, 6], Yr[j, 7])))
        out['roll'].append(np.degrees(np.abs(e[3])))
        out['pitch'].append(np.degrees(np.abs(e[4])))
        out['heading'].append(np.degrees(np.abs(e[5])))
    return out


def horizon_errors(recs, coeffs, spacing=20.0, length=60.0):
    res = {name: {q: [[] for _ in HORIZONS] for q in QUANTITIES} for name in ('hold', 'open loop', 'closed loop')}
    n = 0
    for rec in recs:
        starts = np.arange(rec.t0 + 5.0, rec.t1 - length, spacing)
        tt, Ys, Yr, logs, idx = simulate(rec, coeffs, starts, length)
        dt = tt[1] - tt[0]
        seg = segments([rec], length=length, starts=rec.streams['telemetry'].t[idx])
        Yol = outputs(open_loop(coeffs, seg))
        Yh = hold_prediction(seg)
        n += len(idx)
        for name, Y, Yref in (('closed loop', Ys, Yr), ('open loop', Yol, seg['Y']), ('hold', Yh, seg['Y'])):
            e = _errors(Y, Yref, dt)
            for q in QUANTITIES:
                for i in range(len(HORIZONS)):
                    res[name][q][i].append(e[q][i])
    return {name: {q: [np.concatenate(v) for v in r[q]] for q in QUANTITIES} for name, r in res.items()}, n


def full_lap(rec, coeffs):
    """fly the whole lap from its first second; compare with the real lap"""
    s = rec.streams['telemetry']
    length = rec.t1 - rec.t0 - 2.0
    tt, Ys, Yr, logs, idx = simulate(rec, coeffs, [rec.t0 + 1.0], length)
    ps, pr = Ys[:, 9:12, 0], Yr[:, 9:12, 0]
    # how far the simulated track is from the real one (nearest point, horizontal)
    step = 10
    near = [int(np.argmin(np.hypot(pr[:, 0] - p[0], pr[:, 1] - p[1]))) for p in ps[::step]]
    d = np.array([np.hypot(pr[j, 0] - p[0], pr[j, 1] - p[1]) for j, p in zip(near, ps[::step])])
    dh_place = np.array([p[2] - pr[j, 2] for j, p in zip(near, ps[::step])])   # altitude at the same place
    wp_sim = np.array([l['wp'][0] for l in logs])
    wp_rec = s['waypoint'][idx[0]: idx[0] + len(tt)]
    sw_sim = tt[np.nonzero(np.diff(wp_sim))[0] + 1]
    sw_rec = tt[np.nonzero(np.diff(wp_rec))[0] + 1]
    k = min(len(sw_sim), len(sw_rec))
    return dict(track_distance_median=float(np.median(d)), track_distance_p90=float(np.percentile(d, 90)),
                track_distance_max=float(d.max()), altitude_rms=float(np.sqrt(np.mean((ps[:, 2] - pr[:, 2]) ** 2))),
                altitude_same_place_rms=float(np.sqrt(np.mean(dh_place ** 2))),
                speed_bias=float(np.mean(np.hypot(Ys[:, 6, 0], Ys[:, 7, 0])) - np.mean(np.hypot(Yr[:, 6, 0], Yr[:, 7, 0]))),
                waypoints_sim=len(sw_sim), waypoints_real=len(sw_rec),
                timing_error_last=float(sw_sim[k - 1] - sw_rec[k - 1]) if k else np.nan,
                timing_errors=(sw_sim[:k] - sw_rec[:k]).tolist(), duration=float(length),
                sim=Ys[:, :, 0], real=Yr[:, :, 0], t=tt)

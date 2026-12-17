"""
drift_ground_pattern
    - chapter 22e: drift and drop height on top of the frozen chapter 22d model,
      following water_release/chap22e_drift_plan.json. Data:
      water_release/gum_study_drops.json (tools/extract_gum_study.py).

    usage:
      python tools/drift_ground_pattern.py --fit     fit m0, m1, kappa on the fit drops; writes chap22e_model.json
      python tools/drift_ground_pattern.py --test    the one test on the test drops (after the fit is committed)
"""
import sys, json
from pathlib import Path
import numpy as np
from scipy.special import ndtr
from scipy.optimize import least_squares, minimize_scalar

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'tools'))
import joint_ground_pattern as J
from water_release.ground_pattern import KN, Q_REF, U_REF

WR = ROOT / 'water_release'
M22D = json.load(open(WR / 'chap22d_model.json'))['chosen']
P, SIG, LY = M22D['params'], M22D['sigma'], M22D['Ly']
TABLE = J.exceed_table(SIG)
logerr = lambda p, m: np.log((p + 10.0) / (m + 10.0))


def recovered(d, m0, m1):
    return np.exp(-(m0 + m1 * d['wind_mph']) * d['height_ft'] / 100.0)


def length(c, d, f=1.0, kappa=0.0, nx=400):
    """expected total length (ft) at or above c for one drop: 22d cloud and patchiness,
    landed volume f V, across-track width widened by drift"""
    U = d['speed_kn'] * KN; q = d['flow_gps']; h = d['height_ft']; V = f * d['volume_gal']
    sw0 = max(P['a'] + P['b'] * h, 1.0) * (q / Q_REF) ** P['beta'] * (U / U_REF) ** P['gamma']
    w_cross = d['wind_mph'] * abs(np.sin(np.radians(d['wind_dir_deg'])))
    sw = np.hypot(sw0, kappa * w_cross * h / 100.0)
    sx = P['k'] * sw0                                   # drift widens across track only
    ell = U * V / q
    x = np.linspace(-6 * sx, ell + 6 * sx, nx); dx = x[1] - x[0]
    Pc = 100.0 * (q / U) / (np.sqrt(2 * np.pi) * sw) * (ndtr(x / sx) - ndtr((x - ell) / sx))
    r = c / np.maximum(Pc, 1e-9)
    m = np.full_like(r, np.clip(sw / LY, J.M_GRID[0], J.M_GRID[-1]))
    return float(J.p_exceed(TABLE, r, m).sum() * dx)


def rows(drops):
    out = []
    for d in drops:
        for c, L in d['line_length_ft'].items():
            if c != 'source':
                out.append((d, float(c), float(L)))
    return out


def main():
    data = json.load(open(WR / 'gum_study_drops.json'))['drops']
    fit = [d for d in data if d['set'] == 'fit']
    if '--fit' in sys.argv:
        rec = np.array([d['recovered_pct'] / 100.0 for d in fit])
        r = least_squares(lambda z: np.array([recovered(d, *z) for d in fit]) - rec, [0.2, 0.0], bounds=([0, 0], [5, 5]))
        m0, m1 = r.x
        R = rows(fit)
        meas = np.array([L for *_, L in R])
        def loss(kappa):
            p = np.array([length(c, d, recovered(d, m0, m1), kappa) for d, c, _ in R])
            return float(np.mean(logerr(p, meas) ** 2))
        k = minimize_scalar(loss, bounds=(0.0, 30.0), method='bounded', options=dict(xatol=1e-3))
        base = np.array([length(c, d) for d, c, _ in R])
        out = dict(plan='water_release/chap22e_drift_plan.json', base='chap22d_model.json (frozen)',
                   m0=float(m0), m1=float(m1), kappa=float(k.x),
                   fit=dict(n_drops=len(fit), n_rows=len(R), recovery_rms_points=float(100 * np.sqrt(np.mean(r.fun ** 2))),
                            msle_22e=float(k.fun), msle_22d=float(np.mean(logerr(base, meas) ** 2)), msle_recovery_only=loss(0.0)))
        json.dump(out, open(WR / 'chap22e_model.json', 'w'), indent=1)
        print(json.dumps(out, indent=1))
    elif '--test' in sys.argv:
        mdl = json.load(open(WR / 'chap22e_model.json'))
        test = [d for d in data if d['set'] == 'test']
        seen = [d for d in data if d['set'].startswith('seen')]
        res = {}
        for name, ds in (('test', test), ('drop 190 (seen, reported apart)', seen)):
            R = rows(ds)
            meas = np.array([L for *_, L in R])
            p22d = np.array([length(c, d) for d, c, _ in R])
            p22e = np.array([length(c, d, recovered(d, mdl['m0'], mdl['m1']), mdl['kappa']) for d, c, _ in R])
            sc = {}
            for k, p in (('22d', p22d), ('22e', p22e)):
                e = np.abs(logerr(p, meas))
                sc[k] = dict(rms_log=float(np.sqrt(np.mean(e ** 2))), within2=float(np.mean(e < np.log(2))))
            recs = [dict(drop=d['drop'], measured=d['recovered_pct'], predicted=float(100 * recovered(d, mdl['m0'], mdl['m1']))) for d in ds]
            res[name] = dict(scores=sc, recovery=recs,
                             rows=[dict(drop=d['drop'], height=d['height_ft'], wind=d['wind_mph'], dir=d['wind_dir_deg'], coverage=c, measured=L,
                                        pred_22d=float(a), pred_22e=float(b)) for (d, c, L), a, b in zip(R, p22d, p22e)])
        t = res['test']
        n_ok = sum(abs(r['measured'] - r['predicted']) <= 15 for r in t['recovery'])
        t['success'] = bool(t['scores']['22e']['rms_log'] < t['scores']['22d']['rms_log'] and n_ok >= 4)
        t['recovery_within_15'] = n_ok
        json.dump(res, open(WR / 'chap22e_test.json', 'w'), indent=1)
        for name, r in res.items():
            print(name, r['scores'], [(x['drop'], x['measured'], round(x['predicted'])) for x in r['recovery']])
        print('recovery within 15 points:', n_ok, 'of', len(t['recovery']), ' success:', t['success'])


if __name__ == '__main__':
    main()

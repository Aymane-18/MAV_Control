"""
drift_ground_pattern
    - chapter 22e: drift and drop height on top of the frozen chapter 22d model,
      following water_release/chap22e_drift_plan.json. Data:
      water_release/gum_study_drops.json (tools/extract_gum_study.py).

    usage:
      python tools/drift_ground_pattern.py --fit     fit m0, m1, kappa on the fit drops; writes chap22e_model.json
      python tools/drift_ground_pattern.py --test    the one test on the test drops (after the fit is committed)
      python tools/drift_ground_pattern.py --report  append the chapter 22e section to chap22_report.md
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
    elif '--report' in sys.argv:
        report()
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



def report():
    mdl = json.load(open(WR / 'chap22e_model.json'))
    res = json.load(open(WR / 'chap22e_test.json'))
    t = res['test']; sn = res['drop 190 (seen, reported apart)']
    L = ['', '## Chapter 22e: drift and drop height', '',
         'Plan: water_release/chap22e_drift_plan.json (commit 46b02ac; amendment f473f1c). Data: the per-drop appendix of the 2017 '
         'Gum-Thickener Study (tools/extract_gum_study.py -> gum_study_drops.json): a CDF S-2T, each drop with its measured flow, '
         'volume, speed, height, wind speed and direction, the share of the liquid recovered on the grid, and line lengths at '
         'every coverage level. Fit: 18 low-viscosity drops (water at dial 2, unthickened retardant at both dials). Test: the '
         'water drops at dial setting 4 (about twice the flow), read only after the fit was committed (a1152d6). Drop 190, one of them, was '
         'shown on screen while the appendix layout was inspected; it was taken out of the test beforehand and is reported apart.', '',
         'Added to the frozen chapter 22d model: the landed volume f V with f = exp(-(m0 + m1 w) h / 100), and an across-track '
         'drift spread kappa w_cross h / 100 added in quadrature to the cloud width.', '',
         f"Fitted: m0 = {mdl['m0']:.3f}, m1 = {mdl['m1']:.4f} per mph (about {100 * (1 - np.exp(-mdl['m0'])):.0f} % lost per 100 ft "
         f"of height in still air), kappa = {mdl['kappa']:.2f} (a few feet of extra width: drift spread is negligible against a "
         f"60-90 ft cloud). Recovery fit error {mdl['fit']['recovery_rms_points']:.0f} points RMS; line-length mean squared log "
         f"error on the fit drops {mdl['fit']['msle_22d']:.2f} (22d) -> {mdl['fit']['msle_22e']:.2f}.", '',
         '| test (5 water drops, 17 rows at 0.5-10 gal/100 sq ft) | RMS log error | within a factor of 2 |', '|---|---|---|',
         f"| chapter 22d (no losses) | {t['scores']['22d']['rms_log']:.2f} | {100 * t['scores']['22d']['within2']:.0f} % |",
         f"| chapter 22e (losses and drift) | {t['scores']['22e']['rms_log']:.2f} | {100 * t['scores']['22e']['within2']:.0f} % |", '',
         '| drop | recovered, measured | predicted |', '|---|---|---|']
    L += [f"| {r['drop']} | {r['measured']:.0f} % | {r['predicted']:.0f} % |" for r in t['recovery']]
    L += ['', f"Pre-registered success needed a lower line-length error and the recovery within 15 points for at least 4 of 5 drops. "
          f"The line-length error falls, but the recovery is within 15 points for only {t['recovery_within_15']} of 5: "
          f"**the test fails on its second criterion.** Recovery varies from drop to drop (37 % to 77 % here) far more than height "
          'and wind explain.', '',
          '| drop | height (ft) | wind (mph, deg off nose) | coverage | measured (ft) | 22d | 22e |', '|---|---|---|---|---|---|---|']
    L += [f"| {r['drop']} | {r['height']:.0f} | {r['wind']:.0f}, {r['dir']:.0f} | {r['coverage']:g} | {r['measured']:.0f} | {r['pred_22d']:.0f} | {r['pred_22e']:.0f} |"
          for r in t['rows'] if r['coverage'] <= 3]
    L += ['', 'What the rows show: taking the lost share off the whole load fixes the long 0.5 and 1 gal/100 sq ft lines but cuts the '
          '2-3 gal/100 sq ft lines by up to a factor of 3 (drop 183 at 2: 398 ft measured, 116 predicted, 375 without losses). '
          'Drop 101 lost 63 % of its water and still laid a long dense line. The missing liquid is not a uniform share of the '
          'cloud: it is mostly fine spray from the thin edges, which the grid misses or which drifts off, while the dense core '
          'lands. A loss that thins the fringe rather than the whole pattern is the next form to try; it needs a fresh test set.', '',
          f"Drop 190 (seen, not in the test): RMS log error 22d {sn['scores']['22d']['rms_log']:.2f}, 22e {sn['scores']['22e']['rms_log']:.2f}; "
          f"recovery {sn['recovery'][0]['measured']:.0f} % measured, {sn['recovery'][0]['predicted']:.0f} % predicted.", '']
    open(WR / 'chap22_report.md', 'a').write('\n'.join(L) + '\n')


if __name__ == '__main__':
    main()

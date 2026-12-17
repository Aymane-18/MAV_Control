"""
fringe_ground_pattern
    - chapter 22f: where does the liquid that never reaches the grid come from?
      Compares, by cross-validation on the 24 low-viscosity drops of the
      Gum-Thickener Study, a loss taken evenly off the whole load (22e) with a
      thin layer lost off every part of the pattern (fringe loss), following
      water_release/chap22f_fringe_plan.json. Writes chap22f_cv.json and appends
      to chap22_report.md.

    usage: python tools/fringe_ground_pattern.py
"""
import sys, json
from pathlib import Path
import numpy as np
from scipy.special import ndtr
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'tools'))
import drift_ground_pattern as D
from water_release.ground_pattern import KN, Q_REF, U_REF

WR = ROOT / 'water_release'
P, SIG = D.P, D.SIG
logerr = D.logerr


def field(d, nx=300, ny=121):
    """centre-line coverage profile and across-track shape of the 22d cloud for drop d"""
    U = d['speed_kn'] * KN; q = d['flow_gps']; h = d['height_ft']; V = d['volume_gal']
    sw = max(P['a'] + P['b'] * h, 1.0) * (q / Q_REF) ** P['beta'] * (U / U_REF) ** P['gamma']
    sx = P['k'] * sw; ell = U * V / q
    x = np.linspace(-6 * sx, ell + 6 * sx, nx); y = np.linspace(-5 * sw, 5 * sw, ny)
    Pc = 100.0 * (q / U) / (np.sqrt(2 * np.pi) * sw) * (ndtr(x / sx) - ndtr((x - ell) / sx))
    return Pc[:, None] * np.exp(-0.5 * (y[None, :] / sw) ** 2)


FIELDS = {}


def layer(d, z):
    return (z[0] + z[1] * d['wind_mph']) * d['height_ft'] / 100.0


def recovered(form, d, z):
    if form == 'uniform':
        return float(D.recovered(d, *z))
    L = layer(d, z)
    if L <= 0:
        return 1.0
    c = FIELDS.setdefault(d['drop'], field(d))
    cc = np.maximum(c, 1e-12)
    d1 = (np.log(cc / L) + 0.5 * SIG ** 2) / SIG; d2 = d1 - SIG      # E[max(c Z - L, 0)], Z lognormal, mean 1
    return float((cc * ndtr(d1) - L * ndtr(d2)).sum() / cc.sum())


def length(form, c, d, z):
    if form == 'uniform':
        return D.length(c, d, D.recovered(d, *z), 0.0)
    return D.length(c + layer(d, z), d, 1.0, 0.0)


def fit(form, drops):
    rec = np.array([x['recovered_pct'] / 100.0 for x in drops])
    r = least_squares(lambda z: np.array([recovered(form, x, z) for x in drops]) - rec, [0.2, 0.01], bounds=([0, 0], [20, 5]))
    return r.x


def rows(d):
    return [(float(c), float(L)) for c, L in d['line_length_ft'].items() if c != 'source']


def evaluate(form, train, held):
    z = fit(form, train)
    out = []
    for d in held:
        rp = recovered(form, d, z)
        for c, L in rows(d):
            out.append(dict(drop=d['drop'], chemical=d['chemical'], level=c, meas=L, pred=length(form, c, d, z),
                            rec_meas=d['recovered_pct'], rec_pred=100 * rp))
    return out, z


def scores(res):
    m = np.array([r['meas'] for r in res]); p = np.array([r['pred'] for r in res]); lv = np.array([r['level'] for r in res])
    e = logerr(p, m)
    recs = {r['drop']: (r['rec_meas'], r['rec_pred']) for r in res}
    re_ = np.array([a - b for a, b in recs.values()])
    return dict(rms_log=float(np.sqrt(np.mean(e ** 2))), rms_log_ge2=float(np.sqrt(np.mean(e[lv >= 2] ** 2))),
                rms_log_le1=float(np.sqrt(np.mean(e[lv <= 1] ** 2))), recovery_rms_pts=float(np.sqrt(np.mean(re_ ** 2))), n_rows=len(res))


def main():
    data = json.load(open(WR / 'gum_study_drops.json'))['drops']
    low = [d for d in data if d['chemical'].lower() == 'water' or d['chemical'].lower().startswith('unthick')]
    print('drops', len(low))
    res = {}
    for form in ('uniform', 'fringe'):
        loo = []
        for i, d in enumerate(low):
            r, _ = evaluate(form, low[:i] + low[i + 1:], [d]); loo += r
        mat = []
        for a, b in (('water', 'unthick'), ('unthick', 'water')):
            tr = [d for d in low if d['chemical'].lower().startswith(a)]; te = [d for d in low if d['chemical'].lower().startswith(b)]
            r, _ = evaluate(form, tr, te); mat += r
        _, zall = evaluate(form, low, low[:1])
        res[form] = dict(leave_one_out=scores(loo), by_material=scores(mat), params_all=[float(v) for v in zall], loo_rows=loo)
        print(form, 'LOO', res[form]['leave_one_out'], '\n   by material', res[form]['by_material'], '\n   params', zall, flush=True)
    u, f = res['uniform']['leave_one_out'], res['fringe']['leave_one_out']
    prefer = 'fringe' if (f['rms_log'] < u['rms_log'] and f['recovery_rms_pts'] <= u['recovery_rms_pts'] + 2) else 'uniform'
    res['preferred'] = prefer
    # where the errors sit: log bias by level band, against the model with no loss
    nol = [dict(level=c, meas=Lm, pred=length('fringe', c, d, [0.0, 0.0])) for d in low for c, Lm in rows(d)]
    def band(rs, lo, hi):
        e = np.array([logerr(r['pred'], r['meas']) for r in rs if lo <= r['level'] <= hi])
        return dict(rms=float(np.sqrt(np.mean(e ** 2))), bias=float(np.mean(e)))
    res['bands'] = {nm: {b: band(rs, lo, hi) for b, (lo, hi) in (('<=1', (0, 1)), ('2-4', (2, 4)), ('>=5', (5, 99)))}
                    for nm, rs in (('no loss', nol), ('uniform (one out)', res['uniform']['loo_rows']), ('fringe (one out)', res['fringe']['loo_rows']))}
    json.dump(res, open(WR / 'chap22f_cv.json', 'w'), indent=1)
    print('preferred', prefer)
    d0, d1 = res['fringe']['params_all']
    L = ['', '## Chapter 22f: where the lost liquid comes from (cross-validation, not a clean test)', '',
         'Plan: water_release/chap22f_fringe_plan.json (commit f12fd48). Every low-viscosity drop of the Gum-Thickener Study has '
         'now been seen, and no other public source gives the recovered share per drop, so this compares two forms by '
         'cross-validation on those 24 drops; it is not a test. Both forms have two parameters fitted on the recovered shares '
         'only, so the line lengths are predictions for both.', '',
         '- uniform (22e): the landed pattern is the whole pattern scaled by f = exp(-(m0 + m1 w) h / 100)',
         '- fringe: a layer L = (d0 + d1 w) h / 100 gal/100 sq ft is lost off every point of the pattern; thin fringes vanish, '
         'the dense core keeps most of its liquid', '',
         '| form | held out | RMS log error, all levels | levels <= 1 | levels >= 2 | recovered share, RMS (points) |',
         '|---|---|---|---|---|---|']
    for form in ('uniform', 'fringe'):
        for k, nm in (('leave_one_out', 'one drop at a time'), ('by_material', 'water <-> unthickened')):
            s = res[form][k]
            L.append(f"| {form} | {nm} | {s['rms_log']:.2f} | {s['rms_log_le1']:.2f} | {s['rms_log_ge2']:.2f} | {s['recovery_rms_pts']:.1f} |")
    L += ['', f"Fitted on all 24 drops: fringe layer d0 = {d0:.3f}, d1 = {d1:.4f} per mph (gal/100 sq ft per 100 ft of fall); "
          f"uniform m0 = {res['uniform']['params_all'][0]:.3f}, m1 = {res['uniform']['params_all'][1]:.4f}.", '',
          f"By the rule set beforehand the **{prefer}** form is preferred. "
          + ('Taking the loss from the thin fringe rather than the whole load keeps the dense lines that the uniform form cut, '
             'as the 22e test rows suggested. ' if prefer == 'fringe' else
             'The fringe form does not do better on these drops. ')
          + '', '',
          '| model | <= 1 gal/100 sq ft: RMS log, bias | 2-4: RMS log, bias | >= 5: RMS log, bias |', '|---|---|---|---|']
    L += [f"| {nm} | " + ' | '.join(f"{v['rms']:.2f}, {v['bias']:+.2f}" for v in b.values()) + ' |' for nm, b in res['bands'].items()]
    L += ['', 'Where the errors sit (bias > 0: too long). With no loss at all the model is slightly too long on the thin lines and '
          'about twice too long on the 2-4 gal/100 sq ft lines. The uniform form scores better overall only because shrinking '
          'the whole load also shrinks that over-prediction, while it makes the thin lines too short. The fringe form gets the '
          'thin lines right and leaves the dense-line error where it was. So the 22e reading was only half right: the lost '
          'liquid does behave like fringe spray, but the dense-line error comes from the cloud itself, which is too peaky for '
          'these S-2T drops (its core was fitted to longest-line table values from many aircraft). The next step would be the '
          'cloud core, not the loss; ' + 'either way the result rests on drops already looked at; it needs a clean test on new drops with the recovered share '
          'recorded, and none is public.', '']
    open(WR / 'chap22_report.md', 'a').write('\n'.join(L) + '\n')


if __name__ == '__main__':
    main()

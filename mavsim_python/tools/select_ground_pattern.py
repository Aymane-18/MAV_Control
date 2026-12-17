"""
select_ground_pattern
    - chapter 22 (improved model): compare candidate model forms by
      leave-one-tanker-out cross-validation on the 44 known rows, then fit the
      chosen form on all of them and freeze it (water_release/chap22b_model.json)

    usage: python tools/select_ground_pattern.py
"""
import os, sys, json
from pathlib import Path
sys.path.insert(0, os.fspath(Path(__file__).parents[1]))
import numpy as np
from scipy.optimize import minimize
from water_release.ground_pattern import predict_row_fast, rows_of, predict_row

here = Path(__file__).parents[1] / 'water_release'
data = json.load(open(here / 'airtanker_drop_tests.json'))
names = list(data['aircraft'])
logerr = lambda p, m: np.log((p + 10.0) / (m + 10.0))

# parameters in an unconstrained space: name -> (to model value, start)
SPACE = {
    'a': (lambda z: 1 + np.exp(z), np.log(15.0)),
    'b': (lambda z: np.exp(z), np.log(0.1)),
    'beta': (lambda z: z, 0.0),
    'gamma': (lambda z: z, 0.0),
    'k': (lambda z: np.exp(z), 0.0),
    'f': (lambda z: 1 / (1 + np.exp(-z)), 0.0),
    'r': (lambda z: 1 / (1 + np.exp(-z)), -1.0),
}
FORMS = {
    'original (Gaussian)': ['a', 'b', 'beta', 'k'],
    '+ airspeed': ['a', 'b', 'beta', 'gamma', 'k'],
    '+ dense core': ['a', 'b', 'beta', 'k', 'f', 'r'],
    '+ core and airspeed': ['a', 'b', 'beta', 'gamma', 'k', 'f', 'r'],
}


def unpack(z, free):
    return {nm: SPACE[nm][0](zi) for nm, zi in zip(free, z)}


def fit(rows, free, starts=3, seed=0):
    rng = np.random.default_rng(seed)
    cost = lambda z: sum(logerr(predict_row_fast(ac, row, unpack(z, free)), L) ** 2 for _, ac, row, _, L in rows)
    best = None
    for s in range(starts):
        z0 = np.array([SPACE[nm][1] for nm in free]) + (rng.normal(0, 0.5, len(free)) if s else 0)
        res = minimize(cost, z0, method='Nelder-Mead', options=dict(maxiter=3000, xatol=1e-4, fatol=1e-5))
        if best is None or res.fun < best.fun:
            best = res
    return unpack(best.x, free), best.fun


def scores(rows, p=None, W=None):
    pred = np.array([predict_row_fast(ac, row, p) if p is not None else predict_row(ac, row, W=W) for _, ac, row, _, _ in rows])
    meas = np.array([L for *_, L in rows], float)
    nz = meas > 0
    e = np.abs(logerr(pred[nz], meas[nz]))
    return dict(median_rel=float(np.median(np.abs(pred[nz] - meas[nz]) / meas[nz])), within2=float(np.mean(e < np.log(2))),
                zero_ok=float(np.mean(pred[~nz] < 10)) if (~nz).any() else None, rms_log=float(np.sqrt(np.mean(e ** 2)))), pred


def cross_validate(form):
    free = FORMS[form]
    preds, meas = [], []
    for held in names:
        train = rows_of(data, [n for n in names if n != held]); test = rows_of(data, [held])
        p, _ = fit(train, free, starts=2)
        for _, ac, row, _, L in test:
            preds.append(predict_row_fast(ac, row, p)); meas.append(L)
        print(f'  {form}: fold without {held} done', flush=True)
    preds, meas = np.array(preds), np.array(meas, float); nz = meas > 0
    e = np.abs(logerr(preds[nz], meas[nz]))
    return dict(params=len(free), within2=float(np.mean(e < np.log(2))), median_rel=float(np.median(np.abs(preds[nz] - meas[nz]) / meas[nz])),
                rms_log=float(np.sqrt(np.mean(e ** 2))), zero_ok=float(np.mean(preds[~nz] < 10)))


if __name__ == '__main__' and len(sys.argv) > 2 and sys.argv[1] == '--form':
    form = list(FORMS)[int(sys.argv[2])]
    res = cross_validate(form)
    json.dump({form: res}, open(here / f'_cv_{sys.argv[2]}.json', 'w'))
    print(form, res, flush=True)
    sys.exit(0)

if __name__ == '__main__' and len(sys.argv) > 1 and sys.argv[1] == '--finish':
    out = {}
    for i in range(len(FORMS)):
        out.update(json.load(open(here / f'_cv_{i}.json')))
    from scipy.optimize import minimize_scalar
    preds, meas = [], []
    for held in names:
        train = rows_of(data, [n for n in names if n != held]); test = rows_of(data, [held])
        W = minimize_scalar(lambda W: sum(logerr(predict_row(ac, row, W=W), L) ** 2 for _, ac, row, _, L in train), bounds=(5, 400), method='bounded').x
        preds += [predict_row(ac, row, W=W) for _, ac, row, _, _ in test]; meas += [L for *_, L in test]
    preds, meas = np.array(preds), np.array(meas, float); nz = meas > 0; e = np.abs(logerr(preds[nz], meas[nz]))
    out['uniform strip'] = dict(params=1, within2=float(np.mean(e < np.log(2))), median_rel=float(np.median(np.abs(preds[nz] - meas[nz]) / meas[nz])),
                                rms_log=float(np.sqrt(np.mean(e ** 2))), zero_ok=float(np.mean(preds[~nz] < 10)))
    for f_, r_ in out.items():
        print(f"{f_:24s} {r_['params']} params | leave-one-tanker-out: within x2 {100 * r_['within2']:.0f} %, median rel {100 * r_['median_rel']:.0f} %, rms log {r_['rms_log']:.2f}, zero rows {100 * r_['zero_ok']:.0f} %")
    best = min(FORMS, key=lambda f: out[f]['rms_log'])
    p, c = fit(rows_of(data, names), FORMS[best], starts=4)
    json.dump(dict(chosen=best, rule='lowest leave-one-tanker-out RMS log error', params=p, cross_validation=out,
                   fitted_on='all 44 known rows (water_release/airtanker_drop_tests.json)'), open(here / 'chap22b_model.json', 'w'), indent=1)
    print('chosen:', best, {k: round(v, 4) for k, v in p.items()})
    sys.exit(0)

if __name__ == '__main__':
    out = {}
    for form, free in FORMS.items():
        preds, meas, zero = [], [], []
        for held in names:
            train = rows_of(data, [n for n in names if n != held]); test = rows_of(data, [held])
            p, _ = fit(train, free)
            for _, ac, row, _, L in test:
                preds.append(predict_row_fast(ac, row, p)); meas.append(L)
        preds, meas = np.array(preds), np.array(meas, float); nz = meas > 0
        e = np.abs(logerr(preds[nz], meas[nz]))
        out[form] = dict(params=len(free), within2=float(np.mean(e < np.log(2))), median_rel=float(np.median(np.abs(preds[nz] - meas[nz]) / meas[nz])),
                         rms_log=float(np.sqrt(np.mean(e ** 2))), zero_ok=float(np.mean(preds[~nz] < 10)))
        print(f"{form:24s} {len(free)} params | leave-one-tanker-out: within x2 {100 * out[form]['within2']:.0f} %, median rel {100 * out[form]['median_rel']:.0f} %, "
              f"rms log {out[form]['rms_log']:.2f}, zero rows {100 * out[form]['zero_ok']:.0f} %", flush=True)
    # baseline in cross-validation too
    from scipy.optimize import minimize_scalar
    preds, meas = [], []
    for held in names:
        train = rows_of(data, [n for n in names if n != held]); test = rows_of(data, [held])
        W = minimize_scalar(lambda W: sum(logerr(predict_row(ac, row, W=W), L) ** 2 for _, ac, row, _, L in train), bounds=(5, 400), method='bounded').x
        preds += [predict_row(ac, row, W=W) for _, ac, row, _, _ in test]; meas += [L for *_, L in test]
    preds, meas = np.array(preds), np.array(meas, float); nz = meas > 0; e = np.abs(logerr(preds[nz], meas[nz]))
    out['uniform strip'] = dict(params=1, within2=float(np.mean(e < np.log(2))), median_rel=float(np.median(np.abs(preds[nz] - meas[nz]) / meas[nz])),
                                rms_log=float(np.sqrt(np.mean(e ** 2))), zero_ok=float(np.mean(preds[~nz] < 10)))
    print(f"{'uniform strip':24s} 1 params | leave-one-tanker-out: within x2 {100 * out['uniform strip']['within2']:.0f} %, median rel {100 * out['uniform strip']['median_rel']:.0f} %, "
          f"rms log {out['uniform strip']['rms_log']:.2f}")
    best = min(FORMS, key=lambda f: out[f]['rms_log'])
    p, c = fit(rows_of(data, names), FORMS[best], starts=6)
    json.dump(dict(chosen=best, rule='lowest leave-one-tanker-out RMS log error', params=p, cross_validation=out,
                   fitted_on='all 44 known rows (water_release/airtanker_drop_tests.json)'), open(here / 'chap22b_model.json', 'w'), indent=1)
    print('chosen:', best, {k: round(v, 4) for k, v in p.items()})

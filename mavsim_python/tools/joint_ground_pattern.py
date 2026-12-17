"""
joint_ground_pattern
    - chapter 22d: fit the cloud width (chapter 22b form) and the patchiness
      (chapter 22c) together, following water_release/chap22d_joint_plan.json.

    usage:
      python tools/joint_ground_pattern.py --maps        map loss on the (sigma, Lx, Ly) grid
      python tools/joint_ground_pattern.py --pair i      fit the cloud for pair i (run in parallel)
      python tools/joint_ground_pattern.py --finish      pick the best pair, write chap22d_model.json
"""
import sys, json
from pathlib import Path
import numpy as np
from scipy.special import ndtr
from scipy.optimize import minimize
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'tools'))
from water_release.ground_pattern import rows_of, _grid, KN, Q_REF, U_REF
import patchiness_chap22 as PC

WR = ROOT / 'water_release'
PLAN = json.load(open(WR / 'chap22d_joint_plan.json'))
TEST = set(PLAN['test_set']['reports'])
SIGMAS = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2]
LYS = [4.0, 8.0]
PAIRS = [(s, ly) for s in SIGMAS for ly in LYS if not (s == 0 and ly == 8.0)]
P22 = json.load(open(WR / 'chap22b_model.json'))['params']


# ------------------------------------------------ exceedance table
M_GRID = np.logspace(-1, 2, 31)              # sigma_w / Ly


def exceed_table(sigma, n=3000, seed=5):
    """for each m in M_GRID, sorted samples of max_y G(y) exp(sigma xi - sigma^2/2), G(y) = exp(-y^2/2/sw^2)"""
    rng = np.random.default_rng(seed)
    out = []
    for m in M_GRID:
        if sigma == 0:
            out.append(np.ones(n)); continue
        dy = 0.25                            # in units of Ly
        y = np.arange(-4 * m - 3, 4 * m + 3 + dy, dy)
        w = rng.standard_normal((n, len(y) + 40))
        g = ndi.gaussian_filter1d(w, 1 / dy / np.sqrt(2), axis=1, mode='wrap')[:, 20:-20]
        g /= g.std()
        G = np.exp(-0.5 * (y / m) ** 2)
        out.append(np.sort((G[None, :] * np.exp(sigma * g - 0.5 * sigma ** 2)).max(axis=1)))
    return np.array(out)


def p_exceed(table, r, m):
    """P(max >= r) for arrays r, m (same shape)"""
    lm = np.interp(np.log(m), np.log(M_GRID), np.arange(len(M_GRID)))
    i0 = np.clip(np.floor(lm).astype(int), 0, len(M_GRID) - 2); f = lm - i0
    n = table.shape[1]
    def surv(i):
        k = np.empty_like(r)
        for j in np.unique(i):
            s = i == j
            k[s] = np.searchsorted(table[j], r[s], side='left')
        return 1.0 - k / n
    return (1 - f) * surv(i0) + f * surv(i0 + 1)


def expected_T(c, U, V, q, h, p, sigma, Ly, table, nx=300):
    """expected total length (ft) at or above c, arrays U, V, q, h"""
    U, V, q, h = (np.ravel(v).astype(float) for v in np.broadcast_arrays(U, V, q, h))
    sw = np.maximum(p['a'] + p['b'] * h, 1.0) * (q / Q_REF) ** p['beta'] * (U / U_REF) ** p['gamma']
    sx = p['k'] * sw
    ell = U * V / q
    u = np.linspace(0, 1, nx)[None, :]
    x = -6 * sx[:, None] + u * (ell + 12 * sx)[:, None]
    dx = (ell + 12 * sx) / (nx - 1)
    P = 100.0 * (q / U)[:, None] / (np.sqrt(2 * np.pi) * sw[:, None]) * (ndtr(x / sx[:, None]) - ndtr((x - ell[:, None]) / sx[:, None]))
    if sigma == 0:
        return ((P >= c).sum(axis=1) * dx)
    r = c / np.maximum(P, 1e-9)
    m = np.broadcast_to((sw / Ly)[:, None], r.shape)
    pe = p_exceed(table, r.ravel(), np.clip(m.ravel(), M_GRID[0], M_GRID[-1])).reshape(r.shape)
    return (pe.sum(axis=1) * dx)


def conditions(ac, row, n=3):
    r = dict(zip(ac['columns'], row))
    q = r.get('flow_gps', ac.get('flow_gps'))
    if r.get('height_ft') is not None:
        hs = _grid(r['height_ft'])
    elif isinstance(ac['height_ft'], list):
        hs = _grid(ac['height_ft'], n)
    else:
        hs = _grid(ac['height_range_ft'], n)
    Us = _grid(r['airspeed_kn'] if r.get('airspeed_kn') is not None else ac['airspeed_kn'], n) * KN
    Vs = _grid(ac['volume_gal'], 3); qs = _grid(q, 3)
    U, V, Hh, Q = np.meshgrid(Us, Vs, hs, qs, indexing='ij')
    return r['coverage'], U, V, Q, Hh


def predict(rows, p, sigma, Ly, table):
    return np.array([float(expected_T(c, U, V, Q, Hh, p, sigma, Ly, table).max()) for c, U, V, Q, Hh in rows])


def table_rows():
    out, meas = [], []
    for fn in ('airtanker_drop_tests.json', 'airtanker_drop_tests_unseen.json'):
        data = json.load(open(WR / fn))
        for _, ac, row, _, L in rows_of(data, list(data['aircraft'])):
            out.append(conditions(ac, row)); meas.append(L)
    return out, np.array(meas, float)


logerr = lambda p, m: np.log((p + 10.0) / (m + 10.0))
NAMES = ['a', 'b', 'beta', 'gamma', 'k']
TO = lambda z: dict(a=1 + np.exp(z[0]), b=np.exp(z[1]), beta=z[2], gamma=z[3], k=np.exp(z[4]))
FROM = lambda p: np.array([np.log(p['a'] - 1), np.log(p['b']), p['beta'], p['gamma'], np.log(p['k'])])


def fit_maps():
    maps, _ = PC.load_maps()
    maps = [m for m in maps if m['report'] not in TEST]
    for m in maps:
        m['obs'] = PC.profile_stats(m['depth']); m['env'] = PC.envelope(m['depth'])
    return maps


def main():
    if '--maps' in sys.argv:
        maps = fit_maps()
        print('fit maps', len(maps), sorted(set(m['report'] for m in maps)))
        g = PC.PLAN['models']['grid_search']
        res = []
        for s in g['sigma']:
            for Lx in g['Lx_ft']:
                for Ly in g['Ly_ft']:
                    if s == 0 and (Lx, Ly) != (g['Lx_ft'][0], g['Ly_ft'][0]):
                        continue
                    loss, _ = PC.evaluate(maps, s, Lx, Ly, 10, 1)
                    res.append(dict(sigma=s, Lx=Lx, Ly=Ly, loss=loss)); print(res[-1], flush=True)
        json.dump(dict(n_maps=len(maps), reports=sorted(set(m['report'] for m in maps)), grid=res), open(WR / '_22d_maps.json', 'w'))
    elif '--pair' in sys.argv:
        i = int(sys.argv[sys.argv.index('--pair') + 1])
        sigma, Ly = PAIRS[i]
        mg = json.load(open(WR / '_22d_maps.json'))['grid']
        cand = [g for g in mg if g['sigma'] == sigma and (sigma == 0 or g['Ly'] == Ly)]
        best_map = min(cand, key=lambda g: g['loss'])
        rows, meas = table_rows()
        table = exceed_table(sigma)
        f = lambda z: float(np.mean(logerr(predict(rows, TO(z), sigma, Ly, table), meas) ** 2))
        z0 = FROM(P22)
        r = minimize(f, z0, method='Nelder-Mead', options=dict(maxiter=350, xatol=1e-3, fatol=1e-4))
        out = dict(sigma=sigma, Ly=Ly, Lx=best_map['Lx'], map_loss=best_map['loss'], table_msle=float(r.fun),
                   objective=float(r.fun) + best_map['loss'], params=TO(r.x), start_msle=f(z0), nfev=int(r.nfev))
        json.dump(out, open(WR / f'_22d_pair{i}.json', 'w'), indent=1); print(out)
    elif '--finish' in sys.argv:
        res = [json.load(open(WR / f'_22d_pair{i}.json')) for i in range(len(PAIRS))]
        best = min(res, key=lambda r: r['objective'])
        mg = json.load(open(WR / '_22d_maps.json'))
        json.dump(dict(plan='water_release/chap22d_joint_plan.json', chosen=best, all_pairs=res,
                       fit_maps=dict(n=mg['n_maps'], reports=mg['reports'])), open(WR / 'chap22d_model.json', 'w'), indent=1)
        for r in sorted(res, key=lambda r: r['objective']):
            print(f"sigma {r['sigma']:.1f} Ly {r['Ly']:.0f} Lx {r['Lx']:4d}  table msle {r['table_msle']:.3f}  map {r['map_loss']:.3f}  total {r['objective']:.3f}")
        print('chosen', best)


if __name__ == '__main__':
    main()

"""
patchiness_chap22
    - chapter 22c: is a single drop's ground pattern one smooth cloud, or a
      cloud broken into patches? Measured on the digitised report maps
      (water_release/drop_patterns.json), fitted on some reports, tested on
      others, following water_release/chap22c_patchiness_plan.json.

    usage: python tools/patchiness_chap22.py            (fit, test, figures)
"""
import sys, json
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parents[1]
WR = HERE / 'water_release'
LEVELS = np.array([0.5, 1, 2, 3, 4, 6, 8, 10])
SCORED = [0.5, 1, 2, 3, 4]
PLAN = json.load(open(WR / 'chap22c_patchiness_plan.json'))


def load_maps():
    maps = json.load(open(WR / 'drop_patterns.json'))
    test = set(PLAN['split']['test_reports'])
    keep, dup = [], None
    for m in maps:
        c = m['conditions']
        if c['computer_simulated'] or m['enclosed_fraction'] < 0.9 or m['calibration_residual_pt'] >= 3:
            continue
        m['depth'] = np.array([[int(ch) for ch in r] for r in m['depth_rows']], int)
        m['set'] = 'test' if m['report'] in test else 'fit'
        if m['report'] == '0057-2852-MTDC' and m['page'] == 5 and c.get('setting') == 4.0:
            dup = m
            continue
        keep.append(m)
    return keep, dup


def profile_stats(depth, dx=5.0):
    """T, R, N, F per scored level from a depth grid (rows across, columns along track)"""
    prof = depth.max(axis=0)
    out = {}
    for c in SCORED:
        n_c = int(np.searchsorted(LEVELS, c)) + 1         # depth needed
        on = prof >= n_c
        T = on.sum() * dx
        if T == 0:
            out[c] = dict(T=0.0, R=0.0, N=0, F=0.0)
            continue
        d = np.diff(np.concatenate(([0], on.astype(int), [0])))
        starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
        runs = (ends - starts) * dx
        out[c] = dict(T=float(T), R=float(runs.max()), N=int(len(runs)), F=float(runs.max() / T))
    return out


def level_field(depth):
    """a coverage value for every grid cell, from its contour depth"""
    mids = np.concatenate(([0.0], np.sqrt(LEVELS[:-1] * LEVELS[1:]), [LEVELS[-1] * 1.25]))
    return mids[depth]


def envelope(depth, dx=5.0, dy=2.0):
    f = level_field(depth)
    e = ndi.gaussian_filter(f, (10.0 / dy, 100.0 / dx), mode='constant')
    if e.sum() > 0:
        e *= f.sum() / e.sum()
    return e


def unit_field(shape, Lx, Ly, rng, dx=5.0, dy=2.0):
    """unit-variance Gaussian random field, correlation exp(-r^2 / (2 L^2))"""
    pad = (int(3 * Ly / dy) + 2, int(3 * Lx / dx) + 2)
    w = rng.standard_normal((shape[0] + 2 * pad[0], shape[1] + 2 * pad[1]))
    g = ndi.gaussian_filter(w, (Ly / dy / np.sqrt(2), Lx / dx / np.sqrt(2)), mode='wrap')
    g = g[pad[0]:pad[0] + shape[0], pad[1]:pad[1] + shape[1]]
    return g / g.std()


def quantise(cov):
    return (cov[..., None] >= LEVELS).sum(axis=-1)


def simulate(env, sigma, Lx, Ly, seeds):
    out = []
    for s in seeds:
        rng = np.random.default_rng(s)
        if sigma > 0:
            xi = unit_field(env.shape, Lx, Ly, rng)
            cov = env * np.exp(sigma * xi - 0.5 * sigma ** 2)
        else:
            cov = env
        out.append(profile_stats(quantise(cov)))
    return out


def map_loss(obs, sims):
    terms = []
    for c in SCORED:
        o = obs[c]
        if o['T'] < 50:
            continue
        N = np.mean([s[c]['N'] for s in sims]); F = np.mean([s[c]['F'] for s in sims])
        T = np.mean([s[c]['T'] for s in sims])
        terms.append((np.log1p(N) - np.log1p(o['N'])) ** 2 + (F - o['F']) ** 2 + np.log((T + 25) / (o['T'] + 25)) ** 2)
    return terms


def evaluate(maps, sigma, Lx, Ly, n_real, seed0):
    terms, per = [], []
    for i, m in enumerate(maps):
        sims = simulate(m['env'], sigma, Lx, Ly, [seed0 + 1000 * i + r for r in range(n_real)])
        t = map_loss(m['obs'], sims)
        terms += t
        per.append(sims)
    return float(np.mean(terms)), per


def main():
    maps, dup = load_maps()
    for m in maps + [dup]:
        m['obs'] = profile_stats(m['depth'])
        m['env'] = envelope(m['depth'])
    fit = [m for m in maps if m['set'] == 'fit']
    test = [m for m in maps if m['set'] == 'test']
    print(f'maps: fit {len(fit)}, test {len(test)}')

    # repeatability: two readings of one printed figure
    twin = [m for m in maps if m['report'] == '0057-2852-MTDC' and m['page'] == 5][0]
    rep = {c: (twin['obs'][c], dup['obs'][c]) for c in SCORED}

    g = PLAN['models']['grid_search']
    grid = []
    for s in g['sigma']:
        for Lx in g['Lx_ft']:
            for Ly in g['Ly_ft']:
                if s == 0 and (Lx, Ly) != (g['Lx_ft'][0], g['Ly_ft'][0]):
                    continue
                loss, _ = evaluate(fit, s, Lx, Ly, 10, 1)
                grid.append((loss, s, Lx, Ly))
                print(f'  sigma {s:.1f} Lx {Lx:4d} Ly {Ly:3d}  fit loss {loss:.3f}', flush=True)
    grid.sort()
    best = grid[0]
    smooth_fit = [r for r in grid if r[1] == 0][0]
    _, s, Lx, Ly = best
    print('best', best, 'smooth', smooth_fit)

    lp, sims_p = evaluate(test, s, Lx, Ly, 40, 777)
    ls, sims_s = evaluate(test, 0.0, Lx, Ly, 1, 777)
    inside, total = 0, 0
    cases = []
    for m, sims in zip(test, sims_p):
        for c in SCORED:
            o = m['obs'][c]
            if o['T'] < 50:
                continue
            Ns = np.array([x[c]['N'] for x in sims])
            lo, hi = np.percentile(Ns, [10, 90])
            ok = lo <= o['N'] <= hi
            inside += ok; total += 1
            cases.append(dict(report=m['report'], page=m['page'], level=c, N_obs=o['N'], N_lo=float(lo), N_hi=float(hi),
                              N_smooth=float(sims_s[test.index(m)][0][c]['N']), F_obs=o['F'],
                              F_patchy=float(np.mean([x[c]['F'] for x in sims])), F_smooth=sims_s[test.index(m)][0][c]['F']))
    cover = inside / total
    success = bool(lp < ls and cover >= 0.7)
    print(f'TEST: patchy loss {lp:.3f}  smooth loss {ls:.3f}  N 80% coverage {cover:.2f} ({inside}/{total})  success {success}')

    # descriptive: how patchy are the maps
    desc = []
    for m in maps:
        for c in SCORED:
            o = m['obs'][c]
            if o['T'] >= 50:
                desc.append(dict(material=m['conditions']['material'], level=c, **o))
    res = dict(plan='water_release/chap22c_patchiness_plan.json',
               maps=dict(fit=len(fit), test=len(test)),
               repeatability={str(c): dict(figure5=rep[c][0], figure6=rep[c][1]) for c in SCORED},
               grid=[dict(loss=l, sigma=a, Lx_ft=b, Ly_ft=cc) for l, a, b, cc in grid],
               fitted=dict(sigma=s, Lx_ft=Lx, Ly_ft=Ly, fit_loss=best[0], smooth_fit_loss=smooth_fit[0]),
               test=dict(patchy_loss=lp, smooth_loss=ls, N_interval_coverage=cover, n_cases=total, success=success, cases=cases),
               observed=desc)
    json.dump(res, open(WR / 'chap22c_patchiness.json', 'w'), indent=1)
    return res


if __name__ == '__main__':
    main()

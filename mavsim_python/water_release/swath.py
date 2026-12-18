"""
swath
    - chapter 26: the pattern test an aerial applicator runs to calibrate an
      aircraft, done on the simulated aircraft.

    In a pattern test the aircraft makes one pass over a line of collectors
    laid across the track. The deposit along that line is the single-pass
    pattern. The pattern is then overlapped with copies of itself at a trial
    lane spacing, as the passes of a real job would overlap, and the
    unevenness of the sum is measured by its coefficient of variation (CV).
    The effective swath is the widest lane spacing whose CV stays within a
    limit (15 % in the United States clinics, 20 % in the Brazilian survey
    used here).

    Two ways of flying a field are covered: "racetrack" (every pass in the
    same direction, so every pass lays the same pattern) and "back_and_forth"
    (alternate passes reversed, so alternate patterns are mirrored).
"""
import numpy as np


def pattern(res, dy_m=0.5, band=None, half_width_m=60.0):
    """single-pass deposit across the track from a spray result: y (m, centres) and
    deposit (m3 of tracer per m2). band = (x0, x1) picks the steady part of the pass."""
    x, y, w = res['x'], res['y'], res.get('w_tracer', res['w'])
    if band is None:
        band = (x.min() + 0.3 * (x.max() - x.min()), x.max() - 0.3 * (x.max() - x.min()))
    m = (x >= band[0]) & (x < band[1])
    edges = np.arange(-half_width_m, half_width_m + dy_m / 2, dy_m)
    vol = np.histogram(y[m], bins=edges, weights=w[m])[0]
    return 0.5 * (edges[:-1] + edges[1:]), vol / (dy_m * (band[1] - band[0]))


def mirrored(y, dep):
    """the pattern seen from the other side: dep(-y) on the same grid"""
    return np.interp(-y, y, dep, left=0.0, right=0.0)


def overlap(y, dep, spacing_m, mode='racetrack', dep_reverse=None, n_each_side=40):
    """the deposit across one repeat of a field flown at the given lane spacing.
    Positions are on the ground, so a crosswind displaces every pass the same
    way whichever way the aircraft flies.
    racetrack: every pass lays dep.
    back_and_forth: every other pass lays dep_reverse, the pattern of a pass
    flown the other way IN THE SAME WIND, in the same ground coordinates. It
    must be given. For a symmetric aircraft it is dep itself; for a one-sided
    aircraft in still air it is mirrored(y, dep); in general it is the mirror
    of the pattern simulated with the wind from the other side.
    Returns (positions across the repeat, summed deposit)."""
    if mode == 'back_and_forth' and dep_reverse is None:
        raise ValueError('back_and_forth needs dep_reverse, the pattern of the reversed pass in ground coordinates')
    dy = y[1] - y[0]
    period = spacing_m * (2 if mode == 'back_and_forth' else 1)
    yy = np.arange(0.0, period, dy) + dy / 2
    total = np.zeros(len(yy))
    for k in range(-n_each_side, n_each_side + 1):
        d = dep_reverse if (mode == 'back_and_forth' and k % 2) else dep
        total += np.interp(yy - k * spacing_m, y, d, left=0.0, right=0.0)
    return yy, total


def cv(y, dep, spacing_m, mode='racetrack', dep_reverse=None):
    """coefficient of variation of the overlapped deposit"""
    _, t = overlap(y, dep, spacing_m, mode, dep_reverse)
    return float(t.std() / t.mean()) if t.mean() > 0 else float('nan')


def cv_curve(y, dep, spacings, mode='racetrack', dep_reverse=None):
    return np.array([cv(y, dep, s, mode, dep_reverse) for s in spacings])


def effective_swath(y, dep, cv_max=0.15, mode='racetrack', spacings=None, dep_reverse=None):
    """the widest lane spacing whose CV is within cv_max; 0 if none is"""
    spacings = np.arange(4.0, 60.01, 0.25) if spacings is None else np.asarray(spacings, float)
    c = cv_curve(y, dep, spacings, mode, dep_reverse)
    ok = np.where(c <= cv_max)[0]
    return float(spacings[ok[-1]]) if len(ok) else 0.0


def pattern_stats(y, dep):
    """centre, and the width holding the middle 90 % of the deposit"""
    tot = dep.sum()
    if tot <= 0:
        return dict(centre_m=0.0, width90_m=0.0)
    c = np.cumsum(dep) / tot
    return dict(centre_m=float((y * dep).sum() / tot), width90_m=float(np.interp(0.95, c, y) - np.interp(0.05, c, y)))

"""Shared by the chapter 28a demo and video: loading the replay tracks and drawing one moment."""
import csv, json, os
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection, Line3DCollection
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
A = os.path.join(ROOT, 'water_release', 'agri', 'chap28')
CHECKS = json.load(open(os.path.join(ROOT, 'water_release', 'chap28a_replay_checks.json')))
NAMES = {'at802': 'Air Tractor 802', 'at402b': 'Air Tractor 402B', 'at502b': 'Air Tractor 502B'}
ZX = 6.0            # heights are drawn this many times larger than distances


def load(name):
    rows = list(csv.DictReader(open(os.path.join(A, f'replay_{name}.csv'))))
    T = {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}
    T['width'] = 24.4 if name == 'at802' else CHECKS[name]['R2_lane_spacing_median_m']
    on = T['on'] == 1
    T['ground'] = float(np.quantile(T['z'][on], 0.02)) - 3.0          # height above ground is unknown: the ground is put 3 m under the lowest spraying
    # spray runs: consecutive on rows in one block without a gap
    runs, s = [], None
    for i in range(len(on)):
        brk = i > 0 and (T['block'][i] != T['block'][i - 1] or T['t'][i] - T['t'][i - 1] > 2.0)
        if on[i] and (s is None or brk):
            if s is not None: runs.append((s, i - 1))
            s = i
        elif not on[i] and s is not None:
            runs.append((s, i - 1)); s = None
    if s is not None: runs.append((s, len(on) - 1))
    T['runs'] = runs
    T['map'] = [np.array(p) for p in json.load(open(os.path.join(A, 'replay_at802_map.json')))['polygons']] if name == 'at802' else []
    seg = np.hypot(np.diff(T['x']), np.diff(T['y'])); ok = (np.diff(T['t']) <= 2.0) & on[1:] & on[:-1]
    T['area_ha'] = np.concatenate(([0.0], np.cumsum(np.where(ok, seg, 0.0) * T['width'] / 1e4)))
    return T


def strip(T, a, c):
    """the ground under one spray run as a list of quads"""
    x, y = T['x'][a:c + 1], T['y'][a:c + 1]
    if len(x) < 2: return []
    dx, dy = np.gradient(x), np.gradient(y); L = np.hypot(dx, dy).clip(1e-6); nx, ny = -dy / L * T['width'] / 2, dx / L * T['width'] / 2
    g = T['ground'] * ZX
    return [[(x[i] + nx[i], y[i] + ny[i], g), (x[i + 1] + nx[i + 1], y[i + 1] + ny[i + 1], g), (x[i + 1] - nx[i + 1], y[i + 1] - ny[i + 1], g), (x[i] - nx[i], y[i] - ny[i], g)]
            for i in range(len(x) - 1)]


def field_lim(T, i, window_s=500.0, margin=350.0):
    """a square view around the spraying near row i (ferry legs are left outside)"""
    near = (T['on'] == 1) & (np.abs(T['t'] - T['t'][i]) <= window_s)
    if not near.any():
        k = np.where(T['on'] == 1)[0]; k = k[np.argmin(np.abs(T['t'][k] - T['t'][i]))]
        near = (T['on'] == 1) & (np.abs(T['t'] - T['t'][k]) <= window_s)
    x, y = T['x'][near], T['y'][near]
    r = 0.5 * max(np.ptp(x), np.ptp(y)) + margin; cx, cy = 0.5 * (x.min() + x.max()), 0.5 * (y.min() + y.max())
    return (cx - r, cx + r, cy - r, cy + r)


def draw(ax, T, i, lim=None, trail_s=90.0, dark=True, azim=None):
    """the scene at row i: sprayed ground so far, the map outline, the recent flight path, the aircraft"""
    ax.clear()
    if lim is None:
        lim = field_lim(T, i)
    quads = []
    inside = lambda q: lim[0] <= q[0][0] <= lim[1] and lim[2] <= q[0][1] <= lim[3]
    for a, c in T['runs']:
        if a > i: break
        quads += [q for q in strip(T, a, min(c, i)) if inside(q)]
    if T['map']:
        g = T['ground'] * ZX - 0.5
        ax.add_collection3d(Line3DCollection([np.column_stack((p[:, 0], p[:, 1], np.full(len(p), g))) for p in T['map'] if lim[0] < p[:, 0].mean() < lim[1] and lim[2] < p[:, 1].mean() < lim[3]], colors='#c9a227', linewidths=0.5, alpha=0.7))
    if quads:
        ax.add_collection3d(Poly3DCollection(quads, facecolors='#35c46a', edgecolors='none', alpha=0.55))
    j = np.searchsorted(T['t'], T['t'][i] - trail_s); s = slice(max(j, 0), i + 1)
    brk = np.where((np.diff(T['t'][s]) > 2.0))[0]
    xs, ys, zs = T['x'][s].copy(), T['y'][s].copy(), T['z'][s] * ZX
    if lim is not None:
        out = (xs < lim[0]) | (xs > lim[1]) | (ys < lim[2]) | (ys > lim[3]) | (zs > T['ground'] * ZX + (lim[1] - lim[0]) * 0.35)
        xs[out] = np.nan
    for parts in np.split(np.arange(len(xs)), brk + 1):
        ax.plot(xs[parts], ys[parts], zs[parts], color='#9fb4d8' if dark else '0.4', lw=1.0)
    spr = T['on'][s] == 1
    ax.scatter(xs[spr], ys[spr], zs[spr], s=3, color='#35c46a', depthshade=False)
    vis = lim[0] <= T['x'][i] <= lim[1] and lim[2] <= T['y'][i] <= lim[3] and T['z'][i] * ZX <= T['ground'] * ZX + (lim[1] - lim[0]) * 0.35
    if not vis:
        ax.set_xlim(lim[0], lim[1]); ax.set_ylim(lim[2], lim[3]); ax.set_zlim(T['ground'] * ZX, T['ground'] * ZX + (lim[1] - lim[0]) * 0.35)
        ax.set_box_aspect((1, 1, 0.35)); ax.set_xlabel('east (m)'); ax.set_ylabel('north (m)'); ax.set_zticks([])
        if azim is not None: ax.view_init(elev=32, azim=azim)
        return lim
    ax.scatter([T['x'][i]], [T['y'][i]], [T['z'][i] * ZX], s=70, color='#ffd166' if T['on'][i] else '#ff6b6b', edgecolors='k', depthshade=False, zorder=10)
    ax.plot([T['x'][i]] * 2, [T['y'][i]] * 2, [T['ground'] * ZX, T['z'][i] * ZX], color='#ffffff' if dark else 'k', lw=0.5, alpha=0.6)
    if lim is None:
        lim = field_lim(T, i)
    ax.set_xlim(lim[0], lim[1]); ax.set_ylim(lim[2], lim[3]); ax.set_zlim(T['ground'] * ZX, T['ground'] * ZX + (lim[1] - lim[0]) * 0.35)
    ax.set_box_aspect((1, (lim[3] - lim[2]) / (lim[1] - lim[0]), 0.35))
    ax.set_xlabel('east (m)'); ax.set_ylabel('north (m)'); ax.set_zticks([])
    if azim is not None: ax.view_init(elev=32, azim=azim)
    return lim

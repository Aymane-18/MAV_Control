"""
jet_release
    - chapter 23.4: the link between the flown aircraft (chapters 19 and 21)
      and the ground (chapter 23).

    Takes a simulated flight (position, attitude, velocity and the mass flow
    leaving the tank at every time step, as water_release.coupled.run returns
    them), turns the released water into drops where and when it left the
    aircraft, and flies them to the ground with cloud_model.fly, the drop
    physics chapter 23 tested.

    Release stage (for a small jet or door, not an airtanker load):
      - the water leaves the outlet at v_jet = mdot / (rho A Cc) along the
        outlet direction, turned by the aircraft's attitude, on top of the
        aircraft's own velocity
      - the largest drop that survives the airflow is
        d_s = We_c sigma / (rho_a u_rel^2), We_c = 12 (Hinze 1955), capped at
        the Rayleigh size 1.89 d_outlet
      - diameters are drawn from a gamma distribution (k = 4) with mean
        size_factor * d_s; size_factor = 0.5 is an ASSUMPTION, not a
        measurement

    Nothing here is validated: no measurements exist of where a small UAV's
    water lands. Frame: x east, y north, z up (m); ground at z = 0.
"""
import numpy as np

from .cloud_model import fly, RHO_A
from tools.rotations import euler_to_rotation

WE_CRIT = 12.0
SIGMA = 0.072
RHO_L = 1000.0


def _enu(v_ned):
    return np.array([v_ned[1], v_ned[0], -v_ned[2]])


def emit(traj, outlet_diameter=0.004, direction=(0.0, 0.0, 1.0), position=(0.0, 0.0, 0.06), Cc=1.0,
         wind_ne=(0.0, 0.0), n_drops=60000, size_factor=0.5, seed=1):
    """drops at release, from a flight history.

    traj: dict of arrays over time with t, north, east, alt, vn, ve, vd, phi,
    theta, psi and mdot (kg/s). Returns pos, vel, r, w (volume, m3) and the
    release time of every drop."""
    rng = np.random.default_rng(seed)
    t = np.asarray(traj['t'], float)
    mdot = np.asarray(traj['mdot'], float)
    dt = np.gradient(t)
    mass = mdot * dt                                       # kg leaving in each step
    on = np.flatnonzero(mass > 1e-9)
    if len(on) == 0:
        z = np.zeros((0, 3)); return z, z.copy(), np.zeros(0), np.zeros(0), np.zeros(0)
    share = mass[on] / mass[on].sum()
    counts = np.maximum(1, np.round(share * n_drops).astype(int))
    A = np.pi * outlet_diameter ** 2 / 4
    d_body = np.asarray(direction, float); d_body = d_body / np.linalg.norm(d_body)
    wind = np.array([wind_ne[1], wind_ne[0], 0.0])        # east, north, up
    P, V, R, Wt, T = [], [], [], [], []
    for i, m in zip(on, counts):
        Rb = euler_to_rotation(traj['phi'][i], traj['theta'][i], traj['psi'][i])      # body -> NED
        v_jet = mdot[i] / (RHO_L * A * Cc)
        v0 = _enu(np.array([traj['vn'][i], traj['ve'][i], traj['vd'][i]]) + Rb @ d_body * v_jet)
        p0 = np.array([traj['east'][i], traj['north'][i], traj['alt'][i]]) + _enu(Rb @ np.asarray(position, float))
        u_rel = max(np.linalg.norm(v0 - wind), 1.0)
        d_s = min(WE_CRIT * SIGMA / (RHO_A * u_rel ** 2), 1.89 * outlet_diameter)
        r = rng.gamma(4.0, size_factor * d_s / 2 / 4.0, m)
        # spread the step's drops along the path flown during it
        frac = rng.random(m)[:, None]
        step = _enu(np.array([traj['vn'][i], traj['ve'][i], traj['vd'][i]])) * dt[i]
        P.append(p0[None, :] + (frac - 0.5) * step[None, :])
        V.append(np.tile(v0, (m, 1)) + rng.normal(0, 0.03 * max(v_jet, 1.0), (m, 3)))
        R.append(r)
        Wt.append(r ** 3 / np.sum(r ** 3) * mass[i] / RHO_L)
        T.append(np.full(m, t[i]) + (frac[:, 0] - 0.5) * dt[i])
    return np.vstack(P), np.vstack(V), np.concatenate(R), np.concatenate(Wt), np.concatenate(T)


def land(traj, wind_ne=(0.0, 0.0), T_a=293.15, RH=0.5, record=None, record_points=6000, **emit_args):
    """fly a release to the ground. Returns landed x (east), y (north), w (m3) and a summary."""
    pos, vel, r, w, t_rel = emit(traj, wind_ne=wind_ne, **emit_args)
    released = float(w.sum())
    if len(r) == 0:
        return dict(x=np.zeros(0), y=np.zeros(0), w=np.zeros(0), released_m3=0.0, landed=0.0, frames=None, t_rel=t_rel)
    r0_mean = float(2e3 * np.average(r, weights=w))
    frames = [] if record else None
    pos, vel, r, w, keep, _ = fly(pos, vel, r, w, wind=(wind_ne[1], wind_ne[0]), dt=0.02, evaporate=True,
                                  T_a=T_a, RH=RH, record=record, frames=frames, record_points=record_points)
    return dict(x=pos[keep, 0], y=pos[keep, 1], w=w[keep], released_m3=released,
                landed=float(w[keep].sum() / released), frames=frames, t_rel=t_rel,
                volume_mean_diameter_mm=r0_mean)


def straight_from(traj, i0):
    """the same release history flown straight, level and at constant speed from step i0"""
    out = {k: np.array(v, float).copy() for k, v in traj.items()}
    t = out['t']; tau = t - t[i0]
    vn, ve = out['vn'][i0], out['ve'][i0]
    sl = slice(i0, None)
    out['north'][sl] = out['north'][i0] + vn * tau[sl]
    out['east'][sl] = out['east'][i0] + ve * tau[sl]
    out['alt'][sl] = out['alt'][i0]
    out['vn'][sl] = vn; out['ve'][sl] = ve; out['vd'][sl] = 0.0
    out['phi'][sl] = 0.0; out['theta'][sl] = 0.0; out['psi'][sl] = np.arctan2(ve, vn)
    return out


def with_release_of(flight, release):
    """the flight of one scenario carrying the release history of another"""
    out = {k: np.array(v, float).copy() for k, v in flight.items()}
    out['mdot'] = np.array(release['mdot'], float).copy()
    return out


def pattern_stats(res, cell=2.0):
    """centroid, along-track length holding 90 % of the water, and a grid for overlaps"""
    x, y, w = res['x'], res['y'], res['w']
    if len(x) == 0 or w.sum() <= 0:
        return dict(centroid=(float('nan'),) * 2, length90=0.0, width_sd=0.0, axis=(1.0, 0.0))
    c = np.array([np.average(x, weights=w), np.average(y, weights=w)])
    d = np.column_stack((x, y)) - c
    cov = (d * w[:, None]).T @ d / w.sum()
    val, vec = np.linalg.eigh(cov)
    ax = vec[:, 1]
    s = d @ ax
    o = np.argsort(s); cw = np.cumsum(w[o]) / w.sum()
    lo, hi = s[o][np.searchsorted(cw, 0.05)], s[o][np.searchsorted(cw, 0.95)]
    return dict(centroid=(float(c[0]), float(c[1])), length90=float(hi - lo), width_sd=float(np.sqrt(max(val[0], 0))),
                axis=(float(ax[0]), float(ax[1])))


def overlap(a, b, cell=2.0):
    """shared water of two patterns: sum of min over cells / mean landed volume"""
    if len(a['x']) == 0 or len(b['x']) == 0:
        return 0.0
    x0 = min(a['x'].min(), b['x'].min()); y0 = min(a['y'].min(), b['y'].min())
    nx = int((max(a['x'].max(), b['x'].max()) - x0) / cell) + 2
    ny = int((max(a['y'].max(), b['y'].max()) - y0) / cell) + 2
    g = []
    for r in (a, b):
        h = np.zeros((ny, nx))
        np.add.at(h, (((r['y'] - y0) / cell).astype(int), ((r['x'] - x0) / cell).astype(int)), r['w'])
        g.append(h)
    return float(np.minimum(g[0], g[1]).sum() / (0.5 * (g[0].sum() + g[1].sum())))

"""
coupled
    - chapter 21: the identified Ranger 2400 (chapter 19), flown by the INAV
      autopilot rebuilt from its logs (chapter 19), carrying the onboard tank
      (this chapter) whose release physics was tested in chapter 20.

    Each step (fixed time step dt):
      1. the autopilot sees the state and sets the servos and throttle
      2. the tank, with the valve as commanded, gives the water mass flow and
         the jet force and moment, using the specific force of the previous
         step to weigh the water
      3. the aircraft is integrated (RK4) with the current total mass and the
         jet loads held over the step
    Several scenarios run side by side (arrays), from the same recorded start.

    This is a simulation study: no measurements of this coupled system exist.
"""
import numpy as np
import parameters.ranger2400_parameters as P
from models.ranger_dynamics import RangerModel, state_from_record
from flight_data.closed_loop import autopilot_from_record, _state_dict
from water_release.onboard_tank import OnboardTank


def _consistent_start(x, s, i0, coeffs, wind, mass):
    """set the angle of attack at the start from the measured lift (the
    accelerometer, as in chapter 19), raised for any extra weight so that the
    loaded aircraft starts with the lift it needs; airspeed, sideslip and
    attitude are kept. Without this the start inherits the angle of attack
    implied by ground velocity minus the INAV horizontal wind, which misses
    vertical gusts (12.9 deg at the chapter 21 start, outside the identified
    2-9 deg) and stalls the loaded aircraft at once."""
    model = RangerModel(coeffs)
    R, Va, al, be = model.air_data(x, wind)
    k = model.k
    j = slice(max(i0 - 2, 0), i0 + 3)
    qS = 0.5 * P.rho * Va ** 2 * P.S_wing
    CL_meas = -P.mass * np.mean(s['az'][j]) / qS                    # what the empty aircraft was lifting
    qh = P.c * x[11] / (2 * Va)
    de = (s['elevator_us'][i0] - 1500.0) / 500.0
    CL_need = CL_meas * mass / P.mass
    alpha = np.clip((CL_need - k['CL0'] - k['CLq'] * qh - k['CLde'] * de) / k['CLa'], -0.1, 0.2)
    va_b = Va * np.array([np.cos(alpha) * np.cos(be), np.sin(be), np.sin(alpha) * np.cos(be)])
    w_b = np.array([R[0][0] * wind[0] + R[1][0] * wind[1], R[0][1] * wind[0] + R[1][1] * wind[1], R[0][2] * wind[0] + R[1][2] * wind[1]])
    x = x.copy()
    x[3:6] = va_b + w_b
    return x


def run(rec, coeffs, t_start, duration, release_at, tank_args, dt=None, log_every=1):
    """tank_args: list of dicts (one per scenario) for OnboardTank, plus
    optional 'release' (False: keep the water). Returns a dict of time series
    (K, n) and the tank objects' final bookkeeping."""
    s = rec.streams['telemetry']
    n = len(tank_args)
    dt = float(np.median(np.diff(s.t))) if dt is None else dt
    i0 = int(np.searchsorted(s.t, t_start))
    idx = np.full(n, i0)
    ap = autopilot_from_record(rec, idx)
    x = state_from_record(s['north'][idx], s['east'][idx], s['altitude'][idx], s['v_north'][idx], s['v_east'][idx],
                          s['v_down'][idx], s['phi'][idx], s['theta'][idx], s['psi'][idx], s['p'][idx], s['q'][idx], s['r'][idx])
    wind = np.nan_to_num(np.stack([s['wind_north'][idx], s['wind_east'][idx]]))
    vbat = s['vbat'][idx]
    release = np.array([a.pop('release', True) if isinstance(a, dict) else True for a in tank_args])
    water0 = np.array([a.get('water_kg', 0.5) for a in tank_args])
    x = _consistent_start(x, s, i0, coeffs, wind, P.mass + water0)
    # one tank object per scenario keeps the code simple; they share nothing
    tanks = [OnboardTank(1, **a) for a in tank_args]
    model = RangerModel(coeffs)
    K = int(round(duration / dt))
    fz = np.full(n, -P.gravity)
    out = {k: [] for k in ('t', 'north', 'east', 'alt', 'Va', 'alpha', 'theta', 'phi', 'psi', 'vn', 've', 'vd', 'q', 'elevator', 'throttle',
                           'water', 'jet_force_z', 'jet_force_x', 'nz', 'mdot', 'wp')}
    for k in range(K + 1):
        t = k * dt
        st = _state_dict(x)
        surf, d_t, log = ap.update(st, dt)
        for j, tk in enumerate(tanks):
            tk.open[:] = release[j] and t >= release_at
        res = [tk.step(dt, fz[j:j + 1]) for j, tk in enumerate(tanks)]
        mdot = np.array([r[0][0] for r in res])
        F = np.stack([r[1][:, 0] for r in res], axis=1)
        M = np.stack([r[2][:, 0] for r in res], axis=1)
        water = np.array([tk.water[0] for tk in tanks])
        # mass during the step: the mean of before and after
        mass = P.mass + water + 0.5 * mdot * dt
        u = np.stack([surf[0], surf[1], surf[2], d_t, vbat])
        ext = dict(mass=mass, F=F, M=M)
        k1 = model.deriv(x, u, wind, ext)
        if k % log_every == 0:
            _, Va, al, _ = model.air_data(x, wind)
            out['t'].append(np.full(n, t)); out['north'].append(st['north']); out['east'].append(st['east'])
            out['alt'].append(st['alt']); out['Va'].append(Va); out['alpha'].append(al); out['theta'].append(st['theta'])
            out['phi'].append(st['phi']); out['psi'].append(st['psi']); out['q'].append(st['q'])
            out['vn'].append(st['vn']); out['ve'].append(st['ve']); out['vd'].append(st['vd']); out['elevator'].append(surf[0]); out['throttle'].append(d_t)
            out['water'].append(water); out['jet_force_z'].append(F[2]); out['jet_force_x'].append(F[0])
            out['nz'].append(-fz / P.gravity); out['mdot'].append(mdot); out['wp'].append(log['wp'])
        if k == K:
            break
        k2 = model.deriv(x + dt / 2 * k1, u, wind, ext)
        k3 = model.deriv(x + dt / 2 * k2, u, wind, ext)
        k4 = model.deriv(x + dt * k3, u, wind, ext)
        x = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        x[6:10] /= np.sqrt((x[6:10] ** 2).sum(axis=0))
        # specific force along body z (what the water feels): w_dot - (q u - p v) - g_z
        e0, e1, e2, e3 = x[6:10]
        gz = P.gravity * (e3 ** 2 + e0 ** 2 - e1 ** 2 - e2 ** 2)
        fz = k1[5] - (x[11] * x[3] - x[10] * x[4]) - gz
    res = {k: np.array(v) for k, v in out.items()}
    res['released'] = np.array([tk.released[0] for tk in tanks])
    res['initial_water'] = np.array([a.get('water_kg', 0.5) if isinstance(a, dict) else 0.5 for a in tank_args])
    res['dt'] = dt
    return res

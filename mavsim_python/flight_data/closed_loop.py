"""
closed_loop
    - chapter 19 (closed loop): the identified Ranger 2400 model flown by the rebuilt INAV
      autopilot along the mission the real aircraft flew, started from the
      recorded state (and the recorded autopilot state) at chosen times.

    Only what was known at the start time is used: the state, the
    controller's integrators, the throttle trim, the INAV wind estimate and the
    battery voltage are all taken at the start and then held (wind, battery)
    or evolved by the simulation. The mission waypoints are the flight plan.
"""
import numpy as np
from flight_data.idfds import flown_waypoints
from controllers.inav_autopilot import InavAutopilot, GAINS
from models.ranger_dynamics import RangerModel, state_from_record, quat_to_euler


def _lowpass_history(x, dt, tau):
    y = np.empty_like(x); a = dt / (tau + dt); y[0] = x[0]
    for i in range(1, len(x)):
        y[i] = y[i - 1] + a * (x[i] - y[i - 1])
    return y


def autopilot_from_record(rec, idx, gains=GAINS):
    """an autopilot for each start index, in the state INAV was in"""
    s = rec.streams['telemetry']
    W, numbers = flown_waypoints(rec)
    idx = np.asarray(idx)
    num = s['waypoint'][idx]
    wp_index = np.array([int(np.argmin(np.abs(numbers - k))) if not np.isnan(k) else 0 for k in num])
    dist = np.hypot(W[wp_index, 0] - s['north'][idx], W[wp_index, 1] - s['east'][idx])
    slope = (s['target_altitude'][idx] - W[wp_index, 2]) / np.maximum(dist, 1.0)
    dt = float(np.median(np.diff(s.t)))
    pitch_cmd = gains['pitch_per_unit'] * s['alt_out']
    lp = _lowpass_history(pitch_cmd, dt, gains['thr_tau'])[idx]
    motor = gains['motor_range'][0] + s['throttle'][idx] * (gains['motor_range'][1] - gains['motor_range'][0])
    cruise = motor - gains['pitch2thr'] * lp
    return InavAutopilot(W, wp_index, slope, np.stack([s['rate_I_roll'][idx], s['rate_I_pitch'][idx]]),
                         s['pos_I'][idx], s['alt_I'][idx], lp, cruise, gains)


def _state_dict(x):
    phi, th, psi = quat_to_euler(x[6:10])
    e0, e1, e2, e3 = x[6:10]
    u, v, w = x[3], x[4], x[5]
    vn = (e1 ** 2 + e0 ** 2 - e2 ** 2 - e3 ** 2) * u + 2 * (e1 * e2 - e3 * e0) * v + 2 * (e1 * e3 + e2 * e0) * w
    ve = 2 * (e1 * e2 + e3 * e0) * u + (e2 ** 2 + e0 ** 2 - e1 ** 2 - e3 ** 2) * v + 2 * (e2 * e3 - e1 * e0) * w
    vd = 2 * (e1 * e3 - e2 * e0) * u + 2 * (e2 * e3 + e1 * e0) * v + (e3 ** 2 + e0 ** 2 - e1 ** 2 - e2 ** 2) * w
    return dict(north=x[0], east=x[1], alt=-x[2], vn=vn, ve=ve, vd=vd, phi=phi, theta=th, psi=psi, p=x[10], q=x[11], r=x[12])


def simulate(rec, coeffs, start_times, length, gains=GAINS):
    """closed-loop runs from each start time; returns (t, Y_sim, Y_rec, logs)
    with Y (K, 12, n): p, q, r, phi, theta, psi, vn, ve, vd, north, east, alt"""
    s = rec.streams['telemetry']
    t = s.t
    dt = float(np.median(np.diff(t)))
    K = int(round(length / dt)) + 1
    idx = np.array([int(np.searchsorted(t, ts)) for ts in start_times])
    idx = idx[idx < len(t) - K]
    ap = autopilot_from_record(rec, idx, gains)
    x = state_from_record(s['north'][idx], s['east'][idx], s['altitude'][idx], s['v_north'][idx], s['v_east'][idx],
                          s['v_down'][idx], s['phi'][idx], s['theta'][idx], s['psi'][idx], s['p'][idx], s['q'][idx], s['r'][idx])
    wind = np.nan_to_num(np.stack([s['wind_north'][idx], s['wind_east'][idx]]))   # no estimate: still air
    vbat = s['vbat'][idx]
    model = RangerModel(coeffs)
    keys = ('p', 'q', 'r', 'phi', 'theta', 'psi', 'v_north', 'v_east', 'v_down', 'north', 'east', 'altitude')
    Yr = np.stack([np.stack([s[k][i:i + K] for k in keys], axis=1) for i in idx], axis=-1)
    Ys = np.empty_like(Yr)
    logs = []
    for k in range(K):
        st = _state_dict(x)
        Ys[k] = np.stack([st['p'], st['q'], st['r'], st['phi'], st['theta'], st['psi'], st['vn'], st['ve'], st['vd'],
                          st['north'], st['east'], st['alt']])
        surf, d_t, log = ap.update(st, dt)
        logs.append(log)
        u = np.stack([surf[0], surf[1], surf[2], d_t, vbat])
        if k == K - 1:
            break
        k1 = model.deriv(x, u, wind)
        k2 = model.deriv(x + dt / 2 * k1, u, wind)
        k3 = model.deriv(x + dt / 2 * k2, u, wind)
        k4 = model.deriv(x + dt * k3, u, wind)
        x = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        x[6:10] /= np.sqrt((x[6:10] ** 2).sum(axis=0))
    return np.arange(K) * dt, Ys, Yr, logs, idx


def controller_replay(rec, gains=GAINS):
    """feed the RECORDED states to the autopilot, sample by sample, and return
    its servo / motor commands next to the logged ones (tests the controller
    on its own, without the aircraft model)"""
    s = rec.streams['telemetry']
    dt = float(np.median(np.diff(s.t)))
    ap = autopilot_from_record(rec, [0], gains)
    out = []
    for i in range(len(s.t)):
        st = {k: np.array([s[src][i]]) for k, src in (('north', 'north'), ('east', 'east'), ('alt', 'altitude'), ('vn', 'v_north'),
                                                     ('ve', 'v_east'), ('vd', 'v_down'), ('phi', 'phi'), ('theta', 'theta'),
                                                     ('psi', 'psi'), ('p', 'p'), ('q', 'q'), ('r', 'r'))}
        surf, d_t, log = ap.update(st, dt)
        out.append([surf[0][0], surf[1][0], surf[2][0], d_t[0], log['wp'][0]])
    out = np.array(out)
    rec_ = np.column_stack(((s['elevator_us'] - 1500) / 500, (s['aileron_l_us'] - 1500) / 500,
                            (s['rudder_us'] - 1500) / 500, s['throttle']))
    return out, rec_

"""
identification
    - chapter 19: identify the Ranger 2400 coefficients from the development
      laps by OUTPUT ERROR: many short segments of real flight are simulated
      from the logged state with the logged inputs and wind, and the
      coefficients are chosen so that the simulated angular rates, attitude
      and velocity follow the recording.

    Why not equation error (regressing forces and moments on measured
    states)? In these logs it fails: the gyros are logged in whole deg/s, so
    differentiated angular accelerations are mostly quantisation noise, and
    the angle of attack (from ground velocity minus the INAV wind estimate) is
    too noisy to see the lift curve. Integrating, as here, avoids both.

    Every coefficient has a prior (value, standard deviation) from geometry
    or from typical values for this kind of aircraft; the fit adds the
    deviation from the prior, scaled by that standard deviation, as a soft
    penalty. Coefficients the data cannot see stay near their priors, and the
    report says how far each one moved.
"""
import json
import numpy as np
from scipy.optimize import least_squares
import parameters.ranger2400_parameters as P
from models.ranger_dynamics import RangerModel, COEFFS, state_from_record, quat_to_euler, gust_initialisation, _R, euler_to_quat

# prior value, standard deviation, source. Surfaces are normalised servo
# commands; their signs come from how INAV's PID outputs drive each servo:
# a larger elevator PWM pitches the nose up, a larger aileron PWM rolls left,
# a larger rudder PWM yaws left.
PRIORS = {
    'CL0':  (0.35, 0.30, 'Clark Y-like airfoil at zero body angle'),
    'CLa':  (5.5, 1.5, 'finite wing 2 pi AR/(AR+2) = 5.45, plus the tail'),
    'CLq':  (7.0, 5.0, 'typical'),
    'CLde': (-0.1, 0.3, 'up-elevator (nose-up command) removes a little lift'),
    'CDp':  (0.04, 0.03, 'typical for a clean trainer-like airframe'),
    'kT1':  (0.06, 0.04, '~14 N static thrust at full power (1050 KV, 10 in, 4S)'),
    'kT2':  (-0.015, 0.02, 'thrust falls with airspeed'),
    'CY0':  (0.0, 0.05, 'symmetric'),
    'CYb':  (-0.35, 0.3, 'typical'),
    'CYp':  (0.0, 0.1, 'typical'),
    'CYr':  (0.0, 0.2, 'typical'),
    'CYda': (0.0, 0.05, 'typical'),
    'CYdr': (0.05, 0.1, 'rudder side force (sign as the yaw-left rudder command)'),
    'Cl0':  (0.0, 0.02, 'symmetric'),
    'Clb':  (-0.08, 0.2, 'high wing'),
    'Clp':  (-0.5, 1.0, 'roll damping, high aspect ratio'),
    'Clr':  (0.1, 0.1, 'typical'),
    'Clda': (-0.1, 0.3, 'larger aileron PWM rolls left'),
    'Cldr': (0.0, 0.02, 'typical'),
    'kLt':  (0.0, 0.005, 'propeller torque, N m per V^2'),
    'Cm0':  (0.0, 0.1, 'trim'),
    'Cma':  (-1.0, 2.0, 'statically stable'),
    'Cmq':  (-15.0, 30.0, 'pitch damping'),
    'Cmde': (0.3, 0.6, 'larger elevator PWM pitches the nose up'),
    'kMt':  (0.0, 0.005, 'thrust line offset, N m per V^2'),
    'Cn0':  (0.0, 0.01, 'symmetric'),
    'Cnb':  (0.06, 0.2, 'weathercock stability'),
    'Cnp':  (-0.05, 0.05, 'typical'),
    'Cnr':  (-0.08, 0.3, 'yaw damping'),
    'Cnda': (0.0, 0.02, 'adverse yaw'),
    'Cndr': (-0.03, 0.1, 'larger rudder PWM yaws left'),
    'kNt':  (0.0, 0.005, 'propeller, N m per V^2'),
}
# physical sign and range limits (stability, damping, positive thrust, the
# servo directions above); the fit never leaves them
BOUNDS = {
    'CL0': (-0.5, 1.0), 'CLa': (3.5, 8.0), 'CDp': (0.015, 0.15), 'kT1': (0.0, 0.2), 'kT2': (-0.1, 0.05),
    'CYb': (-2.0, 0.0), 'Clb': (-0.5, 0.05), 'Clp': (-2.0, 0.0), 'Clda': (-1.0, 0.0),
    'Cma': (-5.0, 0.0), 'Cmq': (-80.0, 0.0), 'Cmde': (0.0, 2.0),
    'Cnb': (0.0, 1.0), 'Cnr': (-2.0, 0.0), 'Cndr': (-1.0, 0.0),
}
# not identifiable from these flights (no excitation, or swamped by the
# autopilot's correlated inputs): kept at their priors
FIXED = ['CLq', 'CLde', 'CYp', 'CYr', 'CYda', 'Cldr', 'kLt', 'Cnda']

# output weights: residual = (simulated - recorded) / scale
SCALES = dict(rates=np.radians(3.0), angles=np.radians(2.0), velocity=0.5)


def inputs_of(rec, delay=0.0, params=P):
    s = rec.streams['telemetry']
    t = s.t
    n = lambda key: (s[key] - params.PWM_CENTER) / params.PWM_HALF_RANGE
    U = np.stack([n(params.ELEVATOR_SERVO), n(params.AILERON_SERVO), n(params.RUDDER_SERVO), s['throttle'], s['vbat']])
    if delay:
        U = np.stack([np.interp(t - delay, t, u) for u in U])
    W = np.stack([s['wind_north'], s['wind_east']])
    return U, W


def segments(recs, length=2.0, spacing=10.0, delay=0.0, params=P, starts=None):
    """windows of recorded flight: initial states, inputs, wind and recorded
    outputs, as arrays with the windows along the last axis"""
    X0, U, W, Y, A0 = [], [], [], [], []
    # laps differ in sample interval by ~0.3 % (16.2-16.3 ms); every window gets
    # the same number of samples and the mean interval is used for integration
    dts = [np.median(np.diff(r.streams['telemetry'].t)) for r in recs]
    dt = float(np.mean(dts))
    K = int(round(length / dt)) + 1
    for rec in recs:
        s = rec.streams['telemetry']
        t = s.t
        Ur, Wr = inputs_of(rec, delay, params)
        Vg = np.hypot(s['v_north'], s['v_east'])
        idx = range(int(2.0 / dt), len(t) - K, int(round(spacing / dt))) if starts is None else \
            [int(np.searchsorted(t, ts)) for ts in starts if np.searchsorted(t, ts) < len(t) - K]
        for i0 in idx:
            sl = slice(i0, i0 + K)
            if starts is None and (Vg[sl].min() < 6 or np.abs(s['phi'][sl]).max() > np.radians(50)):
                continue
            X0.append(state_from_record(s['north'][i0], s['east'][i0], s['altitude'][i0], s['v_north'][i0], s['v_east'][i0],
                                        s['v_down'][i0], s['phi'][i0], s['theta'][i0], s['psi'][i0], s['p'][i0], s['q'][i0], s['r'][i0]))
            U.append(Ur[:, sl].T); W.append(Wr[:, sl].T)
            j = slice(max(i0 - 2, 0), i0 + 3)          # accelerometers: 5-sample mean around the start
            vg = np.array([s['v_north'][i0], s['v_east'][i0], s['v_down'][i0]])
            va = vg - np.array([s['wind_north'][i0], s['wind_east'][i0], 0.0])
            A0.append([np.mean(s['ay'][j]), np.mean(s['az'][j]), np.linalg.norm(va), Ur[0, i0],
                       s['p'][i0], s['q'][i0], s['r'][i0], s['phi'][i0], s['theta'][i0], s['psi'][i0], *vg])
            Y.append(np.stack([s[k][sl] for k in ('p', 'q', 'r', 'phi', 'theta', 'psi', 'v_north', 'v_east', 'v_down',
                                                   'north', 'east', 'altitude')]).T)
    return dict(x0=np.array(X0).T, U=np.moveaxis(np.array(U), 0, -1), W=np.moveaxis(np.array(W), 0, -1),
                Y=np.moveaxis(np.array(Y), 0, -1), dt=dt, a0=np.array(A0).T)


def window_wind(k, seg, params=P):
    """3D wind for every window, held for the window: INAV wind plus the gust
    seen by the accelerometers at the start (only data available at the start)"""
    ay, az, Va, de, p, q, r, phi, th, psi, vn, ve, vd = seg['a0']
    R = _R(euler_to_quat(phi, th, psi))
    w, _, _ = gust_initialisation(k, params, Va, de, p, q, r, None, ay, az, R, np.array([vn, ve, vd]))
    return np.broadcast_to(w[None], (seg['U'].shape[0],) + w.shape)


def simulate(coeffs, seg, gusts=True, substeps=1):
    W = window_wind(coeffs, seg) if gusts else seg['W']
    return RangerModel(coeffs).rollout(seg['x0'], seg['U'], W, seg['dt'], substeps=substeps)


def outputs(X):
    """(K, 13, n) states -> (K, 12, n) outputs comparable with segments()['Y']"""
    phi, th, psi = quat_to_euler(np.moveaxis(X[:, 6:10], 1, 0))
    e0, e1, e2, e3 = [X[:, 6 + i] for i in range(4)]
    u, v, w = X[:, 3], X[:, 4], X[:, 5]
    vn = (e1 ** 2 + e0 ** 2 - e2 ** 2 - e3 ** 2) * u + 2 * (e1 * e2 - e3 * e0) * v + 2 * (e1 * e3 + e2 * e0) * w
    ve = 2 * (e1 * e2 + e3 * e0) * u + (e2 ** 2 + e0 ** 2 - e1 ** 2 - e3 ** 2) * v + 2 * (e2 * e3 - e1 * e0) * w
    vd = 2 * (e1 * e3 - e2 * e0) * u + 2 * (e2 * e3 + e1 * e0) * v + (e3 ** 2 + e0 ** 2 - e1 ** 2 - e2 ** 2) * w
    return np.stack([X[:, 10], X[:, 11], X[:, 12], phi, th, psi, vn, ve, vd, X[:, 0], X[:, 1], -X[:, 2]], axis=1)


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def output_errors(Ysim, Y):
    """residuals of rates, attitude and velocity, scaled (K, 9, n)"""
    e = Ysim[:, :9] - Y[:, :9]
    e[:, 3:6] = wrap(e[:, 3:6])
    sc = np.array([SCALES['rates']] * 3 + [SCALES['angles']] * 3 + [SCALES['velocity']] * 3)
    return e / sc[None, :, None]


def fit(seg, free=None, max_nfev=60, verbose=0, start=None):
    free = free or [k for k in COEFFS if k not in FIXED]
    x_prior = np.array([PRIORS[k][0] for k in free])
    sig = np.array([PRIORS[k][1] for k in free])
    fixed = {k: PRIORS[k][0] for k in COEFFS}
    n_out = None

    def res(z):
        nonlocal n_out
        c = dict(fixed); c.update(zip(free, x_prior + sig * z))
        X = simulate(c, seg)
        e = output_errors(outputs(X), seg['Y'])[1::2]          # every other sample is plenty
        e = np.nan_to_num(e, nan=50.0, posinf=50.0, neginf=-50.0)
        n_out = e.size
        # mean square over the data has weight 1; the prior counts like one window
        w = 1.0 / np.sqrt(e.shape[0] * e.shape[1])
        return np.concatenate((w * e.ravel(), z * np.sqrt(1.0 / seg['x0'].shape[1])))

    lo = np.array([(BOUNDS.get(k, (-np.inf, np.inf))[0] - x_prior[i]) / sig[i] for i, k in enumerate(free)])
    hi = np.array([(BOUNDS.get(k, (-np.inf, np.inf))[1] - x_prior[i]) / sig[i] for i, k in enumerate(free)])
    z0 = np.zeros(len(free)) if start is None else np.array([(start[k] - x_prior[i]) / sig[i] for i, k in enumerate(free)])
    z0 = np.clip(z0, lo + 1e-6, hi - 1e-6)
    sol = least_squares(res, z0, bounds=(lo, hi), method='trf', x_scale=1.0, max_nfev=max_nfev, verbose=verbose)
    c = dict(fixed); c.update(zip(free, x_prior + sig * sol.x))
    moved = {k: float(z) for k, z in zip(free, sol.x)}
    return c, dict(cost=float(sol.cost), nfev=int(sol.nfev), moved_in_prior_sd=moved, status=int(sol.status))


def save(coeffs, info, path=P.IDENTIFIED_FILE):
    with open(path, 'w') as f:
        json.dump(dict(coefficients={k: float(v) for k, v in coeffs.items()}, priors={k: list(v) for k, v in PRIORS.items()},
                       identification=info,
                       note='identified on the development laps only (flight_data/ranger_split.json)'), f, indent=1)

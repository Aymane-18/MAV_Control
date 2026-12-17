"""
ranger_dynamics
    - chapter 19: 6-DOF model of the Volantex Ranger 2400, driven by the
      logged inputs (servo PWM, motor command, battery voltage) and the logged
      wind. The equations are the book's: rigid body (eqs 3.14-3.17), lift with
      stall blending and induced drag (4.9-4.11), and linear side force and
      moment coefficients (4.12-4.15); the propeller (a pusher) is
          T = kT1 (V_bat d_t)^2 + kT2 (V_bat d_t) Va
      and its torque and thrust line add (V_bat d_t)^2 terms to the moments.

    Everything works on arrays, so many flight segments are integrated at once
    (state shape (13, n)). Surfaces are normalised servo commands
    (PWM - 1500) / 500, signed as logged.

    state x (13): north, east, down, u, v, w, e0, e1, e2, e3, p, q, r
"""
import numpy as np
import parameters.ranger2400_parameters as P

COEFFS = ['CL0', 'CLa', 'CLq', 'CLde', 'CDp', 'kT1', 'kT2',
          'CY0', 'CYb', 'CYp', 'CYr', 'CYda', 'CYdr',
          'Cl0', 'Clb', 'Clp', 'Clr', 'Clda', 'Cldr', 'kLt',
          'Cm0', 'Cma', 'Cmq', 'Cmde', 'kMt',
          'Cn0', 'Cnb', 'Cnp', 'Cnr', 'Cnda', 'Cndr', 'kNt']


def euler_to_quat(phi, theta, psi):
    cp, sp = np.cos(phi / 2), np.sin(phi / 2)
    ct, st = np.cos(theta / 2), np.sin(theta / 2)
    cs, ss = np.cos(psi / 2), np.sin(psi / 2)
    return np.array([cp * ct * cs + sp * st * ss, sp * ct * cs - cp * st * ss,
                     cp * st * cs + sp * ct * ss, cp * ct * ss - sp * st * cs])


def quat_to_euler(e):
    e0, e1, e2, e3 = e
    phi = np.arctan2(2 * (e0 * e1 + e2 * e3), e0 ** 2 + e3 ** 2 - e1 ** 2 - e2 ** 2)
    theta = np.arcsin(np.clip(2 * (e0 * e2 - e1 * e3), -1, 1))
    psi = np.arctan2(2 * (e0 * e3 + e1 * e2), e0 ** 2 + e1 ** 2 - e2 ** 2 - e3 ** 2)
    return phi, theta, psi


def _R(e):
    e0, e1, e2, e3 = e
    return ((e1 ** 2 + e0 ** 2 - e2 ** 2 - e3 ** 2, 2 * (e1 * e2 - e3 * e0), 2 * (e1 * e3 + e2 * e0)),
            (2 * (e1 * e2 + e3 * e0), e2 ** 2 + e0 ** 2 - e1 ** 2 - e3 ** 2, 2 * (e2 * e3 - e1 * e0)),
            (2 * (e1 * e3 - e2 * e0), 2 * (e2 * e3 + e1 * e0), e3 ** 2 + e0 ** 2 - e1 ** 2 - e2 ** 2))


def gust_initialisation(k, params, Va, de, p, q, r, ax_unused, ay, az, R_rows, v_ground):
    """angle of attack and sideslip from the accelerometers (they measure lift
    and side force), and the air velocity they imply. Returns the 3D wind
    (north, east, down) that makes the recorded ground velocity and that air
    velocity consistent: the INAV horizontal wind plus the gust at this moment."""
    qS = 0.5 * params.rho * Va ** 2 * params.S_wing
    qh, ph, rh = params.c * q / (2 * Va), params.b * p / (2 * Va), params.b * r / (2 * Va)
    CL_meas = -params.mass * az / qS
    alpha = (CL_meas - k['CL0'] - k['CLq'] * qh - k['CLde'] * de) / k['CLa']
    alpha = np.clip(alpha, -0.2, 0.25)
    CY_meas = params.mass * ay / qS
    CYb = k['CYb'] if abs(k['CYb']) > 0.05 else -0.05
    beta = np.clip((CY_meas - k['CY0'] - k['CYp'] * ph - k['CYr'] * rh) / CYb, -0.2, 0.2)
    v_air_body = Va * np.array([np.cos(alpha) * np.cos(beta), np.sin(beta), np.sin(alpha) * np.cos(beta)])
    (r00, r01, r02), (r10, r11, r12), (r20, r21, r22) = R_rows
    a = v_air_body
    v_air = np.array([r00 * a[0] + r01 * a[1] + r02 * a[2], r10 * a[0] + r11 * a[1] + r12 * a[2], r20 * a[0] + r21 * a[1] + r22 * a[2]])
    return np.asarray(v_ground) - v_air, alpha, beta


def state_from_record(north, east, alt, vn, ve, vd, phi, theta, psi, p, q, r):
    """13-state(s) from recorded quantities (inertial velocity -> body)"""
    e = euler_to_quat(phi, theta, psi)
    R = _R(e)
    u = R[0][0] * vn + R[1][0] * ve + R[2][0] * vd
    v = R[0][1] * vn + R[1][1] * ve + R[2][1] * vd
    w = R[0][2] * vn + R[1][2] * ve + R[2][2] * vd
    return np.array([north, east, -np.asarray(alt), u, v, w, *e, p, q, r], dtype=float)


class RangerModel:
    def __init__(self, coeffs, params=P):
        self.k = {name: float(coeffs.get(name, 0.0)) for name in COEFFS}
        self.k['k_ind'] = float(coeffs.get('k_ind', 1.0 / (np.pi * params.e * params.AR)))
        self.P = params
        J = params
        G = J.Jx * J.Jz - J.Jxz ** 2
        self.G = (J.Jxz * (J.Jx - J.Jy + J.Jz) / G, (J.Jz * (J.Jz - J.Jy) + J.Jxz ** 2) / G, J.Jz / G,
                  J.Jxz / G, (J.Jz - J.Jx) / J.Jy, J.Jxz / J.Jy, ((J.Jx - J.Jy) * J.Jx + J.Jxz ** 2) / G, J.Jx / G)

    def air_data(self, x, wind):
        """wind: (north, east) or (north, east, down) velocity of the air"""
        R = _R(x[6:10])
        wn, we = wind[0], wind[1]
        wd = wind[2] if len(wind) > 2 else 0.0
        ur = x[3] - (R[0][0] * wn + R[1][0] * we + R[2][0] * wd)
        vr = x[4] - (R[0][1] * wn + R[1][1] * we + R[2][1] * wd)
        wr = x[5] - (R[0][2] * wn + R[1][2] * we + R[2][2] * wd)
        Va = np.maximum(np.sqrt(ur ** 2 + vr ** 2 + wr ** 2), 1.0)
        return R, Va, np.arctan2(wr, ur), np.arcsin(np.clip(vr / Va, -1, 1))

    def deriv(self, x, u, wind, ext=None):
        """ext (optional, chapter 21): dict with 'mass' (n,) total mass in kg,
        'F' (3, n) and 'M' (3, n) extra force and moment in the body frame
        about the centre of gravity (e.g. from a water jet). The extra mass is
        assumed to sit on the centre of gravity, so the inertia is unchanged."""
        k, Pp = self.k, self.P
        de, da, dr, dt, vb = u
        R, Va, al, be = self.air_data(x, wind)
        p, q, r = x[10], x[11], x[12]
        qbar = 0.5 * Pp.rho * Va ** 2
        ph, qh, rh = Pp.b * p / (2 * Va), Pp.c * q / (2 * Va), Pp.b * r / (2 * Va)
        CL_lin = k['CL0'] + k['CLa'] * al
        en = np.exp(np.clip(-Pp.M * (al - Pp.alpha0), -50, 50))
        ep = np.exp(np.clip(Pp.M * (al + Pp.alpha0), -50, 50))
        sig = (1 + en + ep) / ((1 + en) * (1 + ep))
        CL = (1 - sig) * CL_lin + sig * 2 * np.sign(al) * np.sin(al) ** 2 * np.cos(al) + k['CLq'] * qh + k['CLde'] * de
        CD = k['CDp'] + k['k_ind'] * CL_lin ** 2
        ca, sa = np.cos(al), np.sin(al)
        qS = qbar * Pp.S_wing
        Vd = vb * dt
        T = k['kT1'] * Vd ** 2 + k['kT2'] * Vd * Va
        m = Pp.mass if ext is None else ext['mass']
        mg = m * Pp.gravity
        Fx = qS * (-CD * ca + CL * sa) + T + R[2][0] * mg
        Fy = qS * (k['CY0'] + k['CYb'] * be + k['CYp'] * ph + k['CYr'] * rh + k['CYda'] * da + k['CYdr'] * dr) + R[2][1] * mg
        Fz = qS * (-CD * sa - CL * ca) + R[2][2] * mg
        L = qS * Pp.b * (k['Cl0'] + k['Clb'] * be + k['Clp'] * ph + k['Clr'] * rh + k['Clda'] * da + k['Cldr'] * dr) + k['kLt'] * Vd ** 2
        M = qS * Pp.c * (k['Cm0'] + k['Cma'] * al + k['Cmq'] * qh + k['Cmde'] * de) + k['kMt'] * Vd ** 2
        N = qS * Pp.b * (k['Cn0'] + k['Cnb'] * be + k['Cnp'] * ph + k['Cnr'] * rh + k['Cnda'] * da + k['Cndr'] * dr) + k['kNt'] * Vd ** 2
        if ext is not None:
            Fx, Fy, Fz = Fx + ext['F'][0], Fy + ext['F'][1], Fz + ext['F'][2]
            L, M, N = L + ext['M'][0], M + ext['M'][1], N + ext['M'][2]
        uu, vv, ww = x[3], x[4], x[5]
        e0, e1, e2, e3 = x[6], x[7], x[8], x[9]
        G1, G2, G3, G4, G5, G6, G7, G8 = self.G
        return np.array([
            R[0][0] * uu + R[0][1] * vv + R[0][2] * ww,
            R[1][0] * uu + R[1][1] * vv + R[1][2] * ww,
            R[2][0] * uu + R[2][1] * vv + R[2][2] * ww,
            r * vv - q * ww + Fx / m,
            p * ww - r * uu + Fy / m,
            q * uu - p * vv + Fz / m,
            0.5 * (-p * e1 - q * e2 - r * e3),
            0.5 * (p * e0 + r * e2 - q * e3),
            0.5 * (q * e0 - r * e1 + p * e3),
            0.5 * (r * e0 + q * e1 - p * e2),
            G1 * p * q - G2 * q * r + G3 * L + G4 * N,
            G5 * p * r - G6 * (p ** 2 - r ** 2) + M / Pp.Jy,
            G7 * p * q - G1 * q * r + G4 * L + G8 * N])

    def rollout(self, x0, U, W, dt, substeps=1):
        """x0 (13, n) initial states; U (K, 5, n) inputs and W (K, 2 or 3, n) wind at
        K sample times dt apart (linear in between). Returns (K, 13, n)."""
        x = np.array(x0, float)
        K = U.shape[0]
        out = np.empty((K,) + x.shape)
        out[0] = x
        h = dt / substeps
        for i in range(K - 1):
            for s_ in range(substeps):
                a0, a1, a2 = s_ / substeps, (s_ + 0.5) / substeps, (s_ + 1) / substeps
                u0, um, u1 = [(1 - a) * U[i] + a * U[i + 1] for a in (a0, a1, a2)]
                w0, wm, w1 = [(1 - a) * W[i] + a * W[i + 1] for a in (a0, a1, a2)]
                k1 = self.deriv(x, u0, w0)
                k2 = self.deriv(x + h / 2 * k1, um, wm)
                k3 = self.deriv(x + h / 2 * k2, um, wm)
                k4 = self.deriv(x + h * k3, u1, w1)
                x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
                x[6:10] /= np.sqrt((x[6:10] ** 2).sum(axis=0))
            out[i + 1] = x
        return out

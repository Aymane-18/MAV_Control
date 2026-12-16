"""
package_dynamics
    - chapter 17: a package dropped from an aircraft

    Point mass with quadratic air drag relative to the moving air:
        m dv/dt = m g e_down - 1/2 rho Cd A |v - w| (v - w)
    with w the wind (steady + gusts). A dense 4 kg box of 0.3 m has a
    terminal speed of about 26 m/s, so drag matters over a few seconds of
    fall; a lighter box would be pushed about twice as far by gusts.

    predict_impact() integrates the same model with the steady wind only
    (gusts cannot be known in advance): it is the aircraft's bomb sight.
"""
import numpy as np

GRAVITY = 9.81
RHO = 1.2682


class Package:
    def __init__(self, mass=4.0, side=0.3, Cd=1.05):
        self.mass = mass
        self.CdA = Cd * side * side
        self.p = np.zeros(3)          # NED position (m)
        self.v = np.zeros(3)          # NED velocity (m/s)
        self.status = 'carried'       # carried, falling, in_bed, ground, building
        self.trail = []
        self.t_release = None
        self.result = None            # dict with the outcome

    def position_ned(self):
        return self.p

    def release(self, p_ned, v_ned, t):
        self.p = np.array(p_ned, float)
        self.v = np.array(v_ned, float)
        self.status = 'falling'
        self.t_release = t
        self.trail = [self.p.copy()]

    @staticmethod
    def accel(v, wind, mass, CdA):
        vr = v - wind
        return np.array([0., 0., GRAVITY]) - 0.5 * RHO * CdA / mass * np.linalg.norm(vr) * vr

    def step(self, dt, wind_ned):
        # RK4 on (p, v)
        a = lambda v: self.accel(v, wind_ned, self.mass, self.CdA)
        k1v = a(self.v);                k1p = self.v
        k2v = a(self.v + dt / 2 * k1v); k2p = self.v + dt / 2 * k1v
        k3v = a(self.v + dt / 2 * k2v); k3p = self.v + dt / 2 * k2v
        k4v = a(self.v + dt * k3v);     k4p = self.v + dt * k3v
        self.p = self.p + dt / 6 * (k1p + 2 * k2p + 2 * k3p + k4p)
        self.v = self.v + dt / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)


def predict_impact(p_ned, v_ned, wind_ned, z_target_up=0.0, mass=4.0, side=0.3, Cd=1.05, dt=0.02):
    """where (north, east) and after how long a package released at p_ned with
    velocity v_ned comes down to the height z_target_up (m above ground)"""
    pk = Package(mass, side, Cd)
    pk.p = np.array(p_ned, float); pk.v = np.array(v_ned, float)
    t = 0.0
    if -pk.p[2] <= z_target_up:
        return pk.p[0:2].copy(), 0.0
    while -pk.p[2] > z_target_up and t < 30.0:
        p_prev = pk.p.copy()
        pk.step(dt, wind_ned)
        t += dt
    # interpolate the crossing of the target height
    h0, h1 = -p_prev[2], -pk.p[2]
    f = (h0 - z_target_up) / max(h0 - h1, 1e-9)
    p = p_prev + f * (pk.p - p_prev)
    return p[0:2], t - dt + f * dt

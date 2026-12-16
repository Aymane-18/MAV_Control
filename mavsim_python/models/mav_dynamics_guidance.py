"""
mav_dynamics_guidance
    - chapter 9: the guidance model, eq. (9.18) of Beard & McLain

    A low-order kinematic model of the aircraft *together with its
    autopilot*: it responds to the same course, altitude and airspeed
    commands as the six-DOF model, several times faster to simulate.
    Use it to design and debug path following (chapters 10-11) before
    flying the full model.

    state x = [pn, pe, chi, chi_dot, h, h_dot, Va]
        pn_dot  = Va cos(psi) + wn            pe_dot = Va sin(psi) + we
        chi_ddot = b_chidot (chidot_c - chi_dot) + b_chi (chi_c - chi)
        h_ddot   = b_hdot (hdot_c - h_dot) + b_h (h_c - h)
        Va_dot   = b_Va (Va_c - Va)
    with the heading psi from the course and the wind (wind triangle).
    The course coefficients come from the autopilot's design bandwidth
    (control_parameters.py); airspeed and altitude were fitted to the
    six-DOF step responses (the altitude loop responds faster than its
    design bandwidth). The turn rate is limited by the autopilot's 30 deg
    bank limit and the climb rate to 9 m/s.

    Same interface as the six-DOF models: update(autopilot_commands, wind)
    and true_state (MsgState).
"""
import numpy as np
import parameters.aerosonde_parameters as MAV
import parameters.control_parameters as AP
from message_types.msg_state import MsgState
from tools.wrap import wrap


class MavDynamics:
    # b_Va, hdot_max and wn_h were fitted to step responses of the six-DOF model
    # with the autopilot (see launch_files/chap09/mavsim_chap9.py)
    def __init__(self, Ts, b_Va=0.55, hdot_max=9.0, phi_max=np.radians(30), wn_h=0.7):
        self._ts = Ts
        self.b_chi = AP.wn_course**2
        self.b_chidot = 2 * AP.zeta_course * AP.wn_course
        wn_h = AP.wn_altitude if wn_h is None else wn_h
        self.b_h = wn_h**2
        self.b_hdot = 2 * AP.zeta_altitude * wn_h
        self.b_Va = b_Va
        self.hdot_max = hdot_max
        self.phi_max = phi_max
        self._state = np.array([[MAV.north0], [MAV.east0], [MAV.psi0], [0.], [-MAV.down0], [0.], [MAV.Va0]])
        self._wind = np.zeros(3)
        self.true_state = MsgState()
        self._update_true_state()

    def update(self, cmd, wind=np.zeros((6, 1))):
        # steady wind (inertial) plus the horizontal part of the gust
        self._wind = np.array([wind.item(0) + wind.item(3), wind.item(1) + wind.item(4), wind.item(2)])
        x = self._state
        k1 = self._f(x, cmd); k2 = self._f(x + self._ts / 2 * k1, cmd)
        k3 = self._f(x + self._ts / 2 * k2, cmd); k4 = self._f(x + self._ts * k3, cmd)
        self._state = x + self._ts / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        self._update_true_state()

    def _heading(self, chi, Va):
        wn, we = self._wind[0], self._wind[1]
        s = np.clip((-wn * np.sin(chi) + we * np.cos(chi)) / max(Va, 1.0), -1, 1)
        return chi - np.arcsin(s)

    def _f(self, x, cmd):
        pn, pe, chi, chid, h, hd, Va = x.flatten()
        psi = self._heading(chi, Va)
        Vg = np.hypot(Va * np.cos(psi) + self._wind[0], Va * np.sin(psi) + self._wind[1])
        # course: second order about the commanded course, the roll feedforward
        # adding the turn rate it asks for; turn rate limited by the bank limit
        chid_c = MAV.gravity / max(Vg, 1.0) * np.tan(cmd.phi_feedforward)
        chi_c = wrap(cmd.course_command, chi)
        chidd = self.b_chidot * (chid_c - chid) + self.b_chi * (chi_c - chi)
        chid_max = MAV.gravity / max(Vg, 1.0) * np.tan(self.phi_max)
        if (chid >= chid_max and chidd > 0) or (chid <= -chid_max and chidd < 0):
            chidd = 0.0
        # altitude: second order, climb rate limited
        hdd = self.b_hdot * (0.0 - hd) + self.b_h * (cmd.altitude_command - h)
        if (hd >= self.hdot_max and hdd > 0) or (hd <= -self.hdot_max and hdd < 0):
            hdd = 0.0
        Vad = self.b_Va * (cmd.airspeed_command - Va)
        return np.array([[Va * np.cos(psi) + self._wind[0]], [Va * np.sin(psi) + self._wind[1]],
                         [chid], [chidd], [hd], [hdd], [Vad]])

    def _update_true_state(self):
        pn, pe, chi, chid, h, hd, Va = self._state.flatten()
        psi = self._heading(chi, Va)
        vn, ve = Va * np.cos(psi) + self._wind[0], Va * np.sin(psi) + self._wind[1]
        s = self.true_state
        s.north, s.east, s.altitude = pn, pe, h
        s.Va, s.chi, s.psi = Va, chi, psi
        s.Vg = np.hypot(vn, ve)
        s.gamma = np.arcsin(np.clip(hd / max(s.Vg, 1.0), -1, 1))
        s.theta = s.gamma                     # no angle of attack in this model
        s.phi = np.arctan(s.Vg * chid / MAV.gravity)   # bank of a coordinated turn
        s.alpha = s.beta = 0.0
        s.p = s.q = 0.0
        s.r = chid
        s.wn, s.we = self._wind[0], self._wind[1]
        s.camera_az = s.camera_el = 0.0

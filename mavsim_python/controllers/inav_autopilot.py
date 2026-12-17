"""
inav_autopilot
    - chapter 19 (closed loop): the INAV 7.1 fixed-wing waypoint autopilot of the IDF_DS
      flights, rebuilt from what its own logs show. Every layer was identified
      on the development laps from the logged setpoints and PID terms, where it
      is reproduced almost exactly (correlations 0.99-1.00 unless noted):

      navigation  - target heading = bearing from the aircraft to the active
                    waypoint; the next waypoint becomes active within 50 m
                  - altitude target moves linearly with the distance still to
                    go, from the altitude at the start of the leg to the
                    waypoint altitude
                  - roll command (deg)  = 0.09 x clip(5.48 e + I, +-350),
                    e = target heading - ground course (deg), I' = 0.21 e
                  - pitch command (deg) = 0.06 x clip(24.45 dh - 6.82 hdot + I, -150, 200),
                    I' = 4.9 dh; both integrators stop while their output
                    is saturated (anti-windup, seen in the logs)
                  - motor (us) = cruise + 16.4 x pitch command (1 s low-pass),
                    clipped to 1200-1700; cruise is taken at the start
      angle loop  - rate setpoint = 2.95 x roll error, 3.11 x pitch error (deg/s)
                  - yaw rate setpoint = -0.34 g tan(phi) / Vg, +-25 deg/s
                    (turn assist; only partly reproduced, corr 0.67)
      rate loop   - out = P (sp - gyro) + I + F sp; P 0.474 / 0.457 / 1.56,
                    I 0.79 / 1.34 / 0 (limit 165), F 1.62 / 2.62 / 8.50; no D
      mixer       - aileron = 1500 - out_roll, elevator = 1500 - out_pitch,
                    rudder = 1500 + out_yaw (us)

    INAV's axes: front-left-up rates, pitch positive nose down. Everything
    works on arrays (one entry per simulated aircraft).
"""
import numpy as np

G = 9.81
GAINS = dict(
    wp_radius=50.0,
    pos_P=5.48, pos_I=0.21, pos_out=350.0, pos_I_lim=60.0, roll_per_unit=0.09,
    alt_P=24.45, alt_D=-6.82, alt_I=4.9, alt_out=(-150.0, 200.0), alt_I_lim=200.0, pitch_per_unit=0.06,
    pitch2thr=16.4, thr_tau=1.0, motor_lim=(1200.0, 1700.0), motor_range=(1042.0, 1850.0),
    angle_P=(2.95, 3.11), rate_lim=(180.0, 90.0), yaw_assist=-0.34, yaw_lim=25.0,
    rate_P=(0.474, 0.457, 1.56), rate_I=(0.79, 1.34, 0.0), rate_F=(1.62, 2.62, 8.50), rate_I_lim=165.0,
    pid_sum_lim=(500.0, 500.0, 350.0),
)


def _wrap180(a):
    return (a + 180.0) % 360.0 - 180.0


class InavAutopilot:
    def __init__(self, waypoints, wp_index, leg_slope, I_rate, I_pos, I_alt, thr_lp, cruise, gains=GAINS):
        """waypoints (M, 3) north, east, altitude; per aircraft (arrays of n):
        active waypoint index, altitude-target slope (m per m of distance to go),
        integrators, throttle low-pass state and cruise motor value"""
        self.g = gains
        self.W = np.asarray(waypoints, float)
        self.wp = np.array(wp_index, int)
        self.slope = np.array(leg_slope, float)
        self.I_rate = np.array(I_rate, float)          # (2, n): roll, pitch
        self.I_pos = np.array(I_pos, float)
        self.I_alt = np.array(I_alt, float)
        self.thr_lp = np.array(thr_lp, float)
        self.cruise = np.array(cruise, float)

    def targets(self, north, east):
        w = self.W[self.wp]
        return w[:, 0], w[:, 1], w[:, 2], np.hypot(w[:, 0] - north, w[:, 1] - east)

    def update(self, st, dt):
        """st: dict of arrays (north, east, alt, vn, ve, vd, phi, theta, psi, p, q, r);
        returns surface commands (normalised), motor command (0-1) and a log dict"""
        g = self.g
        n_, e_, h = st['north'], st['east'], st['alt']
        # ---- waypoint switching and targets
        tn, te, th_wp, dist = self.targets(n_, e_)
        switch = dist < g['wp_radius']
        if np.any(switch):
            self.wp = np.where(switch, (self.wp + 1) % len(self.W), self.wp)
            tn, te, th_wp, dist2 = self.targets(n_, e_)
            new_slope = (h - th_wp) / np.maximum(dist2, 1.0)
            self.slope = np.where(switch, new_slope, self.slope)
            dist = np.where(switch, dist2, dist)
        h_tgt = th_wp + self.slope * dist
        # ---- heading -> roll command
        bearing = np.degrees(np.arctan2(te - e_, tn - n_))
        course = np.degrees(np.arctan2(st['ve'], st['vn']))
        err = _wrap180(bearing - course)
        raw = g['pos_P'] * err + self.I_pos
        free = np.abs(raw) < g['pos_out']                        # anti-windup: frozen while saturated
        self.I_pos = np.where(free, np.clip(self.I_pos + g['pos_I'] * err * dt, -g['pos_I_lim'], g['pos_I_lim']), self.I_pos)
        roll_cmd = g['roll_per_unit'] * np.clip(raw, -g['pos_out'], g['pos_out'])
        # ---- altitude -> pitch command
        dh = h_tgt - h
        hdot = -st['vd']
        raw = g['alt_P'] * dh + g['alt_D'] * hdot + self.I_alt
        free = (raw > g['alt_out'][0]) & (raw < g['alt_out'][1])  # anti-windup: frozen while saturated
        self.I_alt = np.where(free, np.clip(self.I_alt + g['alt_I'] * dh * dt, -g['alt_I_lim'], g['alt_I_lim']), self.I_alt)
        alt_out = np.clip(raw, *g['alt_out'])
        pitch_cmd = g['pitch_per_unit'] * alt_out               # deg, nose up
        # ---- throttle
        a = dt / (g['thr_tau'] + dt)
        self.thr_lp = self.thr_lp + a * (pitch_cmd - self.thr_lp)
        motor = np.clip(self.cruise + g['pitch2thr'] * self.thr_lp, *g['motor_lim'])
        d_t = (motor - g['motor_range'][0]) / (g['motor_range'][1] - g['motor_range'][0])
        # ---- angle loop (INAV axes)
        roll, pitch_inav = np.degrees(st['phi']), -np.degrees(st['theta'])
        sp0 = np.clip(g['angle_P'][0] * (roll_cmd - roll), -g['rate_lim'][0], g['rate_lim'][0])
        sp1 = np.clip(g['angle_P'][1] * (-pitch_cmd - pitch_inav), -g['rate_lim'][1], g['rate_lim'][1])
        Vg = np.maximum(np.hypot(st['vn'], st['ve']), 5.0)
        sp2 = np.clip(g['yaw_assist'] * np.degrees(G * np.tan(st['phi']) / Vg), -g['yaw_lim'], g['yaw_lim'])
        # ---- rate loop (gyro in INAV axes, deg/s)
        gyro = (np.degrees(st['p']), -np.degrees(st['q']), -np.degrees(st['r']))
        out = []
        for ax, sp in enumerate((sp0, sp1, sp2)):
            e = sp - gyro[ax]
            if ax < 2:
                self.I_rate[ax] = np.clip(self.I_rate[ax] + g['rate_I'][ax] * e * dt, -g['rate_I_lim'], g['rate_I_lim'])
                I = self.I_rate[ax]
            else:
                I = 0.0
            out.append(np.clip(g['rate_P'][ax] * e + I + g['rate_F'][ax] * sp, -g['pid_sum_lim'][ax], g['pid_sum_lim'][ax]))
        # ---- mixer (servo PWM) -> normalised surfaces as logged
        ail, ele, rud = 1500.0 - out[0], 1500.0 - out[1], 1500.0 + out[2]
        surf = [(np.clip(x, 1000.0, 2000.0) - 1500.0) / 500.0 for x in (ele, ail, rud)]
        return surf, d_t, dict(roll_cmd=roll_cmd, pitch_cmd=pitch_cmd, h_tgt=h_tgt, motor=motor, wp=self.wp.copy(),
                               rate_sp=(sp0, sp1, sp2), pid_sum=tuple(out))

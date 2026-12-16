"""
landing_controller
    - guidance for landing on a moving ground target

    Lateral:  fly toward the predicted intercept point, i.e. where the target
              will be when the MAV gets there (target assumed to keep its
              current velocity over the time to go).
    Vertical: glide slope tied to the distance left to the intercept point,
              so the altitude command reaches the ground exactly at the
              target. The command may only come down at a limited rate; if
              the MAV is too high or overshoots, the distance grows again,
              the command climbs back up and the MAV makes another pass.
"""
import numpy as np
import subprocess
import sys
from message_types.msg_autopilot import MsgAutopilot


class LandingController:
    def __init__(self, R_land=400.0, Va_approach=25.0, Va_final=20.0,
                 glide_angle=np.radians(12), max_descent_rate=5.0,
                 h_max=200.0, capture_radius=5.0, Ts=0.01):
        self.R_land = R_land                  # start landing within this horizontal range (m);
                                              # the target orbit is about 350 m
        self.Va_approach = Va_approach        # airspeed while far away (m/s)
        self.Va_final = Va_final              # airspeed on short final (m/s)
        self.R_final = 300.0                  # short final starts at this distance to go (m)
        self.tan_glide = np.tan(glide_angle)  # glide slope to the intercept point
        self.tan_glide_max = np.tan(np.radians(15))  # steepest slope a pass may need
        self.h_go_around = 30.0               # altitude for re-attacking after a missed pass (m)
        self.h_commit = 8.0                   # below this height the landing is committed (m)
        self.go_around = False
        self.max_descent_rate = max_descent_rate  # max rate the altitude command comes down (m/s)
        self.h_max = h_max                    # never command above this altitude (m)
        self.capture_radius = capture_radius  # touchdown within this distance counts as landed (m)
        self.Ts = Ts
        self.landing_mode = False
        self.landed = False
        self.miss_distance = None
        self.popup_shown = False
        self._h_cmd = None
        self.cmd = MsgAutopilot()

    def update(self, mav, target_position, target_velocity=None):
        if target_velocity is None:
            target_velocity = np.zeros((3, 1))
        p_m = np.array([mav.north, mav.east])
        p_t = np.array([target_position.item(0), target_position.item(1)])
        v_t = np.array([target_velocity.item(0), target_velocity.item(1)])
        r = p_t - p_m
        distance_2d = np.linalg.norm(r)

        if distance_2d < self.R_land:
            self.landing_mode = True
        if not self.landing_mode:
            return None  # keep following path
        if self._h_cmd is None:
            self._h_cmd = mav.altitude

        # touchdown
        if mav.altitude <= -target_position.item(2) + 0.5:
            if self.miss_distance is None:
                self.miss_distance = distance_2d
                self.landed = distance_2d <= self.capture_radius
                self._report()

        # ---- lateral: aim at the predicted intercept point
        Vg = max(mav.Vg, 1.0)
        t_go = intercept_time(r, v_t, Vg)
        aim = p_t + v_t * t_go
        to_aim = aim - p_m
        distance_to_go = np.linalg.norm(to_aim)
        self.cmd.course_command = np.arctan2(to_aim[1], to_aim[0])
        self.cmd.phi_feedforward = 0.0

        # ---- vertical: glide slope to the intercept point, rate limited on the way down
        h_ground = -target_position.item(2)
        h_glide = h_ground + distance_to_go * self.tan_glide
        # can this pass still end on the target? the target must be ahead and the
        # MAV low enough to get down within the steepest allowed slope
        bearing = np.arctan2(to_aim[1], to_aim[0]) - mav.chi
        target_ahead = np.cos(bearing) > 0.5
        low_enough = mav.altitude - h_ground <= distance_to_go * self.tan_glide_max + 3.0
        # below the commit height a go-around can no longer stop the descent,
        # so keep steering at the target instead
        committed = mav.altitude - h_ground < self.h_commit
        self.go_around = not (target_ahead and low_enough) and not committed
        h_next = self._h_cmd - self.max_descent_rate * self.Ts
        if self.go_around:
            # come down to (or climb back to) a safe altitude and re-attack
            self._h_cmd = max(h_next, h_ground + self.h_go_around)
        elif committed:
            # never climb once committed: finish the descent now
            self._h_cmd = min(self._h_cmd, max(h_glide, h_next))
        else:
            self._h_cmd = max(h_glide, h_next)
        self._h_cmd = min(self._h_cmd, self.h_max)
        self.cmd.altitude_command = self._h_cmd

        # ---- airspeed: slow down on short final to cut the closing speed
        self.cmd.airspeed_command = self.Va_final if distance_to_go < self.R_final else self.Va_approach
        return self.cmd

    def _report(self):
        msg = (f"Landing done: touched down {self.miss_distance:.1f} m from the target"
               if self.landed else
               f"Missed the target by {self.miss_distance:.1f} m")
        print(f"[Landing] {msg}")
        if not self.popup_shown and sys.platform == 'darwin':
            self.popup_shown = True
            title = "Landing Complete" if self.landed else "Landing Missed"
            applescript = f'display dialog "{msg}" with title "{title}" with icon note buttons {{"OK"}}'
            subprocess.call(['osascript', '-e', applescript])


def intercept_time(r, v_t, V):
    # time for a MAV flying at ground speed V to reach a target at relative
    # position r moving with constant velocity v_t: |r + v_t t| = V t
    a = v_t @ v_t - V**2
    b = 2 * (r @ v_t)
    c = r @ r
    if abs(a) < 1e-6:
        return c / max(-b, 1e-6) if b < 0 else np.sqrt(c) / V
    disc = b**2 - 4 * a * c
    if disc < 0:
        return np.sqrt(c) / V
    roots = [(-b + np.sqrt(disc)) / (2 * a), (-b - np.sqrt(disc)) / (2 * a)]
    positive = [t for t in roots if t > 0]
    return min(positive) if positive else np.sqrt(c) / V

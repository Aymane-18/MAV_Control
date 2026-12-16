"""
engine_out_controller
    - what an aircraft does after its engine quits (chapter 15; reused in chapter 16)

    1. choose a landing site: a park or a field it can still reach by
       gliding, given its height, the wind and the buildings on the way
    2. glide straight to the site at best-glide airspeed
    3. spiral down above the site to lose the extra height
    4. roll out and land straight ahead on the open area

    Without thrust, altitude cannot be held: the elevator holds the
    best-glide airspeed instead, and the aircraft sinks at whatever rate
    that gives (about 3 m/s, glide ratio about 6 for the Aerosonde model).
"""
import numpy as np
from controllers.pi_control import PIControl
from planners.path_follower import PathFollower
from message_types.msg_path import MsgPath
from message_types.msg_autopilot import MsgAutopilot


class EngineOutController:
    def __init__(self, city, Ts, Va_glide=18.0, glide_ratio=6.0, R_spiral=65.0,
                 h_rollout=11.0, wind_ne=(0., 0.)):
        self.city = city
        self.Va_glide = Va_glide
        self.Va_final = 22.0
        self.glide_ratio = glide_ratio
        self.R_spiral = R_spiral
        self.h_rollout = h_rollout
        self.wind = np.array(wind_ne, float)
        self.follower = PathFollower()
        # pitch command from airspeed error (nose down when too slow)
        self.pitch_from_airspeed = PIControl(kp=-0.05, ki=-0.01, Ts=Ts, limit=np.radians(25))
        self.cmd = MsgAutopilot()
        self.phase = 'idle'
        self.site = None
        self.feasible = None
        self.final_dir = None
        self.touchdown = None

    # ------------------------------------------------------------ site choice
    def _ground_glide_ratio(self, direction):
        # wind along the track stretches or shrinks the glide over the ground
        along = self.wind @ direction
        return self.glide_ratio * max(self.Va_glide + along, 1.0) / self.Va_glide

    def assess(self, n, e, h, site):
        """height left (m) when arriving over the site, or -inf if a building is in the way"""
        p = np.array([n, e]); c = np.array([site['n'], site['e']])
        d = np.linalg.norm(c - p)
        if d < 1:
            return h
        u = (c - p) / d
        gr = self._ground_glide_ratio(u)
        # check the glide line in pieces: the aircraft must clear the roofs on the way
        pieces = max(1, int(d / 150))
        for k in range(pieces):
            a = p + u * d * k / pieces
            b = p + u * d * (k + 1) / pieces
            h_at_b = h - d * (k + 1) / pieces / gr
            if h_at_b < self.city.max_height_along(a, b, margin=12.) + 10.:
                return -np.inf
        return h - d / gr

    def choose_site(self, n, e, h):
        # height needed over the site: one spiral turn plus the final approach
        need = 2 * np.pi * self.R_spiral / self.glide_ratio * 0.5 + self.h_rollout + 10.
        best, best_margin, best_d = None, -np.inf, np.inf
        self.reachable = []
        for s in self.city.emergency_sites:
            margin = self.assess(n, e, h, s) - need
            self.reachable.append(margin >= 0)
            d = np.hypot(s['n'] - n, s['e'] - e)
            # nearest site that can be reached with some margin; else the least bad one
            if margin >= 0 and (best_margin < 0 or d < best_d):
                best, best_margin, best_d = s, margin, d
            elif best_margin < 0 and margin > best_margin:
                best, best_margin, best_d = s, margin, d
        self.feasible = best_margin >= 0
        return best

    def reach_area(self, n, e, h, n_dirs=90):
        '''outline (north, east) of the ground the aircraft can still glide to,
        keeping the height for one spiral turn and the final approach; the wind
        stretches it downwind (roofs are not considered here)'''
        need = 2 * np.pi * self.R_spiral / self.glide_ratio * 0.5 + self.h_rollout + 10.
        pts = []
        for a in np.linspace(0, 2 * np.pi, n_dirs, endpoint=False):
            u = np.array([np.cos(a), np.sin(a)])
            d = max(h - need, 0.) * self._ground_glide_ratio(u)
            pts.append((n + d * u[0], e + d * u[1]))
        return np.array(pts)

    # ------------------------------------------------------------ guidance
    def engage(self, state):
        self.site = self.choose_site(state.north, state.east, state.altitude)
        # land along the longer side of the open area
        if self.site['half_n'] >= self.site['half_e']:
            self.final_dir = np.array([1., 0.])
        else:
            self.final_dir = np.array([0., 1.])
        self.phase = 'glide'

    def update(self, state):
        c = np.array([self.site['n'], self.site['e']])
        p = np.array([state.north, state.east])
        d = np.linalg.norm(c - p)
        path = MsgPath()
        if self.phase == 'glide':
            path.type = 'line'
            path.line_origin = np.array([state.north, state.east, -state.altitude])
            u = (c - p) / max(d, 1e-6)
            path.line_direction = np.array([u[0], u[1], 0.])
            if d < 4 * self.R_spiral:
                self.phase = 'spiral'         # the orbit field takes it smoothly onto the circle
        if self.phase == 'spiral':
            path.type = 'orbit'
            path.orbit_center = np.array([[c[0]], [c[1]], [-state.altitude]])
            path.orbit_radius = self.R_spiral
            path.orbit_direction = 'CW'
            # roll out once low enough and flying roughly along a direction with
            # room to land: either way along the long side, or along either side
            # of a square site; any heading within 35 deg of one of them will do
            v = np.array([np.cos(state.chi), np.sin(state.chi)])
            axes = [self.final_dir, -self.final_dir]
            if max(self.site['half_n'], self.site['half_e']) < 1.3 * min(self.site['half_n'], self.site['half_e']):
                perp = np.array([-self.final_dir[1], self.final_dir[0]])
                axes += [perp, -perp]
            aligned = max(v @ a for a in axes) > np.cos(np.radians(35))
            if (state.altitude < self.h_rollout and aligned) or state.altitude < self.h_rollout - 6:
                self.phase = 'final'
                self.final_dir = v            # land straight ahead
                self._final_origin = p.copy()
        if self.phase == 'final':
            path.type = 'line'
            path.line_origin = np.array([self._final_origin[0], self._final_origin[1], 0.])
            path.line_direction = np.array([self.final_dir[0], self.final_dir[1], 0.])
        if self.phase in ('glide', 'spiral', 'final'):
            cmd = self.follower.update(path, state)
            self.cmd.course_command = cmd.course_command
            self.cmd.phi_feedforward = cmd.phi_feedforward
        self.cmd.airspeed_command = self.Va_glide
        self.cmd.altitude_command = state.altitude   # unused: pitch holds airspeed
        if state.altitude <= 0.0 and self.touchdown is None:
            self.phase = 'landed'
            self.touchdown = (state.north, state.east)
        return self.cmd

    def pitch_command(self, state):
        # on final, fly a little faster with the nose lower: the glide gets
        # steeper (ratio about 4 at 22 m/s) so the aircraft does not float
        # past the end of the open area on the speed left over from the turn
        Va = self.Va_final if self.phase == 'final' else self.Va_glide
        return self.pitch_from_airspeed.update(Va, state.Va)

    def landed_safely(self):
        """touchdown on open ground inside the chosen site"""
        if self.touchdown is None:
            return False
        n, e = self.touchdown
        s = self.site
        inside = abs(n - s['n']) <= s['half_n'] + 20 and abs(e - s['e']) <= s['half_e'] + 20
        return inside and self.city.height_at(n, e) == 0.0

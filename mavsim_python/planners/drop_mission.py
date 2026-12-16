"""
drop_mission
    - chapter 17: deliver packages into the open cargo bed of a moving truck

    Two aircraft. UAV-1 keeps watch: it orbits the truck and its camera
    feeds the shared truck estimate. UAV-2 carries the packages: it lines
    up behind the truck along its street (the chapter 16 street-corridor
    approach), holds the drop height, and steers so that the predicted
    impact point (CCIP: the package's fall simulated ahead of time with
    the steady wind) lies on the predicted position of the cargo bed. It
    releases when the impact point reaches the bed, or passes and tries
    again. After each release it climbs out along the street and comes
    back for the next package.

    Only camera measurements are used for the truck; its true position is
    used to simulate the cameras and to score where the packages land.
"""
import numpy as np
from models.wind_simulation import WindSimulation
from models.truck_dynamics import TruckDynamics
from models.package_dynamics import Package, predict_impact
from estimators.cooperative_geolocation import CooperativeGeolocation
from planners.swarm_mission import Aircraft
from planners.path_follower import PathFollower
from message_types.msg_path import MsgPath
from message_types.msg_autopilot import MsgAutopilot
from tools.make_truck_stl import BED, WIDTH

BED_CENTER_X = 0.5 * (BED['x0'] + BED['x1'])        # along the truck, from its middle
BED_HALF_LENGTH = 0.5 * (BED['x1'] - BED['x0']) - 0.15
BED_HALF_WIDTH = WIDTH / 2 - 0.15


class DropApproach:
    """guidance for the delivery aircraft

    join       well behind the truck: follow the truck's lane line; ahead of or
               beside it: fly to a point 350 m behind it. Stay above the roofs.
    run        in the street right behind the truck: hold the drop height and a
               line offset sideways by the package's wind drift, closing in at
               a few m/s faster than the truck
    climb out  after a pass: straight along the street, climbing above the
               roofs, before joining again
    """
    def __init__(self, city, Ts, h_drop=25.0, closing=8.0):
        self.city, self.Ts = city, Ts
        self.h_drop, self.closing = h_drop, closing
        self.mode = 'join'
        self.follower = PathFollower()
        self.offset = 0.0              # sideways offset of the run line (m, + = left of the truck)
        self.cmd = MsgAutopilot()
        self.climb_heading = None
        self._h_run = None
        self.lateral = 0.0
        self.along_behind = 0.0
        self.join_stage = 'turn around'
        self._t_steady = 0.0

    @property
    def was_in_corridor(self):
        return self.mode == 'run'

    @property
    def escaping(self):
        return self.mode == 'climb out'

    def climb_out(self, state):
        self.mode = 'climb out'
        q = round(state.chi / (np.pi / 2)) * (np.pi / 2)      # along the street
        self.climb_heading = q

    def update(self, state, p_aim, v_t):
        c = self.cmd
        speed = float(np.hypot(v_t.item(0), v_t.item(1)))
        h = np.array([v_t.item(0), v_t.item(1)]) / max(speed, 1e-3)
        left = np.array([-h[1], h[0]])
        p = np.array([state.north, state.east])
        a = np.array([p_aim.item(0), p_aim.item(1)])
        rel = p - a
        self.along_behind = -(rel @ h)                       # > 0: aircraft behind the aim point
        self.lateral = rel @ left - self.offset               # from the run line
        course = np.array([np.cos(state.chi), np.sin(state.chi)])
        roofs_near = self.city.max_height_along(p, p, margin=200.)
        roofs_ahead = self.city.max_height_along(p, p + 250. * course, margin=60.)
        h_safe = max(roofs_near, roofs_ahead) + 15.

        if self.mode == 'climb out':
            d = np.array([np.cos(self.climb_heading), np.sin(self.climb_heading)])
            path = MsgPath(); path.type = 'line'
            B = self.city.block
            if abs(d[0]) > 0.5:
                origin = np.array([state.north, round(state.east / B) * B + (state.east - round(state.east / B) * B), 0.])
            else:
                origin = np.array([round(state.north / B) * B + (state.north - round(state.north / B) * B), state.east, 0.])
            path.line_origin = origin; path.line_direction = np.array([d[0], d[1], 0.])
            f = self.follower.update(path, state)
            c.course_command, c.phi_feedforward = f.course_command, 0.0
            c.altitude_command = state.altitude + 10.
            c.airspeed_command = 25.
            if state.altitude > h_safe:
                self.mode = 'join'
                self.join_stage = 'turn around'
            return c

        aligned = course @ h > np.cos(np.radians(20))
        # start the run only after tracking the line steadily for 2 s
        steady = abs(self.lateral) < 6 and course @ h > np.cos(np.radians(10))
        self._t_steady = self._t_steady + self.Ts if (self.mode == 'join' and steady) else 0.0
        if self.mode == 'join' and self.along_behind > 120 and self._t_steady > 2.0:
            self.mode = 'run'
            self._h_run = state.altitude
        if self.mode == 'run' and (self.along_behind < -10 or abs(self.lateral) > 15 or not aligned):
            self.climb_out(state)                 # truck turned off or overshoot
            return self.update(state, p_aim, v_t)

        if self.mode == 'run':
            # line along the truck's track, shifted by the drift offset
            chi_line = np.arctan2(h[1], h[0])
            chi_c = chi_line - np.radians(60) * (2 / np.pi) * np.arctan(0.08 * self.lateral)
            c.course_command = chi_c
            c.phi_feedforward = 0.0
            # come down quickly, then gently over the last 10 m (no undershoot)
            rate = 6.0 if self._h_run > self.h_drop + 10 else 3.0
            self._h_run = max(self._h_run - rate * self.Ts, self.h_drop)
            p_ahead = self.city.max_height_along(p, p + 120. * course, margin=6.)
            if p_ahead > 0:
                self._h_run = max(self._h_run, p_ahead + 10.)
            c.altitude_command = self._h_run
            # close in quickly from far back, steadily over the last 80 m
            closing = float(np.clip(0.1 * self.along_behind, self.closing, 13.0))
            c.airspeed_command = float(np.clip(speed + closing, 19.0, 25.0))
            return c

        # join: first get well behind the truck, then hold its lane line all the way in
        if self.join_stage == 'track' and self.along_behind < 30:
            self.join_stage = 'turn around'          # reached the truck without lining up
        if self.join_stage == 'turn around' and self.along_behind > 180:
            self.join_stage = 'track'
        if self.join_stage == 'track':
            chi_line = np.arctan2(h[1], h[0])
            c.course_command = chi_line - np.radians(70) * (2 / np.pi) * np.arctan(0.04 * self.lateral)
        else:
            target = a - 350. * h
            u = target - p
            c.course_command = np.arctan2(u[1], u[0])
        c.phi_feedforward = 0.0
        # come down towards the drop height only once the street ahead is clear
        c.altitude_command = max(h_safe, self.h_drop + 15.)
        c.airspeed_command = 25.
        return c


class DropMission:
    def __init__(self, city, Ts=0.01, seed=0, n_packages=3, wind_ne=None, h_drop=15.0, p_straight=0.8):
        self.rng = np.random.default_rng(seed)
        np.random.seed(seed)
        self.city, self.Ts, self.t = city, Ts, 0.0
        if wind_ne is None:
            sp, di = self.rng.uniform(0., 6.), self.rng.uniform(0, 2 * np.pi)
            wind_ne = (sp * np.cos(di), sp * np.sin(di))
        self.wind_ne = np.array(wind_ne, float)
        self.wind = WindSimulation(Ts, steady_state=np.array([[self.wind_ne[0]], [self.wind_ne[1]], [0.]]))
        self.package_gusts = WindSimulation(Ts)          # the air the packages fall through
        self.truck = TruckDynamics(Ts, city, speed=12.0, p_straight=p_straight, rng=self.rng)
        self.geo = CooperativeGeolocation()
        # a rough tip-off of where the truck is; the cameras refine it
        tp, tv = self.truck.position(), self.truck.velocity()
        self.geo.x = np.array([[tp.item(0) + self.rng.normal(0, 20)], [tp.item(1) + self.rng.normal(0, 20)], [0.], [0.]])
        self.geo.P = np.diag([25.**2, 25.**2, 15.**2, 15.**2])
        self.geo.t_last_seen = 0.0
        start = np.array([tp.item(0), tp.item(1)]) + self.rng.normal(0, 1, 2) * 50 + np.array([-600., -400.])
        self.aircraft = [Aircraft(0, Ts, start, np.radians(35), 200., self.rng),
                         Aircraft(1, Ts, start + np.array([-120., 80.]), np.radians(35), 160., self.rng)]
        self.watch, self.carrier = self.aircraft
        self.watch.name, self.carrier.name = 'UAV-1 watch', 'UAV-2 delivery'
        self.watch.mode = 'TRACK'
        self.carrier.mode = 'STANDBY'
        self.approach = DropApproach(city, Ts, h_drop=h_drop)
        self.packages = [Package() for _ in range(n_packages)]
        self.n_released = 0
        self.t_last_release = -np.inf
        self.events = []
        self.phase = 'TRACK'          # TRACK, DELIVER, DONE
        self.ccip = None              # predicted impact point (north, east) while on a pass
        self.ccip_error = None        # (along, cross) from the predicted bed center
        self.coverage = np.zeros((1, 1), bool)
        self._t_vision = 0.0
        self._t_sight = 0.0
        self._prev_along = None
        self.pass_count = 0
        self.t_done = None
        self.searching = False

    # -------------------------------------------------------------- helpers
    def log(self, text):
        self.events.append((self.t, text))

    def coverage_fraction(self):
        return 0.0

    def healthy(self):
        return [a for a in self.aircraft if a.mode not in ('DOWN', 'LANDED')]

    def _truck_frame(self):
        """true truck position (north, east) and unit heading from its velocity"""
        p = self.truck.position()[0:2, 0]
        v = self.truck.velocity()[0:2, 0]
        h = v / max(np.linalg.norm(v), 1e-6)
        return p, h

    def _orbit_path(self, a):
        p_t, v_t = self.geo.position(), self.geo.velocity()
        vt = float(np.hypot(v_t.item(0), v_t.item(1)))
        path = MsgPath(); path.type = 'orbit'
        # the watch aircraft flies high for steep, less blocked views into the streets
        path.orbit_center = np.array([[p_t.item(0)], [p_t.item(1)], [-(260. if a is self.watch else 170.)]])
        path.orbit_radius = (25. + max(vt, 8.))**2 / (9.81 * np.tan(np.radians(25)))
        if self.searching:
            path.orbit_radius = 450.     # wide circle around the last known position
        path.orbit_direction = 'CW'
        path.orbit_velocity = v_t
        path.airspeed = 25.
        return path

    def _velocity_ned(self, s):
        return s.Vg * np.array([np.cos(s.gamma) * np.cos(s.chi), np.cos(s.gamma) * np.sin(s.chi), -np.sin(s.gamma)])

    # -------------------------------------------------------------- step
    def step(self):
        t, Ts = self.t, self.Ts
        wind = self.wind.update()
        gust = self.package_gusts.update()[3:6, 0]
        steady_ned = np.array([self.wind_ne[0], self.wind_ne[1], 0.])

        # ---- cameras (10 Hz) -> shared estimate
        self.geo.predict(Ts)
        self._t_vision += Ts
        if self._t_vision >= 0.1 - 1e-9:
            self._t_vision = 0.0
            p_true = self.truck.position()
            for a in self.aircraft:
                a.sees = False
            for a in self.healthy():
                vis, px, py = a.camera.observe(a.state, p_true, self.city)
                a.sees = vis
                if vis:
                    g, L = a.camera.ground_point(a.state, px, py)
                    if g is not None:
                        dep = np.arcsin(min(1.0, a.state.altitude / L))
                        self.geo.update(g, L, dep, a.camera.f, a.camera.sigma_pixel, t)

        # ---- lost the truck: stop extrapolating, widen the search, re-acquire
        lost = self.geo.lost(t)
        if lost and not self.searching:
            self.searching = True
            self.geo.x[2:4] = 0.0
            self.geo.P = np.diag([150.**2, 150.**2, 15.**2, 15.**2])
            if self.approach.was_in_corridor:
                self.approach.climb_out(self.carrier.state)
            self.log("truck lost behind the buildings - searching around its last position")
        elif self.searching and not lost:
            self.searching = False
            self.log("truck re-acquired")

        # ---- start the deliveries once the estimate is good
        if self.phase == 'TRACK' and t > 15. and self.geo.sigma_position() < 2.5:
            self.phase = 'DELIVER'
            self.carrier.mode = 'DELIVER'
            self.log(f"truck located to ±{self.geo.sigma_position():.1f} m - {self.carrier.name} starts its delivery passes")

        # ---- aircraft
        p_est, v_est = self.geo.position(), self.geo.velocity()
        sp = float(np.hypot(v_est.item(0), v_est.item(1)))
        h_est = np.array([v_est.item(0), v_est.item(1)]) / max(sp, 1e-3)
        left = np.array([-h_est[1], h_est[0]])
        for a in self.aircraft:
            s = a.state
            # while searching, the watch camera looks down and ahead over a wide area
            a.cam_target = None if (self.searching and a is self.watch) else p_est
            if a is self.carrier and a.mode == 'DELIVER' and self.n_released < len(self.packages) and not self.searching:
                # aim at the predicted bed center, shifted against the predicted cross error
                aim = p_est + np.array([[h_est[0]], [h_est[1]], [0.]]) * BED_CENTER_X
                cmd = self.approach.update(s, aim, v_est)
                ap = self.approach
                a.status = ('DROP RUN - street behind truck' if ap.was_in_corridor else
                            'climb out along street' if ap.escaping else 'lining up behind truck')
            else:
                cmd = a.follower.update(self._orbit_path(a), s)
                cmd.airspeed_command = 25.
                a.status = ('WATCH orbit' if a is self.watch else
                            'STANDBY orbit' if self.n_released < len(self.packages) else 'all packages dropped')
            delta, _ = a.autopilot.update(cmd, s)
            gaz, gel = a.gimbal_command()
            delta.gimbal_az, delta.gimbal_el = gaz, gel
            a.mav.update(delta, wind)
            if int(round(t / Ts)) % 20 == 0:
                a.trail.append(a.position().copy()); a.trail = a.trail[-400:]
            s = a.state
            if s.altitude <= 0 or self.city.in_building(s.north, s.east, s.altitude):
                a.mode = 'DOWN'; a.status = 'CRASHED'
                self.log(f"{a.name}: crashed")

        # ---- bomb sight (20 Hz) and release
        self.ccip = None
        c = self.carrier
        if c.mode == 'DELIVER' and self.approach.was_in_corridor and self.n_released < len(self.packages):
            self._t_sight += Ts
            if self._t_sight >= 0.05 - 1e-9:
                self._t_sight = 0.0
                s = c.state
                p_rel = np.array([s.north, s.east, -s.altitude + 0.5])
                v_rel = self._velocity_ned(s)
                impact, t_fall = predict_impact(p_rel, v_rel, steady_ned, z_target_up=BED['floor'])
                bed = (p_est[0:2, 0] + v_est[0:2, 0] * t_fall + h_est * BED_CENTER_X)
                e = impact - bed
                along, cross = float(e @ h_est), float(e @ left)
                self.ccip = impact
                self.ccip_error = (along, cross)
                # the package drifts sideways (wind) by cross - (aircraft offset);
                # fly the run line offset by minus that drift
                ap = self.approach
                drift = cross - (ap.lateral + ap.offset)
                ap.offset += 0.3 * (-drift - ap.offset)
                if self._prev_along is not None and self._prev_along < 0 <= along and t - self.t_last_release > 6.:
                    self.pass_count += 1
                    fresh = t - self.geo.t_last_seen < 1.5 and self.geo.sigma_position() < 1.5
                    at_height = abs(s.altitude - self.approach.h_drop) < 3.0
                    if abs(cross) < 0.8 and abs(along) < 2.0 and fresh and at_height:
                        pk = self.packages[self.n_released]
                        pk.release(p_rel, v_rel, t)
                        self.n_released += 1
                        self.t_last_release = t
                        self.log(f"package {self.n_released} released at {s.altitude:.0f} m, "
                                 f"{np.linalg.norm(bed - np.array([s.north, s.east])):.0f} m behind the bed "
                                 f"(predicted fall {t_fall:.1f} s)")
                    else:
                        why = (f"impact point {cross:+.1f} m off the bed's center line" if abs(cross) >= 0.8 else
                               'no fresh camera fix on the truck' if not fresh else
                               f'not at drop height ({s.altitude:.0f} m)' if not at_height else 'timing')
                        self.log(f"pass {self.pass_count}: {why} - no drop, go around")
                    self.approach.climb_out(s)
                    self._prev_along = None
                else:
                    self._prev_along = along
        else:
            self._prev_along = None
            self.ccip_error = None if not self.approach.was_in_corridor else self.ccip_error

        # ---- packages
        tp, th = self._truck_frame()
        tleft = np.array([-th[1], th[0]])
        for k, pk in enumerate(self.packages):
            if pk.status == 'falling':
                pk.step(Ts, steady_ned + gust)
                if int(round(t / Ts)) % 3 == 0:
                    pk.trail.append(pk.p.copy())
                up = -pk.p[2]
                rel = pk.p[0:2] - (tp + th * BED_CENTER_X)
                x, y = rel @ th, rel @ tleft
                if up <= BED['wall_top'] and abs(x) <= BED_HALF_LENGTH and abs(y) <= BED_HALF_WIDTH:
                    pk.status = 'in_bed'
                    pk.result = dict(hit=True, along=x, cross=y, miss=float(np.hypot(x, y)))
                    pk._local = (x, y)
                    self.log(f"package {k + 1}: IN THE TRUCK BED ({np.hypot(x, y):.1f} m from its center)")
                elif up <= 0.0:
                    pk.status = 'ground'
                    pk.p[2] = 0.0
                    pk.result = dict(hit=False, along=x, cross=y, miss=float(np.hypot(x, y)))
                    self.log(f"package {k + 1}: missed - on the street {np.hypot(x, y):.1f} m from the bed")
                elif self.city.in_building(pk.p[0], pk.p[1], up):
                    pk.status = 'building'
                    pk.result = dict(hit=False, miss=float(np.hypot(x, y)))
                    self.log(f"package {k + 1}: hit a building")
            elif pk.status == 'in_bed':
                x, y = pk._local
                q = tp + th * BED_CENTER_X + th * x + tleft * y
                pk.p = np.array([q[0], q[1], -BED['floor'] - 0.35])

        if self.n_released == len(self.packages) and all(p.status != 'falling' for p in self.packages):
            if self.phase != 'DONE':
                self.phase = 'DONE'
                self.t_done = t
                hits = sum(p.result['hit'] for p in self.packages)
                self.log(f"delivery complete: {hits} of {len(self.packages)} packages in the truck bed")
        self.truck.update()
        self.t += Ts

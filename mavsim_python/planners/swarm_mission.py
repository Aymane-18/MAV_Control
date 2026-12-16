"""
swarm_mission
    - chapter 15: several aircraft search a city for a moving truck, track
      it together and land one aircraft on it; any aircraft can lose its
      engine during the search and must glide to an emergency landing

    Mission phases
      SEARCH  aircraft take north-south search strips from a shared pool
              (an aircraft that fails releases its strip to the others);
              cameras look down and ahead
      TRACK   after the first sighting, every healthy aircraft orbits the
              estimated truck position at its own altitude, spaced evenly
              around the orbit; all cameras feed one shared estimate
      LAND    once the estimate is good, the aircraft best placed behind
              the truck lines up along the street and lands on it; the
              others keep orbiting and filming
      DONE    touchdown

    Only what the cameras see is used: the truck must be inside an image
    and not hidden by a building. The true truck position is used only to
    simulate the cameras and to score the result.
"""
import numpy as np
from models.mav_dynamics_camera import MavDynamics
from models.search_camera import SearchCamera
from models.truck_dynamics import TruckDynamics
from models.wind_simulation import WindSimulation
from controllers.autopilot import Autopilot
from controllers.landing_controller import LandingController
from controllers.engine_out_controller import EngineOutController
from estimators.cooperative_geolocation import CooperativeGeolocation
from planners.path_follower import PathFollower
from message_types.msg_path import MsgPath
from message_types.msg_autopilot import MsgAutopilot
from tools.rotations import Euler2Quaternion
import parameters.camera_parameters as CAM


COLORS = [(0.95, 0.35, 0.20), (0.20, 0.60, 0.95), (0.30, 0.80, 0.35), (0.95, 0.75, 0.15),
          (0.75, 0.40, 0.90), (0.20, 0.85, 0.85)]


def wrap2pi(a):
    return a % (2 * np.pi)


class Aircraft:
    def __init__(self, k, Ts, start_ne, heading, altitude, rng):
        self.k = k
        self.name = f'UAV-{k + 1}'
        self.color = COLORS[k % len(COLORS)]
        self.mav = MavDynamics(Ts)
        st = self.mav._state
        st[0, 0], st[1, 0], st[2, 0] = start_ne[0], start_ne[1], -altitude
        e = Euler2Quaternion(0., 0., heading)
        st[6:10] = e
        self.mav._update_velocity_data(np.zeros((6, 1)))
        self.mav._update_true_state()
        self.autopilot = Autopilot(Ts)
        self.follower = PathFollower()
        self.camera = SearchCamera(rng=rng)
        self.mode = 'SEARCH'          # SEARCH, TRACK, LAND, ENGINE OUT, LANDED, DOWN
        self.lane = None
        self.search_alt = altitude
        self.engine_out = None        # EngineOutController once the engine fails
        self.landing = None
        self.trail = []
        self.status = ''
        self.cam_target = None        # None = search look-down, else NED point to look at
        self.sees = False             # truck in view this camera frame
        self.search_el = np.radians(-55)

    @property
    def state(self):
        return self.mav.true_state

    def position(self):
        s = self.state
        return np.array([s.north, s.east, -s.altitude])

    def gimbal_command(self):
        s = self.state
        if self.cam_target is None:
            az_d, el_d = 0.0, self.search_el    # search: down and ahead
        else:
            from tools.rotations import euler_to_rotation
            los = self.cam_target - np.array([[s.north], [s.east], [-s.altitude]])
            l_b = euler_to_rotation(s.phi, s.theta, s.psi).T @ los
            az_d = np.arctan2(l_b.item(1), l_b.item(0))
            el_d = np.arctan2(-l_b.item(2), np.hypot(l_b.item(0), l_b.item(1)))
        err_az = (az_d - s.camera_az + np.pi) % (2 * np.pi) - np.pi
        return CAM.k_az * err_az, CAM.k_el * (el_d - s.camera_el)


class CityLanding:
    """landing on the truck in a city

    Away from the truck the aircraft never goes below the highest roof
    within 200 m (+15 m). It lines up behind the truck on its street, and
    only once it is in the street corridor right behind the truck, flying
    along it, may it descend between the buildings; the moving-target
    landing guidance then finishes the job."""
    def __init__(self, city, Ts):
        self.city = city
        self.lead = 0.0
        self.in_corridor = False
        self.was_in_corridor = False
        self._h_corr = None
        self.floor = 0.0
        self.street_heading = None
        self.escaping = False
        self.follower = PathFollower()
        self.base = LandingController(R_land=1e9, Ts=Ts, glide_angle=np.radians(14),
                                      max_descent_rate=6.0)

    def update(self, state, p_t, v_t):
        speed = np.hypot(v_t.item(0), v_t.item(1))
        heading = np.array([v_t.item(0), v_t.item(1)]) / max(speed, 1e-3)
        p = np.array([state.north, state.east])
        rel = np.array([p_t.item(0), p_t.item(1)]) - p
        dist = np.linalg.norm(rel)
        along = rel @ heading                                   # > 0: aircraft behind the truck
        lateral = abs(rel[0] * heading[1] - rel[1] * heading[0])
        course = np.array([np.cos(state.chi), np.sin(state.chi)])
        self.in_corridor = (along > 0 and lateral < 7.0 and course @ heading > np.cos(np.radians(20)))
        # aim behind the truck until lined up (0 m when right behind it)
        misalign = 1.0 - along / max(dist, 1e-3)
        self.lead = 0.0 if (self.in_corridor or dist < 60) else float(np.clip(350.0 * misalign + 150.0, 0.0, 450.0))
        aim = p_t - np.array([[heading[0]], [heading[1]], [0.]]) * self.lead
        cmd = self.base.update(state, aim, v_t)
        aligned = course @ heading > np.cos(np.radians(25))
        if self.in_corridor or (self.was_in_corridor and along > -5 and lateral < 10. and aligned):
            self.was_in_corridor = True
            self.street_heading = np.arctan2(heading[1], heading[0])
            return self._corridor(state, p_t, v_t, heading, dist, cmd)
        self.was_in_corridor = False
        self._h_corr = None
        # left the street corridor below the roofs (the truck turned off, or an
        # overshoot): fly straight along the street, which is clear, and climb
        # out before turning anywhere
        roofs = self.city.max_height_along(p, p, margin=60.)
        if self.street_heading is not None and state.altitude < roofs + 8.:
            self.escaping = True
        if self.escaping:
            if state.altitude > roofs + 15.:
                self.escaping = False
                self.street_heading = None
            else:
                return self._escape(state, cmd)
        # roof floor: highest roof within 200 m, and along the next 250 m of track
        ahead = p + 250.0 * course
        floor = max(self.city.max_height_along(p, p, margin=200.),
                    self.city.max_height_along(p, ahead, margin=60.))
        if floor > 0:
            h_floor = floor + 15.
            cmd.altitude_command = max(cmd.altitude_command, h_floor)
            self.base._h_cmd = max(self.base._h_cmd, h_floor)
        self.floor = floor
        return cmd

    def _escape(self, state, cmd):
        # follow the center line of the current street and climb at full power
        q = round(self.street_heading / (np.pi / 2)) * (np.pi / 2)   # streets run N-S or E-W
        d = np.array([np.cos(q), np.sin(q)])
        B = self.city.block
        if abs(d[0]) > 0.5:      # north-south street: east = k * block
            off = state.east - round(state.east / B) * B
            origin = np.array([state.north, round(state.east / B) * B, 0.])
        else:                    # east-west street: north = k * block
            off = state.north - round(state.north / B) * B
            origin = np.array([round(state.north / B) * B, state.east, 0.])
        if abs(off) > 12.:
            # not over a street: climb straight ahead with wings level
            cmd.course_command = state.chi
            cmd.phi_feedforward = 0.0
            cmd.altitude_command = state.altitude + 10.0
            cmd.airspeed_command = 25.0
            self.base.go_around = True
            self.base._h_cmd = state.altitude
            return cmd
        path = MsgPath(); path.type = 'line'
        path.line_origin = origin; path.line_direction = np.array([d[0], d[1], 0.])
        c = self.follower.update(path, state)
        cmd.course_command = c.course_command
        cmd.phi_feedforward = 0.0
        cmd.altitude_command = state.altitude + 10.0
        cmd.airspeed_command = 25.0
        self.base.go_around = True
        self.base._h_cmd = state.altitude
        return cmd

    def _corridor(self, state, p_t, v_t, heading, dist, cmd):
        # flying down the street behind the truck: close in slowly enough to
        # lose the height, descending steeply relative to the truck
        dt = self.base.Ts
        h = state.altitude
        if self._h_corr is None:
            self._h_corr = h
        h_target = dist * np.tan(np.radians(30))      # steep slope relative to the truck
        if h > self.base.h_commit:
            self._h_corr = max(self._h_corr - 6.0 * dt, h_target)
        else:
            self._h_corr = max(self._h_corr - 6.0 * dt, 0.0)   # committed: keep coming down
        # whatever the corridor logic says, never descend into a roof along the actual course
        p = np.array([state.north, state.east])
        course = np.array([np.cos(state.chi), np.sin(state.chi)])
        ahead = self.city.max_height_along(p, p + 120. * course, margin=6.)
        if ahead > 0:
            self._h_corr = max(self._h_corr, ahead + 10.)
        cmd.altitude_command = self._h_corr
        # closing speed: the height still to lose sets how fast to catch up
        t_descend = max(h - h_target, 0.) / 4.0 + 2.0
        closing = float(np.clip(dist / t_descend, 5.0, 13.0))
        truck_speed = float(np.hypot(v_t.item(0), v_t.item(1)))
        cmd.airspeed_command = float(np.clip(truck_speed + closing, 17.0, 25.0))
        self.base.go_around = False
        self.floor = ahead
        return cmd


class SwarmMission:
    def __init__(self, city, n_aircraft=4, Ts=0.01, seed=0, engine_failure='random_one',
                 wind_ne=(2.5, -1.5), search_el_deg=-38., lane_spacing=270.):
        self.rng = np.random.default_rng(seed)
        np.random.seed(seed)
        self.city, self.Ts, self.t = city, Ts, 0.0
        self.wind = WindSimulation(Ts, steady_state=np.array([[wind_ne[0]], [wind_ne[1]], [0.]]))
        self.wind_ne = np.array(wind_ne)
        self.truck = TruckDynamics(Ts, city, speed=12.0, p_straight=0.7, rng=self.rng)
        self.geo = CooperativeGeolocation()
        self.phase = 'SEARCH'
        self.events = []
        W = city.city_width
        # launch in a loose line from the south-west, staggered search altitudes
        self.aircraft = [Aircraft(k, Ts, (-350. + 60 * k, -350. - 60 * k), np.radians(45),
                                  170. + 15 * k, self.rng) for k in range(n_aircraft)]
        # search strips (north-south), spaced by the camera footprint width
        spacing = lane_spacing
        for a in self.aircraft:
            a.search_el = np.radians(search_el_deg)
        xs = np.arange(spacing / 2, W, spacing)
        self.lanes = [dict(e=x, n0=-120., n1=W + 120., owner=None, done=False) for x in xs]
        # coverage grid (20 m cells over the city)
        self.cell = 20.
        self.cov_n = int(np.ceil(W / self.cell))
        self.coverage = np.zeros((self.cov_n, self.cov_n), bool)
        # engine failure: one random aircraft at a random time during the search
        self.failure = None
        if engine_failure == 'random_one':
            self.failure = (int(self.rng.integers(n_aircraft)), float(self.rng.uniform(35., 80.)))
        elif isinstance(engine_failure, tuple):
            self.failure = engine_failure
        self.track_start = None
        self.lander = None
        self.result = None
        self._t_vision = 0.0
        self._t_cov = 0.0
        self.sighted_by = set()

    # ------------------------------------------------------------------ helpers
    def log(self, text):
        self.events.append((self.t, text))

    def healthy(self):
        return [a for a in self.aircraft if a.mode in ('SEARCH', 'TRACK', 'LAND')]

    def _claim_lane(self, a):
        p = a.position()
        best, best_d, best_flip = None, np.inf, False
        for L in self.lanes:
            if L['owner'] is not None or L['done']:
                continue
            for flip in (False, True):
                n_start = L['n1'] if flip else L['n0']
                d = np.hypot(p[0] - n_start, p[1] - L['e'])
                if d < best_d:
                    best, best_d, best_flip = L, d, flip
        if best is None:
            if any(L['owner'] is None and L['done'] for L in self.lanes) and \
                    all(L['done'] or L['owner'] is not None for L in self.lanes):
                # every strip flown and the truck is still hiding: start another pass
                for L in self.lanes:
                    L['done'] = False
                self.search_pass = getattr(self, 'search_pass', 1) + 1
                self.log(f"search pass {self.search_pass}: the truck moved, sweeping the city again")
                return self._claim_lane(a)
            a.lane = None
            return
        best['owner'] = a.k
        a.lane = dict(L=best, start=np.array([best['n1'] if best_flip else best['n0'], best['e']]),
                      dir=np.array([-1., 0.]) if best_flip else np.array([1., 0.]),
                      length=best['n1'] - best['n0'])

    def _search_path(self, a):
        if a.lane is None:
            self._claim_lane(a)
        path = MsgPath()
        if a.lane is None:
            # everything searched: loiter over the city center
            path.type = 'orbit'
            path.orbit_center = np.array([[self.city.city_width / 2], [self.city.city_width / 2], [-a.search_alt]])
            path.orbit_radius = 400.
            path.orbit_direction = 'CW'
            return path
        L = a.lane
        prog = (a.position()[0:2] - L['start']) @ L['dir']
        if prog > L['length']:
            L['L']['done'] = True
            L['L']['owner'] = None
            a.lane = None
            return self._search_path(a)
        path.type = 'line'
        path.line_origin = np.array([L['start'][0], L['start'][1], -a.search_alt])
        path.line_direction = np.array([L['dir'][0], L['dir'][1], 0.])
        return path

    def _orbit_path(self, a, slot_aircraft):
        p_t, v_t = self.geo.position(), self.geo.velocity()
        vt = float(np.hypot(v_t.item(0), v_t.item(1)))
        path = MsgPath()
        path.type = 'orbit'
        R = (29. + max(vt, 8.))**2 / (9.81 * np.tan(np.radians(25)))
        path.orbit_center = np.array([[p_t.item(0)], [p_t.item(1)], [-(190. + 20. * a.k)]])
        path.orbit_radius = R
        path.orbit_direction = 'CW'
        path.orbit_velocity = v_t
        # equal spacing: speed up when the gap ahead is larger than the gap behind
        angles = {b.k: np.arctan2(b.state.east - p_t.item(1), b.state.north - p_t.item(0)) for b in slot_aircraft}
        me = angles[a.k]
        others = [angles[k] for k in angles if k != a.k]
        Va = 25.
        if others:
            ahead = min(wrap2pi(o - me) for o in others)
            behind = min(wrap2pi(me - o) for o in others)
            Va = float(np.clip(25. + 3.0 * (ahead - behind), 21., 29.))
        path.airspeed = Va
        return path

    def _coverage(self, a):
        fp = a.camera.footprint(a.state)
        from matplotlib.path import Path
        poly = Path(fp)
        lo = np.clip(np.floor(fp.min(0) / self.cell).astype(int), 0, self.cov_n - 1)
        hi = np.clip(np.ceil(fp.max(0) / self.cell).astype(int), 0, self.cov_n - 1)
        if (hi < lo).any():
            return
        ii, jj = np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1), indexing='ij')
        centers = np.column_stack(((ii.ravel() + 0.5) * self.cell, (jj.ravel() + 0.5) * self.cell))
        inside = poly.contains_points(centers)
        self.coverage[ii.ravel()[inside], jj.ravel()[inside]] = True

    def coverage_fraction(self):
        return float(self.coverage.mean())

    # ------------------------------------------------------------------ step
    def step(self):
        t, Ts = self.t, self.Ts
        wind = self.wind.update()

        # ---- engine failure
        if self.failure is not None and self.phase == 'SEARCH':
            k, t_fail = self.failure
            a = self.aircraft[k]
            if t >= t_fail and a.mode == 'SEARCH':
                a.mode = 'ENGINE OUT'
                a.engine_out = EngineOutController(self.city, Ts, wind_ne=self.wind_ne)
                a.engine_out.engage(a.state)
                if a.lane is not None:
                    a.lane['L']['owner'] = None      # someone else will fly this strip
                    a.lane = None
                site = a.engine_out.site
                self.log(f"{a.name}: ENGINE FAILURE at {a.state.altitude:.0f} m - gliding to "
                         f"{'park' if site['kind'] == 'park' else 'field'} "
                         f"{np.hypot(site['n'] - a.state.north, site['e'] - a.state.east):.0f} m away"
                         + ('' if a.engine_out.feasible else ' (marginal)'))

        # ---- vision: cameras at 10 Hz feed the shared estimate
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
                        if a.k not in self.sighted_by:
                            self.sighted_by.add(a.k)
                        if self.phase == 'SEARCH':
                            self.phase = 'TRACK'
                            self.track_start = t
                            self.log(f"{a.name}: TRUCK SPOTTED - all aircraft converge to track")
        self._t_cov += Ts
        if self._t_cov >= 0.5 and self.phase == 'SEARCH':
            self._t_cov = 0.0
            for a in self.healthy():
                self._coverage(a)

        # ---- choose the lander
        if self.phase == 'TRACK' and t - self.track_start > 25.0 and self.geo.sigma_position() < 4.0:
            v = self.geo.velocity()[0:2, 0]
            v = v / max(np.linalg.norm(v), 1e-3)
            p_t = self.geo.position()[0:2, 0]
            cands = [a for a in self.healthy() if a.mode == 'TRACK']
            if cands:
                # best placed: behind the truck and lowest
                def score(a):
                    r = a.position()[0:2] - p_t
                    return (r @ v) / np.linalg.norm(r) + a.state.altitude / 400.
                self.lander = min(cands, key=score)
                self.lander.mode = 'LAND'
                self.lander.landing = CityLanding(self.city, Ts)
                self.phase = 'LAND'
                self.log(f"{self.lander.name}: cleared to land on the truck")

        # ---- each aircraft
        for a in self.aircraft:
            s = a.state
            if a.mode in ('LANDED', 'DOWN'):
                continue
            if a.mode == 'ENGINE OUT':
                cmd = a.engine_out.update(s)
                delta, _ = a.autopilot.update(cmd, s)
                delta.elevator = a.autopilot.pitch_from_elevator.update(a.engine_out.pitch_command(s), s.theta, s.q)
                delta.throttle = 0.0
                a.cam_target = None
                phase = a.engine_out.phase
                a.status = f"ENGINE OUT - {'spiral down' if phase == 'spiral' else phase}"
            else:
                if a.mode == 'SEARCH':
                    if self.phase != 'SEARCH':
                        a.mode = 'TRACK'
                        if a.lane is not None:
                            a.lane['L']['owner'] = None
                            a.lane = None
                    else:
                        path = self._search_path(a)
                        a.cam_target = None
                        a.status = f"SEARCH strip {self.lanes.index(a.lane['L']) + 1}" if a.lane else 'SEARCH (loiter)'
                if a.mode == 'TRACK':
                    slots = [b for b in self.healthy() if b.mode == 'TRACK']
                    path = self._orbit_path(a, slots)
                    a.cam_target = self.geo.position()
                    a.status = f"TRACK orbit {path.orbit_radius:.0f} m"
                if a.mode == 'LAND':
                    cmd = a.landing.update(s, self.geo.position(), self.geo.velocity())
                    a.cam_target = self.geo.position()
                    b = a.landing.base
                    a.status = ('LAND - final (street corridor)' if a.landing.in_corridor else
                                'LAND - climb out along street' if a.landing.escaping else
                                'LAND - go around' if b.go_around else 'LAND - lining up behind truck')
                else:
                    cmd = a.follower.update(path, s)
                    cmd.airspeed_command = path.airspeed
                delta, _ = a.autopilot.update(cmd, s)
            gaz, gel = a.gimbal_command()
            delta.gimbal_az, delta.gimbal_el = gaz, gel
            a.mav.update(delta, wind)
            s = a.state
            if int(round(t / Ts)) % 20 == 0:
                a.trail.append(a.position().copy())
                a.trail = a.trail[-400:]
            # ---- ground / building contact
            if s.altitude <= 0.0:
                if a.mode == 'ENGINE OUT':
                    a.engine_out.touchdown = (s.north, s.east)
                    ok = a.engine_out.landed_safely()
                    a.mode = 'LANDED' if ok else 'DOWN'
                    a.status = 'SAFE EMERGENCY LANDING' if ok else 'CRASHED'
                    self.log(f"{a.name}: {'safe emergency landing in the ' + a.engine_out.site['kind'] if ok else 'crash landing'}")
                elif a.mode == 'LAND':
                    pt = self.truck.position()
                    miss = float(np.hypot(s.north - pt.item(0), s.east - pt.item(1)))
                    a.mode = 'LANDED'
                    a.status = f"LANDED {miss:.1f} m from the truck"
                    self.result = miss
                    self.phase = 'DONE'
                    self.log(f"{a.name}: TOUCHDOWN {miss:.1f} m from the truck")
                else:
                    a.mode = 'DOWN'
                    a.status = 'CRASHED (ground)'
                    self.log(f"{a.name}: hit the ground")
            elif self.city.in_building(s.north, s.east, s.altitude):
                a.mode = 'DOWN'
                a.status = 'CRASHED (building)'
                self.log(f"{a.name}: hit a building")

        self.truck.update()
        self.t += Ts

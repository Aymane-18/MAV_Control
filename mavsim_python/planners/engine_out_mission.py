"""
engine_out_mission
    - chapter 15: one aircraft patrols over the city; at a random moment
      its engine quits and it must glide to an emergency landing

    After the failure the aircraft
      1. works out which parks and fields it can still reach (height,
         glide ratio, wind, and the roofs under each glide path)
      2. chooses the nearest one with height to spare
      3. glides there at best-glide airspeed, spirals down over it and
         lands straight ahead
    The mission ends when the aircraft is on the ground; the landing is
    safe if it is on open ground inside the chosen site and nothing was
    hit on the way.
"""
import numpy as np
from models.wind_simulation import WindSimulation
from controllers.engine_out_controller import EngineOutController
from planners.swarm_mission import Aircraft
from message_types.msg_path import MsgPath


class EngineOutMission:
    def __init__(self, city, Ts=0.01, seed=0, failure_time=None, altitude=None, wind_ne=None):
        self.rng = np.random.default_rng(seed)
        np.random.seed(seed)
        self.city, self.Ts, self.t = city, Ts, 0.0
        if wind_ne is None:
            speed, direction = self.rng.uniform(0., 7.), self.rng.uniform(0, 2 * np.pi)
            wind_ne = (speed * np.cos(direction), speed * np.sin(direction))
        self.wind_ne = np.array(wind_ne, float)
        self.wind = WindSimulation(Ts, steady_state=np.array([[self.wind_ne[0]], [self.wind_ne[1]], [0.]]))
        self.altitude = altitude if altitude is not None else float(self.rng.uniform(140., 240.))
        self.failure_time = failure_time if failure_time is not None else float(self.rng.uniform(15., 60.))
        W = city.city_width
        start = self.rng.uniform(0.2 * W, 0.8 * W, 2)
        self.aircraft = [Aircraft(0, Ts, start, self.rng.uniform(0, 2 * np.pi), self.altitude, self.rng)]
        a = self.aircraft[0]
        a.mode = 'PATROL'
        a.status = 'PATROL'
        self._goal = self._new_goal()
        self.events = []
        self.phase = 'PATROL'      # PATROL, ENGINE OUT, DONE
        self.result = None         # 'safe' or 'crash'
        self.coverage = np.zeros((1, 1), bool)

    def log(self, text):
        self.events.append((self.t, text))

    def coverage_fraction(self):
        return 0.0

    def _new_goal(self):
        W = self.city.city_width
        return self.rng.uniform(0.1 * W, 0.9 * W, 2)

    def reach_area(self):
        a = self.aircraft[0]
        if a.engine_out is None or a.engine_out.phase != 'glide':
            return None
        s = a.state
        return a.engine_out.reach_area(s.north, s.east, s.altitude)

    def step(self):
        a = self.aircraft[0]
        s = a.state
        wind = self.wind.update()
        if a.mode == 'PATROL':
            if self.t >= self.failure_time:
                a.mode = 'ENGINE OUT'
                self.phase = 'ENGINE OUT'
                a.engine_out = EngineOutController(self.city, self.Ts, wind_ne=self.wind_ne)
                a.engine_out.engage(s)
                eo = a.engine_out
                site = eo.site
                n_ok = sum(eo.reachable)
                self.log(f"ENGINE FAILURE at {s.altitude:.0f} m, wind {np.hypot(*self.wind_ne):.1f} m/s")
                self.log(f"{n_ok} of {len(eo.reachable)} landing sites reachable - gliding to the "
                         f"{site['kind']} {np.hypot(site['n'] - s.north, site['e'] - s.east):.0f} m away"
                         + ('' if eo.feasible else ' (marginal)'))
            else:
                p = np.array([s.north, s.east])
                if np.linalg.norm(self._goal - p) < 120:
                    self._goal = self._new_goal()
                path = MsgPath()
                path.type = 'line'
                path.line_origin = np.array([p[0], p[1], -self.altitude])
                d = (self._goal - p) / np.linalg.norm(self._goal - p)
                path.line_direction = np.array([d[0], d[1], 0.])
                cmd = a.follower.update(path, s)
                cmd.airspeed_command = 25.
                delta, _ = a.autopilot.update(cmd, s)
                a.status = 'PATROL'
        if a.mode == 'ENGINE OUT':
            cmd = a.engine_out.update(s)
            delta, _ = a.autopilot.update(cmd, s)
            delta.elevator = a.autopilot.pitch_from_elevator.update(a.engine_out.pitch_command(s), s.theta, s.q)
            delta.throttle = 0.0
            ph = a.engine_out.phase
            a.status = f"ENGINE OUT - {'spiral down' if ph == 'spiral' else ph}"
        if a.mode in ('PATROL', 'ENGINE OUT'):
            gaz, gel = a.gimbal_command()
            delta.gimbal_az, delta.gimbal_el = gaz, gel
            a.mav.update(delta, wind)
            s = a.state
            if int(round(self.t / self.Ts)) % 20 == 0:
                a.trail.append(a.position().copy())
                a.trail = a.trail[-500:]
            if s.altitude <= 0.0:
                if a.engine_out is not None:
                    a.engine_out.touchdown = (s.north, s.east)
                ok = a.engine_out is not None and a.engine_out.landed_safely()
                a.mode = 'LANDED' if ok else 'DOWN'
                a.status = 'SAFE EMERGENCY LANDING' if ok else 'CRASH LANDING'
                self.result = 'safe' if ok else 'crash'
                self.phase = 'DONE'
                self.log('safe landing in the ' + a.engine_out.site['kind'] if ok else 'crash landing')
            elif self.city.in_building(s.north, s.east, s.altitude):
                a.mode = 'DOWN'
                a.status = 'CRASHED (building)'
                self.result = 'crash'
                self.phase = 'DONE'
                self.log('hit a building')
        self.t += self.Ts

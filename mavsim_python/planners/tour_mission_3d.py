"""
tour_mission_3d
    - chapter 12 supplement: one aircraft flies a 3D tour through the detailed
      city on Dubins airplane paths planned by the 3D RRT. Full simulation:
      6-DOF dynamics, sensors, the 15-state EKF, the chapter 6 autopilot,
      the chapter 10 path follower and the 3D path manager, with wind and gusts.
"""
import numpy as np
import parameters.planner_parameters as PLAN
from models.mav_dynamics_sensors import MavDynamics
from models.wind_simulation import WindSimulation
from controllers.autopilot import Autopilot
from estimators.observer_full import Observer
from planners.path_follower import PathFollower
from planners.path_manager import PathManager
from planners.tour_planner_3d import TourPlanner3D
from tools.rotations import Euler2Quaternion


class _Aircraft:
    def __init__(self, Ts, pose_ned, chi):
        self.name = 'UAV-1'
        self.color = (0.95, 0.35, 0.15)
        self.mode = 'TOUR'
        self.engine_out = None
        self.status = ''
        self.trail = []
        self.mav = MavDynamics(Ts)
        st = self.mav._state
        st[0:3] = pose_ned
        st[6:10] = Euler2Quaternion(0., 0., chi)
        self.mav._update_velocity_data(np.zeros((6, 1)))
        self.mav._update_true_state()
        self.autopilot = Autopilot(Ts)
        self.observer = Observer(Ts)
        self.observer.ekf.xhat[0:3] = pose_ned          # the EKF starts where the aircraft is
        self.observer.ekf.xhat[8, 0] = chi
        self.follower = PathFollower()
        self.manager = PathManager()
        self.estimate = self.mav.true_state

    @property
    def state(self):
        return self.mav.true_state

    def position(self):
        s = self.state
        return np.array([s.north, s.east, -s.altitude])


class TourMission3D:
    def __init__(self, city, seed=0, Ts=0.01, wind_ne=None, radius_factor=1.2, gamma_max=np.radians(8.0)):
        self.city = city
        self.Ts = Ts
        self.t = 0.0
        rng = np.random.default_rng(seed)
        # plan with a turn radius a little above the minimum, so the bank angle
        # has headroom for wind and for reversing from one turn into the next
        self.radius = radius_factor * PLAN.R_min
        self.planner = TourPlanner3D(city, self.radius, gamma_max=gamma_max)
        self.waypoints = self.planner.plan(seed=seed)
        g0 = self.planner.goals[0]
        a = _Aircraft(Ts, g0['ned'], g0['chi'])
        self.aircraft = [a]
        self.uav = a
        if wind_ne is None:
            ang, mag = rng.uniform(0, 2 * np.pi), rng.uniform(0, 4)
            wind_ne = (mag * np.cos(ang), mag * np.sin(ang))
        self.wind_ne = wind_ne
        self.wind = WindSimulation(Ts, gust_flag=True,
                                   steady_state=np.array([[wind_ne[0]], [wind_ne[1]], [0.]]))
        self.truck = None
        self.geo = None
        self.phase = 'FLY'
        self.events = []
        self._goal_index = {}
        for k, g in enumerate(self.planner.goals):
            d = np.linalg.norm(self.waypoints.ned[:, :self.waypoints.num_waypoints] - g['ned'], axis=0)
            self._goal_index[int(np.argmin(d))] = g['label']
        self._ptr = None
        self.log(f"take-off from the {self.planner.goals[0]['label']}")

    def log(self, text):
        self.events.append((self.t, text))

    def leg_info(self):
        pm = self.uav.manager
        da = pm.dubins_airplane
        seg = {1: 'helix' if da.num_turns else 'turn', 2: 'line', 3: 'turn'}.get(pm._manager_state, '')
        return dict(leg=pm._ptr_current, segment=seg, case=da.case, turns=da.num_turns,
                    gamma=np.degrees(da.gamma), arc=pm._arc_done)

    def step(self):
        if self.phase == 'DONE':
            return
        a = self.uav
        est = a.observer.update(a.mav.sensors())
        a.estimate = est
        path = a.manager.update(self.waypoints, est, self.radius)
        ptr = a.manager._ptr_current
        if self._ptr is not None and ptr != self._ptr:
            reached = self._ptr
            if reached in self._goal_index:
                self.log(f"reached the {self._goal_index[reached]} at {a.state.altitude:.0f} m")
            if ptr == 0 or a.manager.manager_requests_waypoints:
                self.phase = 'DONE'
                self.t_done = self.t
                self.log('tour complete')
        self._ptr = ptr
        cmd = a.follower.update(path, est)
        delta, _ = a.autopilot.update(cmd, est)
        a.mav.update(delta, self.wind.update())
        self.t += self.Ts
        if int(round(self.t / self.Ts)) % 20 == 0:
            a.trail.append(a.position().copy())
            a.trail = a.trail[-600:]
        info = self.leg_info()
        a.status = (f"leg {info['leg']}: {info['segment']}, flight-path angle {info['gamma']:+.1f} deg"
                    + (f", helix {info['turns']} turn{'s' if info['turns'] > 1 else ''}" if info['turns'] else ''))
        s = a.state
        if s.altitude - self.city.height_at(s.north, s.east) <= 0:
            self.phase = 'DONE'
            self.t_done = self.t
            self.log('hit a building or the ground')

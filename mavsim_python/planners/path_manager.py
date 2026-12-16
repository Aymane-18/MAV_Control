

import numpy as np
from planners.dubins_parameters import DubinsParameters
from planners.dubins_airplane import DubinsAirplane
from message_types.msg_state import MsgState
from message_types.msg_path import MsgPath
from message_types.msg_waypoints import MsgWaypoints

class PathManager:
    def __init__(self):
        self._path = MsgPath()
        self._num_waypoints = 0
        self._ptr_previous = 0
        self._ptr_current = 1
        self._ptr_next = 2
        self._halfspace_n = np.inf * np.ones((3,1))
        self._halfspace_r = np.inf * np.ones((3,1))
        self._manager_state = 1
        self.manager_requests_waypoints = True
        self.dubins_path = DubinsParameters()
        self._orbit_counter = 0  # orbit timeout counter
        # Dubins airplane (3D) paths
        self.dubins_airplane = DubinsAirplane()
        self.altitude_lead_time = 0.0   # s: command the altitude this far ahead on climbs (the
                                        # altitude hold integrator already tracks the ramp)
        self._arc_done = 0.0
        self._last_angle = 0.0

    def update(self, waypoints: MsgWaypoints, state: MsgState, radius: float) -> MsgPath:
        if waypoints.num_waypoints == 0:
            self.manager_requests_waypoints = True
        if self.manager_requests_waypoints and waypoints.flag_waypoints_changed:
            self.manager_requests_waypoints = False
            self._num_waypoints = waypoints.num_waypoints
            self._initialize_pointers()
            self._manager_state = 1

        if waypoints.type == 'straight_line':
            self._line_manager(waypoints, state)
        elif waypoints.type == 'fillet':
            self._fillet_manager(waypoints, radius, state)
        elif waypoints.type == 'dubins':
            self._dubins_manager(waypoints, radius, state)
        elif waypoints.type == 'dubins_airplane':
            self._dubins_airplane_manager(waypoints, radius, state)
        else:
            print('Error in Path Manager: Undefined waypoint type.')
        return self._path

    def _next_waypoint(self):
        """at the last waypoint: ask the planner for new waypoints, and meanwhile
        carry on around the list (chapter 11 has no planner; in chapter 12 the
        new plan replaces the list on the next step)"""
        if self._ptr_current == self._num_waypoints - 1:
            self.manager_requests_waypoints = True
        self._increment_pointers()

    def _line_manager(self, waypoints: MsgWaypoints, state: MsgState):
        # Algorithm 7: follow the line from the previous to the current waypoint;
        # switch at the plane through the current waypoint that bisects the corner
        mav_pos = np.array([[state.north, state.east, -state.altitude]]).T
        if waypoints.flag_waypoints_changed:
            self._num_waypoints = waypoints.num_waypoints
            self._initialize_pointers()
            waypoints.flag_waypoints_changed = False
        w_prev, w, w_next = (waypoints.ned[:, i:i + 1] for i in (self._ptr_previous, self._ptr_current, self._ptr_next))
        q_prev = (w - w_prev) / np.linalg.norm(w - w_prev)
        q_next = (w_next - w) / np.linalg.norm(w_next - w)
        self._halfspace_r = w
        n = q_prev + q_next
        self._halfspace_n = n / np.linalg.norm(n) if np.linalg.norm(n) > 1e-6 else q_prev
        if self._inHalfSpace(mav_pos):
            self._next_waypoint()
        self._construct_line(waypoints)

    def _fillet_manager(self, waypoints: MsgWaypoints, radius: float, state: MsgState):
        # Algorithm 8: straight line, then a circle of the given radius that
        # joins it smoothly to the next leg
        mav_pos = np.array([[state.north, state.east, -state.altitude]]).T
        if waypoints.flag_waypoints_changed:
            self._num_waypoints = waypoints.num_waypoints
            self._initialize_pointers()
            self._manager_state = 1
            waypoints.flag_waypoints_changed = False
        if self._manager_state == 1:
            self._construct_fillet_line(waypoints, radius)
            if self._inHalfSpace(mav_pos):
                self._manager_state = 2
        if self._manager_state == 2:
            self._construct_fillet_circle(waypoints, radius)
            if self._inHalfSpace(mav_pos):
                self._next_waypoint()
                self._manager_state = 1
                self._construct_fillet_line(waypoints, radius)

    def _dubins_manager(self, waypoints: MsgWaypoints, radius: float, state: MsgState):
        mav_pos = np.array([[state.north, state.east, -state.altitude]]).T

        if waypoints.flag_waypoints_changed:
            self._num_waypoints = waypoints.num_waypoints
            self._initialize_pointers()
            self._manager_state = 1
            ps = waypoints.ned[:, self._ptr_previous].reshape((3,1))
            chis = waypoints.course.item(self._ptr_previous)
            pe = waypoints.ned[:, self._ptr_current].reshape((3,1))
            chie = waypoints.course.item(self._ptr_current)
            self.dubins_path.update(ps, chis, pe, chie, radius)
            waypoints.flag_waypoints_changed = False  # only start the new path once

        # switching logic (Beard & McLain, Algorithm 11): each circle is left only after
        # the MAV has first been on the far side of its half plane, so a circle that
        # must be flown for more than half a turn is not cut short
        if self._manager_state == 1:  # start circle, before the r1 half plane
            self._construct_dubins_circle_start(waypoints, self.dubins_path)
            if self._inHalfSpace(mav_pos, flip=True):
                self._manager_state = 2
        elif self._manager_state == 2:  # start circle, until crossing r1
            self._construct_dubins_circle_start(waypoints, self.dubins_path)
            if self._inHalfSpace(mav_pos):
                self._manager_state = 3
        elif self._manager_state == 3:  # straight line r1 -> r2
            self._construct_dubins_line(waypoints, self.dubins_path)
            if self._inHalfSpace(mav_pos):
                self._manager_state = 4
        elif self._manager_state == 4:  # end circle, before the r3 half plane
            self._construct_dubins_circle_end(waypoints, self.dubins_path)
            if self._inHalfSpace(mav_pos, flip=True):
                self._manager_state = 5
        elif self._manager_state == 5:  # end circle, until crossing r3
            self._construct_dubins_circle_end(waypoints, self.dubins_path)
            if self._inHalfSpace(mav_pos):
                self._next_waypoint()
                ps = waypoints.ned[:, self._ptr_previous].reshape((3,1))
                chis = waypoints.course.item(self._ptr_previous)
                pe = waypoints.ned[:, self._ptr_current].reshape((3,1))
                chie = waypoints.course.item(self._ptr_current)
                self.dubins_path.update(ps, chis, pe, chie, radius)
                self._manager_state = 1

    def _dubins_airplane_manager(self, waypoints: MsgWaypoints, radius: float, state: MsgState):
        """3D Dubins paths: start helix (with any extra climbing/descending turns),
        climbing line, end turn; the altitude falls or rises at a constant
        flight-path angle along the whole path"""
        mav_pos = np.array([[state.north, state.east, -state.altitude]]).T
        da = self.dubins_airplane
        if waypoints.flag_waypoints_changed:
            self._num_waypoints = waypoints.num_waypoints
            self._initialize_pointers()
            waypoints.flag_waypoints_changed = False
            self._start_dubins_airplane_leg(waypoints, radius)
        Va = waypoints.airspeed.item(self._ptr_current)
        lead = max(state.Vg, 1.0) * self.altitude_lead_time   # horizontal lead distance
        if self._manager_state == 1:        # start helix
            self._track_arc(mav_pos, da.center_s, da.dir_s)
            total = da.arc_s + 2 * np.pi * da.num_turns
            self._helix_path(da.center_s, da.dir_s, da.altitude_at(radius * self._arc_done + lead), Va, radius)
            self._halfspace_r, self._halfspace_n = da.r1, da.n1
            if (self._arc_done >= total - 0.15 and self._inHalfSpace(mav_pos)) \
                    or self._arc_done > total + np.pi / 2:
                self._manager_state = 2
        if self._manager_state == 2:        # climbing straight line
            self._path.type = 'line'
            self._path.airspeed = Va
            origin = da.r1.copy()
            origin[2, 0] -= lead * np.tan(da.gamma)
            self._path.line_origin = origin.flatten()
            self._path.line_direction = da.q1.flatten()
            self._halfspace_r, self._halfspace_n = da.r2, da.n1
            if self._inHalfSpace(mav_pos):
                self._manager_state = 3
                self._arc_done = 0.0
                self._last_angle = self._angle(mav_pos, da.center_e)
        if self._manager_state == 3:        # end turn
            self._track_arc(mav_pos, da.center_e, da.dir_e)
            self._helix_path(da.center_e, da.dir_e,
                             da.altitude_at(da.s2 + radius * self._arc_done + lead), Va, radius)
            self._halfspace_r, self._halfspace_n = da.r3, da.n3
            if (self._arc_done >= da.arc_e - 0.15 and self._inHalfSpace(mav_pos)) \
                    or self._arc_done > da.arc_e + np.pi / 2:
                self._next_waypoint()
                self._start_dubins_airplane_leg(waypoints, radius)

    def _start_dubins_airplane_leg(self, waypoints, radius):
        da = self.dubins_airplane
        da.update(waypoints.ned[:, self._ptr_previous:self._ptr_previous + 1],
                  waypoints.course.item(self._ptr_previous),
                  waypoints.ned[:, self._ptr_current:self._ptr_current + 1],
                  waypoints.course.item(self._ptr_current), radius)
        self._manager_state = 1
        self._arc_done = 0.0
        self._last_angle = self._angle(da.p_s, da.center_s)

    @staticmethod
    def _angle(p, c):
        return np.arctan2(p.item(1) - c.item(1), p.item(0) - c.item(0))

    def _track_arc(self, mav_pos, center, direction):
        # angle turned so far around the current circle (unwrapped, so that
        # whole helix turns are counted)
        a = self._angle(mav_pos, center)
        step = (a - self._last_angle + np.pi) % (2 * np.pi) - np.pi
        self._arc_done = max(self._arc_done + direction * step, -0.5)
        self._last_angle = a

    def _helix_path(self, center, direction, altitude, Va, radius):
        self._path.type = 'orbit'
        self._path.airspeed = Va
        self._path.orbit_center = np.array([center.item(0), center.item(1), -altitude])
        self._path.orbit_radius = radius
        self._path.orbit_direction = direction

    def _initialize_pointers(self):
        if self._num_waypoints >= 3:
            self._ptr_previous = 0
            self._ptr_current = 1
            self._ptr_next = 2
        else:
            print('Error Path Manager: need at least three waypoints')

    def _increment_pointers(self):
        self._ptr_previous = (self._ptr_previous + 1) % self._num_waypoints
        self._ptr_current = (self._ptr_current + 1) % self._num_waypoints
        self._ptr_next = (self._ptr_next + 1) % self._num_waypoints

    def _construct_line(self, waypoints: MsgWaypoints):
        previous = waypoints.ned[:, self._ptr_previous:self._ptr_previous+1]
        current = waypoints.ned[:, self._ptr_current:self._ptr_current+1]
        q_prev = (current - previous) / np.linalg.norm(current - previous)
        self._halfspace_n = q_prev
        self._halfspace_r = current
        self._path.type = 'line'
        self._path.airspeed = waypoints.airspeed.item(self._ptr_current)
        self._path.line_origin = previous.flatten()
        self._path.line_direction = q_prev.flatten()

    def _construct_fillet_line(self, waypoints: MsgWaypoints, radius: float):
        previous = waypoints.ned[:, self._ptr_previous:self._ptr_previous+1]
        current = waypoints.ned[:, self._ptr_current:self._ptr_current+1]
        next_wp = waypoints.ned[:, self._ptr_next:self._ptr_next+1]
        q_prev = (current - previous) / np.linalg.norm(current - previous)
        q_curr = (next_wp - current) / np.linalg.norm(next_wp - current)
        angle = np.arccos(-q_prev.T @ q_curr)
        z = current - (radius / np.tan(angle/2)) * q_prev
        self._halfspace_r = z
        self._halfspace_n = q_prev
        self._path.type = 'line'
        self._path.airspeed = waypoints.airspeed.item(self._ptr_current)
        self._path.line_origin = z.flatten()
        self._path.line_direction = q_prev.flatten()

    def _construct_fillet_circle(self, waypoints: MsgWaypoints, radius: float):
        previous = waypoints.ned[:, self._ptr_previous:self._ptr_previous+1]
        current = waypoints.ned[:, self._ptr_current:self._ptr_current+1]
        next_wp = waypoints.ned[:, self._ptr_next:self._ptr_next+1]
        q_prev = (current - previous) / np.linalg.norm(current - previous)
        q_curr = (next_wp - current) / np.linalg.norm(next_wp - current)
        angle = np.arccos(np.clip(-q_prev.T @ q_curr, -1.0, 1.0)).item()
        c = current - (radius / np.sin(angle / 2)) * (q_prev - q_curr) / np.linalg.norm(q_prev - q_curr)
        z2 = current + (radius / np.tan(angle / 2)) * q_curr
        self._path.type = 'orbit'
        self._path.airspeed = waypoints.airspeed.item(self._ptr_current)
        self._path.orbit_center = c.flatten()
        self._path.orbit_radius = radius
        # clockwise (1) for a right turn, counter-clockwise (-1) for a left turn
        self._path.orbit_direction = 1 if (q_prev[0, 0] * q_curr[1, 0] - q_prev[1, 0] * q_curr[0, 0]) > 0 else -1
        self._halfspace_r = z2
        self._halfspace_n = q_curr

    def _construct_dubins_circle_start(self, waypoints: MsgWaypoints, dubins_path: DubinsParameters):
        self._path.type = 'orbit'
        self._path.airspeed = waypoints.airspeed.item(self._ptr_current)
        self._path.orbit_center = dubins_path.center_s.flatten()
        self._path.orbit_radius = dubins_path.radius
        self._path.orbit_direction = dubins_path.dir_s
        self._halfspace_r = dubins_path.r1
        self._halfspace_n = dubins_path.n1

    def _construct_dubins_line(self, waypoints: MsgWaypoints, dubins_path: DubinsParameters):
        self._path.type = 'line'
        self._path.airspeed = waypoints.airspeed.item(self._ptr_current)
        self._path.line_origin = dubins_path.r1.flatten()
        self._path.line_direction = (dubins_path.r2.flatten() - dubins_path.r1.flatten())
        self._path.line_direction /= np.linalg.norm(self._path.line_direction)
        self._halfspace_r = dubins_path.r2
        self._halfspace_n = dubins_path.n1

    def _construct_dubins_circle_end(self, waypoints: MsgWaypoints, dubins_path: DubinsParameters):
        self._path.type = 'orbit'
        self._path.airspeed = waypoints.airspeed.item(self._ptr_current)
        self._path.orbit_center = dubins_path.center_e.flatten()
        self._path.orbit_radius = dubins_path.radius
        self._path.orbit_direction = dubins_path.dir_e
        self._halfspace_r = dubins_path.r3
        self._halfspace_n = dubins_path.n3


    def _inHalfSpace(self, pos: np.ndarray, flip: bool = False) -> bool:
        n = -self._halfspace_n if flip else self._halfspace_n
        distance = (pos - self._halfspace_r).T @ n
        return distance.item() > -1
"""
tour_planner_3d
    - plans a multi-leg 3D tour through the detailed city with the Dubins
      airplane RRT (chapter 12 supplement): each leg is planned from the end
      pose of the previous one, and the legs are joined into one waypoint list
      for the path manager ('dubins_airplane' waypoints)

    The tour: take off low from the south-west field, climb to inspect the top
    of the tallest tower, drop into a park near it (a descending helix), then
    fly back low across the city.
"""
import numpy as np
from message_types.msg_waypoints import MsgWaypoints
from planners.rrt_dubins_airplane import RRTDubinsAirplane
from planners.dubins_airplane import DubinsAirplane


class TourPlanner3D:
    def __init__(self, city, radius, Va=25.0, gamma_max=np.radians(8.0), lateral_margin=15.0):
        self.city = city
        self.lateral_margin = lateral_margin
        self.radius = radius
        self.Va = Va
        self.gamma_max = gamma_max
        self.goals = self._make_goals()
        self.legs = []          # per leg: dict(waypoints, tree, raw)

    def _make_goals(self):
        c = self.city
        top = int(np.argmax(c.b_max[:, 2]))
        tower = 0.5 * (c.b_min[top, :2] + c.b_max[top, :2])
        h_top = c.b_max[top, 2]
        # park nearest to the tower (not the farm fields outside the city)
        parks = [s for s in c.emergency_sites if s['kind'] == 'park']
        park = min(parks, key=lambda s: np.hypot(s['n'] - tower[0], s['e'] - tower[1]))
        start = np.array([40.0, 40.0])
        home = np.array([150.0, c.city_width - 150.0])
        # (north, east, altitude, label); courses are set from the neighbours
        goals = [(start[0], start[1], 30.0, 'take-off field'),
                 (tower[0], tower[1], h_top + 25.0, 'tower inspection'),
                 (park['n'], park['e'], 30.0, 'park (low pass)'),
                 (home[0], home[1], 45.0, 'home')]
        self.tower = (tower, h_top)
        self.park = park
        out = []
        for i, (n, e, h, label) in enumerate(goals):
            if i == 0:
                d = np.array(goals[1][0:2]) - np.array([n, e])
            elif i == len(goals) - 1:
                d = np.array([n, e]) - np.array(goals[i - 1][0:2])
            else:
                d = np.array(goals[i + 1][0:2]) - np.array(goals[i - 1][0:2])
            out.append(dict(ned=np.array([[n], [e], [-h]]), chi=float(np.arctan2(d[1], d[0])), label=label))
        return out

    def plan(self, seed=None, h_min=25.0, h_max=None):
        if seed is not None:
            np.random.seed(seed)
        if h_max is None:
            h_max = self.city.building_max_height + 45.0
        wp = MsgWaypoints()
        wp.type = 'dubins_airplane'
        self.legs = []
        for k in range(len(self.goals) - 1):
            a, b = self.goals[k], self.goals[k + 1]
            rrt = RRTDubinsAirplane(gamma_max=self.gamma_max, h_min=h_min, h_max=h_max,
                                    lateral_margin=self.lateral_margin)
            # the take-off point and the low pass over the park sit below h_min
            # over open ground, which is allowed at the ends of a leg
            rrt.h_min = min(h_min, -a['ned'].item(2), -b['ned'].item(2))
            leg = rrt.update(np.vstack((a['ned'], [[a['chi']]])), np.vstack((b['ned'], [[b['chi']]])),
                             self.Va, self.city, self.radius)
            if leg.num_waypoints == 0:
                raise RuntimeError(f'no path found for leg {k + 1} ({a["label"]} -> {b["label"]})')
            self.legs.append(dict(waypoints=leg, tree=rrt.tree, raw=rrt.waypoints_not_smooth,
                                  label=f'{a["label"]} -> {b["label"]}'))
            first = 0 if k == 0 else 1          # do not repeat the joining waypoint
            for i in range(first, leg.num_waypoints):
                wp.add(leg.ned[:, i:i + 1], self.Va, leg.course.item(i), np.inf, np.inf, np.inf)
        self.waypoints = wp
        return wp

    def path_points(self, step=4.0):
        '''points (N x 3, NED) along the whole planned 3D path'''
        d = DubinsAirplane(self.gamma_max)
        wp, pts = self.waypoints, []
        for i in range(wp.num_waypoints - 1):
            d.update(wp.ned[:, i:i + 1], wp.course.item(i), wp.ned[:, i + 1:i + 2], wp.course.item(i + 1), self.radius)
            pts.append(d.compute_points(step))
        return np.vstack(pts)

    def tree_segments(self, step=10.0):
        '''line segments (pairs of NED points) of every RRT tree edge, all legs'''
        d = DubinsAirplane(self.gamma_max)
        segs = []
        for leg in self.legs:
            tr = leg['tree']
            for i in range(1, tr.num_waypoints):
                j = int(tr.parent.item(i))
                d.update(tr.ned[:, j:j + 1], tr.course.item(j), tr.ned[:, i:i + 1], tr.course.item(i), self.radius)
                if np.isfinite(d.length):
                    p = d.compute_points(step)
                    segs.append(np.repeat(p, 2, axis=0)[1:-1])
        return np.vstack(segs) if segs else np.zeros((2, 3))

    def leg_summary(self):
        d = DubinsAirplane(self.gamma_max)
        out = []
        wp = self.waypoints
        for i in range(wp.num_waypoints - 1):
            d.update(wp.ned[:, i:i + 1], wp.course.item(i), wp.ned[:, i + 1:i + 2], wp.course.item(i + 1), self.radius)
            out.append(dict(case=d.case, turns=d.num_turns, gamma=np.degrees(d.gamma), length=d.length,
                            h0=-wp.ned[2, i], h1=-wp.ned[2, i + 1]))
        return out

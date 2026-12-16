"""
rrt_dubins_airplane
    - RRT path planner in 3D with Dubins airplane edges (chapter 12 supplement)

    Like the 2D Dubins RRT, but every node also has an altitude: the tree can
    climb over low buildings and weave around tall ones, and every edge is a
    flyable 3D path (minimum turn radius, flight-path angle at most gamma_max).
    Large altitude changes become climbing or descending helices.
"""
import numpy as np
from message_types.msg_waypoints import MsgWaypoints
from planners.dubins_airplane import DubinsAirplane


class RRTDubinsAirplane:
    def __init__(self, gamma_max=np.radians(8.0), h_min=40.0, h_max=None,
                 clearance=15.0, lateral_margin=10.0, num_paths=5, max_iterations=3000):
        self.gamma_max = gamma_max
        self.h_min = h_min              # never plan below this altitude
        self.h_max = h_max              # default: a little above the tallest building
        self.clearance = clearance      # vertical clearance above roofs
        self.lateral_margin = lateral_margin  # horizontal clearance from walls (detailed city)
        self.num_paths = num_paths      # branches that reach the goal before choosing
        self.max_iterations = max_iterations
        self.path = DubinsAirplane(gamma_max)
        self.tree = MsgWaypoints()
        self.waypoints_not_smooth = MsgWaypoints()

    def update(self, start_pose, end_pose, Va, world_map, radius):
        """start_pose, end_pose: [north, east, down, course] (4x1)"""
        self.segment_length = 4 * radius
        if self.h_max is None:
            self.h_max = _max_height(world_map) + 40.0
        tree = MsgWaypoints()
        tree.type = 'dubins_airplane'
        tree.add(ned=start_pose[0:3], airspeed=Va, course=start_pose.item(3),
                 cost=0, parent=-1, connect_to_goal=0)
        found, it = 0, 0
        while found < self.num_paths and it < self.max_iterations:
            if self._extend(tree, end_pose, Va, world_map, radius):
                found += 1
            it += 1
        self.tree = tree
        if found == 0:
            print('[RRT Dubins airplane] Warning: no path to the goal found.')
            self.waypoints_not_smooth = MsgWaypoints()
            return MsgWaypoints()
        print(f'[RRT Dubins airplane] {tree.num_waypoints} nodes, {found} paths to the goal, {it} iterations')
        self.waypoints_not_smooth = self._minimum_path(tree, end_pose)
        return self._smooth(self.waypoints_not_smooth, world_map, radius)

    # ------------------------------------------------------------------
    def _extend(self, tree, end_pose, Va, world_map, radius):
        width = _city_width(world_map)
        target = np.array([[width * np.random.rand()], [width * np.random.rand()],
                           [-np.random.uniform(self.h_min, self.h_max)]])
        # nearest node, measured horizontally (altitude is cheap to change on the way)
        d = np.linalg.norm(tree.ned[0:2] - target[0:2], axis=0)
        idx = int(np.argmin(d))
        near = tree.ned[:, idx:idx + 1]
        q = target[0:2] - near[0:2]
        if np.linalg.norm(q) < 1e-6:
            return False
        q = q / np.linalg.norm(q)
        new = np.vstack((near[0:2] + self.segment_length * q, [[0.]]))
        # move toward the sampled altitude, by up to 1.5x what a straight climb allows
        dh_max = 1.5 * self.segment_length * np.tan(self.gamma_max)
        h_near = -near.item(2)
        h_new = h_near + np.clip(-target.item(2) - h_near, -dh_max, dh_max)
        new[2, 0] = -np.clip(h_new, self.h_min, self.h_max)
        chi = np.arctan2(q.item(1), q.item(0))
        if self._collision(near, tree.course.item(idx), new, chi, world_map, radius):
            return False
        cost = tree.cost.item(idx) + self.path.length
        connects = 0
        if np.linalg.norm(new[0:2] - end_pose[0:2]) >= 3 * radius \
                and not self._collision(new, chi, end_pose[0:3], end_pose.item(3), world_map, radius):
            connects = 1
        tree.add(ned=new, airspeed=Va, course=chi, cost=cost, parent=idx, connect_to_goal=connects)
        return connects == 1

    def _collision(self, p0, chi0, p1, chi1, world_map, radius):
        self.path.update(p0, chi0, p1, chi1, radius)
        if not np.isfinite(self.path.length):
            return True
        for p in self.path.compute_points(step=8.0):
            if -p[2] < self.h_min - 1e-6 or \
                    -p[2] - _height_at(world_map, p[0], p[1], self.lateral_margin) < self.clearance:
                return True
        return False

    def _minimum_path(self, tree, end_pose):
        ends = [i for i in range(tree.num_waypoints) if tree.connect_to_goal.item(i) == 1]
        # cost to the goal = cost to the node + the last leg
        total = []
        for i in ends:
            self.path.update(tree.ned[:, i:i + 1], tree.course.item(i), end_pose[0:3],
                             end_pose.item(3), self.segment_length / 4)
            total.append(tree.cost.item(i) + self.path.length)
        node = ends[int(np.argmin(total))]
        chain = [node]
        while tree.parent.item(chain[0]) >= 0:
            chain.insert(0, int(tree.parent.item(chain[0])))
        wp = MsgWaypoints()
        wp.type = tree.type
        for i in chain:
            wp.add(tree.ned[:, i:i + 1], tree.airspeed.item(i), tree.course.item(i), np.inf, np.inf, np.inf)
        wp.add(end_pose[0:3], tree.airspeed.item(-1), end_pose.item(3), np.inf, np.inf, np.inf)
        return wp

    def _smooth(self, wp, world_map, radius):
        # from each kept node, jump to the furthest later node reachable with a
        # collision-free 3D Dubins path
        def pose(i):
            return wp.ned[:, i:i + 1], wp.course.item(i)
        N = wp.num_waypoints
        keep, i = [0], 0
        while i < N - 1:
            j = N - 1
            while j > i + 1:
                (a, ca), (b, cb) = pose(i), pose(j)
                if np.linalg.norm(a[0:2] - b[0:2]) >= 3 * radius \
                        and not self._collision(a, ca, b, cb, world_map, radius):
                    break
                j -= 1
            keep.append(j)
            i = j
        if len(keep) < 3:              # the path manager needs at least three waypoints
            keep = list(range(N))
        out = MsgWaypoints()
        out.type = wp.type
        for k in keep:
            out.add(wp.ned[:, k:k + 1], wp.airspeed.item(k), wp.course.item(k), np.inf, np.inf, np.inf)
        return out


# --- maps: the book's chapter 12 map (MsgWorldMap) or the detailed city (MsgCityMap)
def _height_at(world_map, n, e, margin=0.0):
    if hasattr(world_map, 'max_height_along'):
        return world_map.max_height_along((n, e), (n, e), margin=margin)
    d_n = np.abs(n - world_map.building_north)
    d_e = np.abs(e - world_map.building_east)
    i, j = int(np.argmin(d_n)), int(np.argmin(d_e))
    if d_n.min() < world_map.building_width and d_e.min() < world_map.building_width:
        return world_map.building_height[i, j]
    return 0.0


def _max_height(world_map):
    if hasattr(world_map, 'building_height'):
        return float(np.max(world_map.building_height))
    return float(world_map.building_max_height)


def _city_width(world_map):
    return world_map.city_width

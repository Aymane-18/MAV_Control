# rrt dubins path planner for mavsim_python
import numpy as np
from message_types.msg_waypoints import MsgWaypoints
from planners.dubins_parameters import DubinsParameters


class RRTDubins:
    def __init__(self):
        self.segment_length = 450  # standard length of path segments
        self.dubins_path = DubinsParameters()

    def update(self, start_pose, end_pose, Va, world_map, radius):
        self.segment_length = 4 * radius
        tree = MsgWaypoints()
        tree.type = 'dubins'

        # add the start pose to the tree
        tree.add(ned=start_pose[0:3], airspeed=Va, course=start_pose.item(3),
                 cost=0, parent=-1, connect_to_goal=0)

        # grow the tree until it has a few branches that reach the goal, so the
        # cheapest one can be chosen
        num_paths = 0
        iterations = 0
        max_iterations = 2000
        while num_paths < 3 and iterations < max_iterations:
            if self.extendTree(tree, end_pose, Va, world_map, radius):
                num_paths += 1
            iterations += 1
        if num_paths == 0:
            print('[RRT Dubins] Warning: no path to the goal found.')
            self.waypoints_not_smooth = MsgWaypoints()
            self.tree = tree
            return MsgWaypoints()

        # find path with minimum cost to end_node, then smooth it
        waypoints_not_smooth = findMinimumPath(tree, end_pose)
        waypoints = self.smoothPath(waypoints_not_smooth, world_map, radius)
        self.waypoints_not_smooth = waypoints_not_smooth
        self.tree = tree
        return waypoints

    def extendTree(self, tree, end_pose, Va, world_map, radius):
        # extend tree by randomly selecting pose and extending tree toward that pose
        random_pose = randomPose(world_map, end_pose.item(2))

        # nearest node in the tree
        dists = np.linalg.norm(tree.ned - random_pose[0:3], axis=0)
        idx = int(np.argmin(dists))
        nearest = column(tree.ned, idx)

        # new node a fixed distance toward the random pose, heading along the
        # line from its parent
        q = random_pose[0:3] - nearest
        if np.linalg.norm(q) < 1e-6:
            return False
        q = q / np.linalg.norm(q)
        new_ned = nearest + self.segment_length * q
        new_chi = np.arctan2(q.item(1), q.item(0))
        new_pose = np.vstack((new_ned, [[new_chi]]))
        parent_pose = np.vstack((nearest, [[tree.course.item(idx)]]))

        if self.collision(parent_pose, new_pose, world_map, radius):
            return False
        cost = tree.cost.item(idx) + self.dubins_path.length

        # can the new node reach the goal?
        connects = 0
        if distance(new_pose, end_pose) >= 3 * radius \
                and not self.collision(new_pose, end_pose, world_map, radius):
            connects = 1
        tree.add(ned=new_ned, airspeed=Va, course=new_chi, cost=cost,
                 parent=idx, connect_to_goal=connects)
        return connects == 1

    def collision(self, start_pose, end_pose, world_map, radius):
        # check to see of path from start_pose to end_pose colliding with world_map
        self.dubins_path.update(start_pose[0:3], start_pose.item(3),
                                end_pose[0:3], end_pose.item(3), radius)
        if not np.isfinite(self.dubins_path.length):
            return True
        points = densify(self.dubins_path.compute_points(), spacing=10.)
        for p in points:
            if heightAboveGround(world_map, p.reshape(3, 1)) <= 0:
                return True
        return False

    def process_app(self):
        self.planner_viewer.process_app()

    def smoothPath(self, waypoints, world_map, radius):
        # smooth the waypoint path: from each kept node, skip ahead to the furthest
        # node that can be reached with a collision-free Dubins path
        def pose(i):
            return np.vstack((column(waypoints.ned, i), [[waypoints.course.item(i)]]))

        N = waypoints.num_waypoints
        smooth = [0]  # add the first waypoint
        i = 0
        while i < N - 1:
            j = N - 1
            while j > i + 1:
                if distance(pose(i), pose(j)) >= 3 * radius \
                        and not self.collision(pose(i), pose(j), world_map, radius):
                    break
                j -= 1
            smooth.append(j)
            i = j
        # the path manager needs at least three waypoints
        if len(smooth) < 3:
            smooth = list(range(N))

        # construct smooth waypoint path
        smooth_waypoints = MsgWaypoints()
        for k in smooth:
            smooth_waypoints.add(column(waypoints.ned, k), waypoints.airspeed.item(k),
                                 waypoints.course.item(k), np.inf, np.inf, np.inf)
        smooth_waypoints.type = waypoints.type
        return smooth_waypoints


def densify(points, spacing):
    # insert points so that consecutive points are at most `spacing` apart
    out = [points[0]]
    for p0, p1 in zip(points[:-1], points[1:]):
        n = int(np.ceil(np.linalg.norm(p1 - p0) / spacing))
        for s in range(1, n + 1):
            out.append(p0 + (p1 - p0) * s / n)
    return np.array(out)


def findMinimumPath(tree, end_pose):
    # find the lowest cost path to the end node

    # find nodes that connect to end_node
    connecting_nodes = []
    for i in range(tree.num_waypoints):
        if tree.connect_to_goal.item(i) == 1:
            connecting_nodes.append(i)
    # find minimum cost last node
    idx = np.argmin(tree.cost[connecting_nodes])
    # construct lowest cost path order
    path = [connecting_nodes[idx]]  # last node that connects to end node
    parent_node = tree.parent.item(connecting_nodes[idx])
    while parent_node >= 1:
        path.insert(0, int(parent_node))
        parent_node = tree.parent.item(int(parent_node))
    path.insert(0, 0)
    # construct waypoint path
    waypoints = MsgWaypoints()
    for i in path:
        waypoints.add(column(tree.ned, i),
                      tree.airspeed.item(i),
                      tree.course.item(i),
                      np.inf,
                      np.inf,
                      np.inf)
    waypoints.add(end_pose[0:3],
                  tree.airspeed[-1],
                  end_pose.item(3),
                  np.inf,
                  np.inf,
                  np.inf)
    waypoints.type = tree.type
    return waypoints


def distance(start_pose, end_pose):
    # compute distance between start and end pose
    d = np.linalg.norm(start_pose[0:3] - end_pose[0:3])
    return d


def heightAboveGround(world_map, point):
    # find the altitude of point above ground level
    point_height = -point.item(2)
    tmp = np.abs(point.item(0)-world_map.building_north)
    d_n = np.min(tmp)
    idx_n = np.argmin(tmp)
    tmp = np.abs(point.item(1)-world_map.building_east)
    d_e = np.min(tmp)
    idx_e = np.argmin(tmp)
    if (d_n<world_map.building_width) and (d_e<world_map.building_width):
        map_height = world_map.building_height[idx_n, idx_e]
    else:
        map_height = 0
    h_agl = point_height - map_height
    return h_agl


def randomPose(world_map, pd):
    # generate a random pose
    pn = world_map.city_width * np.random.rand()
    pe = world_map.city_width * np.random.rand()
    chi = 0
    pose = np.array([[pn], [pe], [pd], [chi]])
    return pose


def mod(x):
    # force x to be between 0 and 2*pi
    while x < 0:
        x += 2*np.pi
    while x > 2*np.pi:
        x -= 2*np.pi
    return x


def column(A, i):
    # extracts the ith column of A and return column vector
    tmp = A[:, i]
    col = tmp.reshape(A.shape[0], 1)
    return col
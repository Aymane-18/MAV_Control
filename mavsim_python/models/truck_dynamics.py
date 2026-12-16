"""
truck_dynamics
    - ground vehicle for chapter 16: drives along the streets of a
      MsgCityMap at constant speed, mostly straight on, turning left or
      right at some intersections, never reversing unless at a dead end
    - same interface as TargetDynamics: update(), position(), velocity()
"""
import numpy as np


class TruckDynamics:
    def __init__(self, Ts, city, speed=12.0, p_straight=0.6, rng=None):
        self.Ts = Ts
        self.city = city
        self.speed = speed
        self.p_straight = p_straight
        self.rng = rng if rng is not None else np.random.default_rng()
        N = city.num_city_blocks
        # start at a random intersection away from the edge, heading along an open street
        while True:
            self.node = (int(self.rng.integers(1, N)), int(self.rng.integers(1, N)))
            options = self._exits(self.node, None)
            if options:
                break
        self.next_node = options[self.rng.integers(len(options))]
        self.s = 0.0                     # distance travelled along the current street
        self.heading = self._dir_angle(self.node, self.next_node)

    # ---- street graph helpers
    def _xy(self, node):
        return np.array([node[0] * self.city.block, node[1] * self.city.block])

    def _dir_angle(self, a, b):
        d = self._xy(b) - self._xy(a)
        return np.arctan2(d[1], d[0])

    def _exits(self, node, came_from):
        out = []
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nb = (node[0] + di, node[1] + dj)
            if nb != came_from and self.city.street_open(node, nb):
                out.append(nb)
        return out

    def _choose(self):
        prev, here = self.node, self.next_node
        options = self._exits(here, prev)
        if not options:                         # dead end: turn around
            return prev
        straight = (2 * here[0] - prev[0], 2 * here[1] - prev[1])
        if straight in options and self.rng.random() < self.p_straight:
            return straight
        turns = [o for o in options if o != straight] or options
        return turns[self.rng.integers(len(turns))]

    # ---- public interface
    def update(self):
        self.s += self.speed * self.Ts
        L = self.city.block
        while self.s >= L:
            self.s -= L
            new_next = self._choose()
            self.node, self.next_node = self.next_node, new_next
        # smooth the drawn heading through the corner
        target = self._dir_angle(self.node, self.next_node)
        err = (target - self.heading + np.pi) % (2 * np.pi) - np.pi
        self.heading += np.clip(err, -1.5 * self.Ts, 1.5 * self.Ts)

    def position(self):
        a, b = self._xy(self.node), self._xy(self.next_node)
        p = a + (b - a) * self.s / self.city.block
        # drive on the right-hand lane
        d = (b - a) / self.city.block
        p = p + 4.0 * np.array([-d[1], d[0]])
        return np.array([[p[0]], [p[1]], [0.0]])

    def velocity(self):
        a, b = self._xy(self.node), self._xy(self.next_node)
        d = (b - a) / self.city.block
        return np.array([[self.speed * d[0]], [self.speed * d[1]], [0.0]])

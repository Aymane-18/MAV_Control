"""
msg_city_map
    - a city for chapters 15 and 16: a street grid, buildings of varied size and
      height (downtown towers, mid-rise ring, houses at the edge), parks,
      and farmland around the city
    - the same map is used by the physics (collisions, camera line of
      sight, emergency landing sites) and by the 3D viewer

    Coordinates are north-east (m). Streets run along the lines
    north = k * block and east = k * block, k = 0 .. num_city_blocks.
"""
import numpy as np


class MsgCityMap:
    def __init__(self, seed=None, num_blocks=8, block=250., street=30.):
        rng = np.random.default_rng(seed)
        self.num_city_blocks = num_blocks
        self.block = block                       # distance between street center lines
        self.street = street                     # street width
        self.city_width = num_blocks * block
        # names used by TargetDynamics and older code
        self.street_width = street
        self.building_width = block - street
        self.farm_margin = 700.                  # farmland around the city

        # ---- parks: one large central-west park (two blocks), a few small ones
        self.park_blocks = set()
        big = [(5, 1), (6, 1)]                   # (block north index, block east index)
        self.park_blocks.update(big)
        candidates = [(i, j) for i in range(num_blocks) for j in range(num_blocks)
                      if (i, j) not in self.park_blocks and not self._downtown(i, j)]
        for k in rng.choice(len(candidates), 3, replace=False):
            self.park_blocks.add(candidates[k])
        # streets that run between the two blocks of the big park are removed
        self.closed_edges = {((6, 1), (6, 2))}   # node pair: street from (6,1) to (6,2)

        # ---- buildings: rows of [n_center, e_center, half_n, half_e, height, style]
        rows = []
        for i in range(num_blocks):
            for j in range(num_blocks):
                if (i, j) in self.park_blocks:
                    continue
                n0 = i * block + street / 2
                e0 = j * block + street / 2
                size = block - street
                rows += self._fill_block(rng, i, j, n0, e0, size)
        b = np.array(rows)
        self.buildings = b
        self.b_min = np.column_stack((b[:, 0] - b[:, 2], b[:, 1] - b[:, 3], np.zeros(len(b))))
        self.b_max = np.column_stack((b[:, 0] + b[:, 2], b[:, 1] + b[:, 3], b[:, 4]))
        self.building_max_height = b[:, 4].max()

        # ---- trees in parks and along the farm roads
        self.trees = self._make_trees(rng)

        # ---- emergency landing sites: parks and fields around the city
        self.emergency_sites = self._make_sites()

    # ------------------------------------------------------------------ layout
    def _downtown(self, i, j):
        c = (self.num_city_blocks - 1) / 2
        return abs(i - c) <= 1 and abs(j - c) <= 1

    def _zone(self, i, j):
        c = (self.num_city_blocks - 1) / 2
        r = max(abs(i - c), abs(j - c))
        return 'downtown' if r <= 1 else ('midrise' if r <= 2.5 else 'houses')

    def _fill_block(self, rng, i, j, n0, e0, size):
        zone = self._zone(i, j)
        out = []
        if zone == 'downtown':
            lots = 2
            for a in range(lots):
                for c in range(lots):
                    if rng.random() < 0.15:
                        continue  # plaza
                    lot = size / lots
                    w_n = lot * rng.uniform(0.55, 0.8) / 2
                    w_e = lot * rng.uniform(0.55, 0.8) / 2
                    h = rng.uniform(55, 125)
                    out.append([n0 + (a + 0.5) * lot, e0 + (c + 0.5) * lot, w_n, w_e, h,
                                rng.integers(0, 3)])            # glass / steel styles
        elif zone == 'midrise':
            lots = 3
            for a in range(lots):
                for c in range(lots):
                    if rng.random() < 0.2:
                        continue
                    lot = size / lots
                    w_n = lot * rng.uniform(0.5, 0.75) / 2
                    w_e = lot * rng.uniform(0.5, 0.75) / 2
                    out.append([n0 + (a + 0.5) * lot, e0 + (c + 0.5) * lot, w_n, w_e,
                                rng.uniform(15, 50), rng.integers(3, 6)])  # brick / concrete
        else:
            lots = 4
            for a in range(lots):
                for c in range(lots):
                    if rng.random() < 0.25:
                        continue
                    lot = size / lots
                    w = lot * rng.uniform(0.35, 0.55) / 2
                    out.append([n0 + (a + 0.5) * lot + rng.uniform(-4, 4),
                                e0 + (c + 0.5) * lot + rng.uniform(-4, 4), w, w * rng.uniform(0.8, 1.3),
                                rng.uniform(6, 14), rng.integers(6, 9)])   # houses
        return out

    def park_bounds(self):
        # merged rectangles [n_min, n_max, e_min, e_max] of the parks
        out = []
        done = set()
        for (i, j) in sorted(self.park_blocks):
            if (i, j) in done:
                continue
            n_min, e_min = i * self.block + self.street / 2, j * self.block + self.street / 2
            n_max, e_max = (i + 1) * self.block - self.street / 2, (j + 1) * self.block - self.street / 2
            if (i + 1, j) in self.park_blocks and (i, j) in [(5, 1)]:
                n_max = (i + 2) * self.block - self.street / 2
                done.add((i + 1, j))
            done.add((i, j))
            out.append([n_min, n_max, e_min, e_max])
        return out

    def _make_trees(self, rng):
        trees = []
        for (n_min, n_max, e_min, e_max) in self.park_bounds():
            area = (n_max - n_min) * (e_max - e_min)
            for _ in range(int(area / 1800)):
                n = rng.uniform(n_min + 8, n_max - 8)
                e = rng.uniform(e_min + 8, e_max - 8)
                # keep a clear lawn in the middle of each park for emergency landings
                cn, ce = (n_min + n_max) / 2, (e_min + e_max) / 2
                if abs(n - cn) < (n_max - n_min) * 0.3 and abs(e - ce) < (e_max - e_min) * 0.3:
                    continue
                trees.append([n, e, rng.uniform(6, 12)])
        # windbreak rows along the farmland
        W, m = self.city_width, self.farm_margin
        for x in np.arange(-m + 50, W + m - 50, 18):
            for y in (-m * 0.55, W + m * 0.55):
                if rng.random() < 0.85:
                    trees.append([y + rng.uniform(-3, 3), x, rng.uniform(7, 11)])
                    trees.append([x, y + rng.uniform(-3, 3), rng.uniform(7, 11)])
        return np.array(trees)

    def _make_sites(self):
        # each site: center (n, e), half sizes of the clear area, and its kind
        sites = []
        for (n_min, n_max, e_min, e_max) in self.park_bounds():
            sites.append(dict(n=(n_min + n_max) / 2, e=(e_min + e_max) / 2,
                              half_n=(n_max - n_min) / 2 - 15, half_e=(e_max - e_min) / 2 - 15,
                              kind='park'))
        W, m = self.city_width, self.farm_margin
        for k in range(4):
            c = (k + 0.5) * W / 4
            for (n, e) in ((-m * 0.27, c), (W + m * 0.27, c), (c, -m * 0.27), (c, W + m * 0.27)):
                sites.append(dict(n=n, e=e, half_n=150., half_e=150., kind='field'))
        return sites

    # ------------------------------------------------------------------ queries
    def height_at(self, n, e):
        inside = (n >= self.b_min[:, 0]) & (n <= self.b_max[:, 0]) & \
                 (e >= self.b_min[:, 1]) & (e <= self.b_max[:, 1])
        return float(self.b_max[inside, 2].max()) if inside.any() else 0.0

    def segment_hits(self, p0, p1, margin=0.0):
        """True if the straight segment p0 -> p1 (NED, 3-vectors) passes through a
        building (inflated by margin). Slab test against all boxes at once."""
        a = np.array([p0[0], p0[1], -p0[2]], dtype=float)  # north, east, up
        b = np.array([p1[0], p1[1], -p1[2]], dtype=float)
        d = b - a
        lo = self.b_min - [margin, margin, 0]
        hi = self.b_max + [margin, margin, margin]
        with np.errstate(divide='ignore', invalid='ignore'):
            t1 = (lo - a) / d
            t2 = (hi - a) / d
        tmin = np.where(np.isnan(t1), -np.inf, np.minimum(t1, t2))
        tmax = np.where(np.isnan(t2), np.inf, np.maximum(t1, t2))
        # axis with zero direction: inside slab or not
        for k in range(3):
            if abs(d[k]) < 1e-12:
                inside = (a[k] >= lo[:, k]) & (a[k] <= hi[:, k])
                tmin[:, k] = np.where(inside, -np.inf, np.inf)
                tmax[:, k] = np.where(inside, np.inf, -np.inf)
        t_enter = tmin.max(axis=1)
        t_exit = tmax.min(axis=1)
        return bool(np.any((t_enter <= t_exit) & (t_exit >= 0) & (t_enter <= 1)))

    def max_height_along(self, p0_ne, p1_ne, margin=10.0):
        """highest roof within `margin` of the ground track p0 -> p1 (north, east)"""
        a = np.asarray(p0_ne, float); b = np.asarray(p1_ne, float)
        L = np.linalg.norm(b - a)
        n_pts = max(2, int(L / 10))
        pts = a + np.outer(np.linspace(0, 1, n_pts), b - a)
        h = 0.0
        lo = self.b_min[:, :2] - margin
        hi = self.b_max[:, :2] + margin
        for chunk in np.array_split(pts, max(1, n_pts // 50)):
            inside = (chunk[:, None, 0] >= lo[None, :, 0]) & (chunk[:, None, 0] <= hi[None, :, 0]) & \
                     (chunk[:, None, 1] >= lo[None, :, 1]) & (chunk[:, None, 1] <= hi[None, :, 1])
            if inside.any():
                h = max(h, float((inside * self.b_max[None, :, 2]).max()))
        return h

    def in_building(self, n, e, up):
        return up < self.height_at(n, e)

    # street graph for the truck: nodes are intersections (i, j)
    def street_open(self, node_a, node_b):
        key = (min(node_a, node_b), max(node_a, node_b))
        if key in self.closed_edges:
            return False
        (i1, j1), (i2, j2) = node_a, node_b
        N = self.num_city_blocks
        return 0 <= i1 <= N and 0 <= j1 <= N and 0 <= i2 <= N and 0 <= j2 <= N

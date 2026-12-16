"""
city_world_viewer
    - 3D view of the chapter 15 and 16 missions: a textured city with shaded
      buildings, parks, trees and farmland under a sky; the aircraft with
      trails and camera footprints; the truck; the search coverage; the
      shared target estimate; engine-out smoke and the emergency landing
      zone

    Rendering frame: x = east, y = north, z = up.
"""
import os
import numpy as np
import pyqtgraph as pg
import pyqtgraph.opengl as gl
from stl import mesh as stl_mesh
from tools.rotations import euler_to_rotation

R_NED_TO_ENU = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]])
SUN = np.array([-0.45, -0.55, 0.70]); SUN = SUN / np.linalg.norm(SUN)   # from the south-west, 45 deg up

STYLE_COLORS = {  # facade colors by building style
    0: (0.47, 0.62, 0.76), 1: (0.62, 0.67, 0.72), 2: (0.33, 0.43, 0.55),     # glass / steel / dark glass
    3: (0.70, 0.46, 0.36), 4: (0.78, 0.76, 0.72), 5: (0.84, 0.77, 0.62),     # brick / concrete / sandstone
    6: (0.93, 0.91, 0.86), 7: (0.90, 0.84, 0.72), 8: (0.82, 0.86, 0.88),     # houses
}
HOUSE_ROOFS = [(0.62, 0.27, 0.20), (0.45, 0.30, 0.25), (0.38, 0.40, 0.44)]


def _shade(color, normal_enu, ambient=0.55):
    k = ambient + (1 - ambient) * max(0.0, float(np.dot(normal_enu, SUN)))
    return (min(color[0] * k, 1), min(color[1] * k, 1), min(color[2] * k, 1), 1.0)


def transform_from(R_enu, t_enu):
    M = np.eye(4)
    M[0:3, 0:3] = R_enu
    M[0:3, 3] = t_enu
    return pg.Transform3D(*M.flatten())


class CityWorldViewer:
    def __init__(self, app, city, aircraft_colors, size=(1280, 720), plane_scale=7.0,
                 title='Chapter 16 - cooperative search, track and land'):
        self.app = app
        self.city = city
        self.window = gl.GLViewWidget()
        self.window.setWindowTitle(title)
        self.window.resize(*size)
        self.window.setBackgroundColor((200, 220, 238))
        self.window.opts['fov'] = 50
        self._add_sky()
        self._add_ground()
        self._add_buildings()
        self._add_trees()
        self._add_coverage()
        self._add_truck()
        self.planes, self.trails, self.fovs, self.fov_outlines, self.labels, self.rays = [], [], [], [], [], []
        self.shadows = []
        pts = stl_mesh.Mesh.from_file(os.path.join(os.path.dirname(__file__), 'aircraft1.stl')).points.reshape(-1, 3)
        body = plane_scale * pts @ (np.diag([-1, -1, 1]) @ R_NED_TO_ENU.T).T      # body frame (NED axes)
        self._plane_body = body.reshape(-1, 3, 3)       # triangles, body frame (for the shadows)
        faces = np.arange(len(body)).reshape(-1, 3)
        tri = body[faces]
        nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
        # shading baked into the colors: light from above the aircraft (-z body) and ahead
        light = np.array([0.35, 0.2, -0.9]); light /= np.linalg.norm(light)
        k_face = 0.55 + 0.45 * np.abs(nrm @ light)
        for c in aircraft_colors:
            fc = np.column_stack((np.clip(np.outer(k_face, c) * 1.05, 0, 1), np.ones(len(faces))))
            md = gl.MeshData(vertexes=body, faces=faces, faceColors=fc)
            p = gl.GLMeshItem(meshdata=md, smooth=False, shader=None, glOptions='opaque')
            self.window.addItem(p); self.planes.append(p)
            # ground shadow: the same shape flattened onto the ground (shows the height)
            sh = gl.GLMeshItem(vertexes=np.zeros((1, 3, 3)), color=(0.0, 0.0, 0.0, 0.35), smooth=False,
                               shader=None, glOptions='translucent', drawEdges=False)
            self.window.addItem(sh); self.shadows.append(sh)
            tr = gl.GLLinePlotItem(pos=np.zeros((2, 3)), width=2, antialias=True, mode='line_strip')
            tr.setGLOptions('translucent'); self.window.addItem(tr); self.trails.append(tr)
            fv = gl.GLMeshItem(vertexes=np.zeros((4, 3, 3)), color=(c[0], c[1], c[2], 0.13),
                               smooth=False, glOptions='translucent', drawEdges=False)
            self.window.addItem(fv); self.fovs.append(fv)
            fo = gl.GLLinePlotItem(pos=np.zeros((5, 3)), width=1.5, color=(c[0], c[1], c[2], 0.9), antialias=True)
            fo.setGLOptions('translucent'); self.window.addItem(fo); self.fov_outlines.append(fo)
            ry = gl.GLLinePlotItem(pos=np.zeros((2, 3)), width=1.5, color=(1, 1, 0.4, 0.0), antialias=True)
            self.window.addItem(ry); self.rays.append(ry)
            lb = gl.GLTextItem(pos=(0, 0, 0), text='', color=tuple(int(255 * x) for x in c) + (255,))
            self.window.addItem(lb); self.labels.append(lb)
        self.estimate_ring = gl.GLLinePlotItem(pos=np.zeros((2, 3)), width=3, color=(1.0, 0.9, 0.1, 0.0), antialias=True)
        self.estimate_ring.setGLOptions('translucent')
        self.window.addItem(self.estimate_ring)
        self.site_ring = gl.GLLinePlotItem(pos=np.zeros((2, 3)), width=3, color=(1.0, 0.2, 0.15, 0.0), antialias=True)
        self.site_ring.setGLOptions('translucent')   # additive would turn red into yellow over grass
        self.window.addItem(self.site_ring)
        self.site_label = gl.GLTextItem(pos=(0, 0, -100), text='', color=(255, 70, 50, 255))
        self.window.addItem(self.site_label)
        self.package_items, self.package_trails = [], []
        self.ccip = gl.GLLinePlotItem(pos=np.zeros((2, 3)), width=3, mode='lines', color=(1, 1, 1, 0.0), antialias=True)
        self.ccip.setGLOptions('translucent')
        self.window.addItem(self.ccip)
        self.reach_ring = gl.GLLinePlotItem(pos=np.zeros((2, 3)), width=3, color=(1.0, 0.9, 0.2, 0.0), antialias=True)
        self.reach_ring.setGLOptions('translucent')
        self.window.addItem(self.reach_ring)
        self.site_marks = []
        self.smoke = gl.GLScatterPlotItem(pos=np.zeros((1, 3)), size=1, color=(0.3, 0.3, 0.3, 0.0), pxMode=False)
        self.smoke.setGLOptions('translucent')
        self.window.addItem(self.smoke)
        self.window.show()

    # ------------------------------------------------------------ static scene
    def _add_sky(self):
        md = gl.MeshData.sphere(rows=24, cols=48, radius=30000.)
        v = md.vertexes()
        z = np.clip(v[:, 2] / 30000., 0, 1)
        horizon = np.array([0.86, 0.91, 0.96, 1]); zenith = np.array([0.30, 0.55, 0.88, 1])
        colors = horizon + (zenith - horizon) * (z[:, None] ** 0.6)
        colors[v[:, 2] < 0] = (0.55, 0.62, 0.52, 1)   # below the horizon: distant land
        md.setVertexColors(colors)
        sky = gl.GLMeshItem(meshdata=md, smooth=True, shader=None, glOptions='opaque')
        sky.translate(self.city.city_width / 2, self.city.city_width / 2, -50)
        self.window.addItem(sky)

    def _add_ground(self, res=2.0):
        c = self.city
        W, m = c.city_width, c.farm_margin + 900.
        x0 = -m
        n = int((W + 2 * m) / res)
        rng = np.random.default_rng(7)
        xs = x0 + (np.arange(n) + 0.5) * res                 # east (first image axis)
        ys = x0 + (np.arange(n) + 0.5) * res                 # north (second axis)
        E, N = np.meshgrid(xs, ys, indexing='ij')
        img = np.zeros((n, n, 3))
        # farmland patchwork
        field_colors = np.array([(0.47, 0.62, 0.30), (0.62, 0.68, 0.33), (0.76, 0.70, 0.42),
                                 (0.40, 0.55, 0.28), (0.55, 0.47, 0.32), (0.69, 0.74, 0.40)])
        fi = (np.floor((E + 37) / 190).astype(int) * 7 + np.floor((N + 11) / 150).astype(int) * 13) % len(field_colors)
        img[:] = field_colors[fi]
        stripes = 0.04 * np.sin(E / 3.0 + (fi % 2) * N / 3.0)
        img *= (1 + stripes[..., None])
        # city base (pavement / plazas)
        city = (E > -15) & (E < W + 15) & (N > -15) & (N < W + 15)
        img[city] = (0.73, 0.72, 0.69)
        # lawns around the houses and in the parks
        bi, bj = np.floor(N / c.block).astype(int), np.floor(E / c.block).astype(int)
        cc = (c.num_city_blocks - 1) / 2
        ring = np.maximum(np.abs(bi - cc), np.abs(bj - cc))
        lawn = city & (ring > 2.5) & (bi >= 0) & (bj >= 0) & (bi < c.num_city_blocks) & (bj < c.num_city_blocks)
        img[lawn] = (0.50, 0.66, 0.36)
        for (n_min, n_max, e_min, e_max) in c.park_bounds():
            park = (N > n_min) & (N < n_max) & (E > e_min) & (E < e_max)
            img[park] = (0.38, 0.62, 0.30)
            # footpaths across the park
            cx, cy = (e_min + e_max) / 2, (n_min + n_max) / 2
            path = park & ((np.abs((E - cx) - (N - cy)) < 2.5) | (np.abs((E - cx) + (N - cy)) < 2.5) |
                           (np.hypot(E - cx, N - cy) - 45 < 2.5) & (np.hypot(E - cx, N - cy) - 45 > -2.5))
            img[path] = (0.80, 0.76, 0.64)
        # streets: sidewalk, asphalt, lane markings; country roads outside the city
        dn = np.abs(N - np.round(N / c.block) * c.block)
        de = np.abs(E - np.round(E / c.block) * c.block)
        in_city_n = (E > -c.street) & (E < W + c.street)
        in_city_e = (N > -c.street) & (N < W + c.street)
        side = c.street / 2
        # inside the city every grid line is a street; outside, every fourth one
        # continues as a narrow country road
        country_ew = (np.round(N / c.block) % 4 == 0) & (dn < 5)
        country_ns = (np.round(E / c.block) % 4 == 0) & (de < 5)
        city_box = in_city_n & in_city_e
        street_ew = (dn < side) & city_box | country_ew & ~city_box
        street_ns = (de < side) & city_box | country_ns & ~city_box
        # remove streets closed for the big park
        for (a, b) in c.closed_edges:
            n_line = a[0] * c.block
            e_lo, e_hi = min(a[1], b[1]) * c.block + side, max(a[1], b[1]) * c.block - side
            street_ew &= ~((np.abs(N - n_line) < side) & (E > e_lo) & (E < e_hi))
        img[(street_ew | street_ns) & ((dn < side) & (dn > side - 4) | (de < side) & (de > side - 4))] = (0.80, 0.79, 0.76)
        asphalt = (street_ew & (dn < side - 4)) | (street_ns & (de < side - 4))
        img[asphalt] = (0.25, 0.26, 0.28)
        img[asphalt] *= (1 + 0.04 * rng.standard_normal(img[asphalt].shape[:-1]))[..., None]
        dash_ew = street_ew & (dn < 0.4) & ((E % 12) < 6) & ~((de < side))
        dash_ns = street_ns & (de < 0.4) & ((N % 12) < 6) & ~((dn < side))
        img[dash_ew | dash_ns] = (0.95, 0.85, 0.35)
        # crosswalk stripes at intersections
        # crosswalks just outside each intersection, striped across the street
        cross_ew = (dn < side - 4) & (de > side + 1) & (de < side + 6) & ((N % 3) < 1.5)
        cross_ns = (de < side - 4) & (dn > side + 1) & (dn < side + 6) & ((E % 3) < 1.5)
        img[(cross_ew | cross_ns) & city] = (0.93, 0.93, 0.91)
        img *= (1 + 0.03 * rng.standard_normal((n, n)))[..., None]
        rgba = np.concatenate((np.clip(img, 0, 1) * 255, 255 * np.ones((n, n, 1))), axis=2).astype(np.ubyte)
        ground = gl.GLImageItem(rgba)
        ground.scale(res, res, 1)
        ground.translate(x0, x0, 0)
        self.window.addItem(ground)

    def _box_faces(self, b, color, roof_color, verts, faces, colors, pitched=False):
        n, e, hn, he, h = b[0], b[1], b[2], b[3], b[4]
        # corners in ENU: x = east, y = north
        x0, x1, y0, y1 = e - he, e + he, n - hn, n + hn
        base = len(verts)
        verts += [(x0, y0, 0), (x1, y0, 0), (x1, y1, 0), (x0, y1, 0),
                  (x0, y0, h), (x1, y0, h), (x1, y1, h), (x0, y1, h)]
        walls = [((0, 1, 5, 4), (0, -1, 0)), ((1, 2, 6, 5), (1, 0, 0)),
                 ((2, 3, 7, 6), (0, 1, 0)), ((3, 0, 4, 7), (-1, 0, 0))]
        for (a, b_, c_, d), nrm in walls:
            col = _shade(color, np.array(nrm, float))
            faces += [(base + a, base + b_, base + c_), (base + a, base + c_, base + d)]
            colors += [col, col]
        if pitched:
            apex = len(verts)
            verts.append(((x0 + x1) / 2, (y0 + y1) / 2, h + 0.45 * min(hn, he)))
            for (a, b_), nrm in (((4, 5), (0, -1, 1)), ((5, 6), (1, 0, 1)), ((6, 7), (0, 1, 1)), ((7, 4), (-1, 0, 1))):
                col = _shade(roof_color, np.array(nrm, float) / np.sqrt(2), ambient=0.6)
                faces.append((base + a, base + b_, apex)); colors.append(col)
        else:
            col = _shade(roof_color, np.array((0, 0, 1.)), ambient=0.6)
            faces += [(base + 4, base + 5, base + 6), (base + 4, base + 6, base + 7)]
            colors += [col, col]

    def _add_buildings(self):
        verts, faces, colors, floor_lines = [], [], [], []
        rng = np.random.default_rng(3)
        for b in self.city.buildings:
            style = int(b[5])
            color = np.array(STYLE_COLORS[style]) * rng.uniform(0.92, 1.06)
            if style >= 6:
                roof = HOUSE_ROOFS[rng.integers(len(HOUSE_ROOFS))]
                self._box_faces(b, color, roof, verts, faces, colors, pitched=True)
            else:
                roof = (0.52, 0.53, 0.55) if style < 3 else (0.58, 0.56, 0.53)
                self._box_faces(b, color, roof, verts, faces, colors)
                # floor lines on towers and mid-rise buildings
                n, e, hn, he, h = b[0:5]
                step = 4.0 if style < 3 else 3.5
                for z in np.arange(step, h - 1, step):
                    x0, x1, y0, y1 = e - he - 0.15, e + he + 0.15, n - hn - 0.15, n + hn + 0.15
                    floor_lines += [(x0, y0, z), (x1, y0, z), (x1, y0, z), (x1, y1, z),
                                    (x1, y1, z), (x0, y1, z), (x0, y1, z), (x0, y0, z)]
        md = gl.MeshData(vertexes=np.array(verts, float), faces=np.array(faces), faceColors=np.array(colors))
        self.window.addItem(gl.GLMeshItem(meshdata=md, smooth=False, drawEdges=False, glOptions='opaque'))
        if floor_lines:
            fl = gl.GLLinePlotItem(pos=np.array(floor_lines), mode='lines', width=1,
                                   color=(0.18, 0.22, 0.28, 0.35), antialias=True)
            fl.setGLOptions('translucent')        # depth tested: hidden behind walls
            self.window.addItem(fl)

    def _add_trees(self):
        verts, faces, colors = [], [], []
        rng = np.random.default_rng(5)
        k = 7
        ang = np.linspace(0, 2 * np.pi, k, endpoint=False)
        for (n, e, h) in self.city.trees:
            r = 0.38 * h
            g = np.array((0.20, 0.42, 0.18)) * rng.uniform(0.8, 1.2)
            base = len(verts)
            # crown: low-poly double cone
            verts.append((e, n, h * 1.15))
            verts.append((e, n, h * 0.30))
            for a in ang:
                verts.append((e + r * np.cos(a), n + r * np.sin(a), h * 0.62))
            for i in range(k):
                j = (i + 1) % k
                nrm = np.array((np.cos(ang[i] + np.pi / k), np.sin(ang[i] + np.pi / k), 0.7))
                faces.append((base, base + 2 + i, base + 2 + j)); colors.append(_shade(g, nrm / np.linalg.norm(nrm), 0.5))
                nrm[2] = -0.5
                faces.append((base + 1, base + 2 + j, base + 2 + i)); colors.append(_shade(g * 0.8, nrm / np.linalg.norm(nrm), 0.5))
            # trunk
            t0 = len(verts)
            w = 0.35
            verts += [(e - w, n - w, 0), (e + w, n - w, 0), (e + w, n + w, 0), (e - w, n + w, 0),
                      (e - w, n - w, h * 0.35), (e + w, n - w, h * 0.35), (e + w, n + w, h * 0.35), (e - w, n + w, h * 0.35)]
            for a_, b_, c_, d_ in ((0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)):
                faces += [(t0 + a_, t0 + b_, t0 + c_), (t0 + a_, t0 + c_, t0 + d_)]
                colors += [(0.36, 0.25, 0.16, 1)] * 2
        md = gl.MeshData(vertexes=np.array(verts, float), faces=np.array(faces), faceColors=np.array(colors))
        self.window.addItem(gl.GLMeshItem(meshdata=md, smooth=False, drawEdges=False, glOptions='opaque'))

    def _add_coverage(self):
        c = self.city
        self._cov_cell = 20.
        n = int(np.ceil(c.city_width / self._cov_cell))
        self.coverage_item = gl.GLImageItem(np.zeros((n, n, 4), np.ubyte))
        self.coverage_item.scale(self._cov_cell, self._cov_cell, 1)
        self.coverage_item.translate(0, 0, 0.6)
        # blend over the ground without writing depth: fully transparent cells must
        # not hide shadows and markers drawn after it
        from OpenGL import GL
        self.coverage_item.setGLOptions({GL.GL_DEPTH_TEST: True, GL.GL_BLEND: True,
                                         'glBlendFunc': (GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA),
                                         'glDepthMask': (GL.GL_FALSE,)})
        self.coverage_item.setVisible(False)          # shown once there is coverage to show
        self.window.addItem(self.coverage_item)

    def _add_truck(self, scale=1.0):
        """semi-truck with an open cargo bed from viewers/truck.stl (made by
        tools/make_truck_stl.py); the STL attribute of each triangle is its part"""
        from tools.make_truck_stl import PART_COLORS
        m = stl_mesh.Mesh.from_file(os.path.join(os.path.dirname(__file__), 'truck.stl'))
        tri = scale * m.vectors                       # local: x forward, y left, z up
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        light = np.array([0.3, 0.5, 0.8]); light /= np.linalg.norm(light)
        k = 0.55 + 0.45 * np.abs(n @ light)
        base = np.array([PART_COLORS.get(int(p), (0.5, 0.5, 0.5)) for p in m.attr.ravel()])
        colors = np.column_stack((np.clip(base * k[:, None], 0, 1), np.ones(len(tri))))
        verts = tri.reshape(-1, 3)
        faces = np.arange(len(verts)).reshape(-1, 3)
        md = gl.MeshData(vertexes=verts, faces=faces, faceColors=colors)
        self.truck = gl.GLMeshItem(meshdata=md, smooth=False, drawEdges=False, glOptions='opaque')
        self.window.addItem(self.truck)

    # ------------------------------------------------------------ dynamic
    def update(self, mission, show_fov=True):
        c = self.city
        for k, a in enumerate(mission.aircraft):
            s = a.state
            R = R_NED_TO_ENU @ euler_to_rotation(s.phi, s.theta, s.psi)
            pos = np.array([s.east, s.north, max(s.altitude, 0.3)])
            self.planes[k].setTransform(transform_from(R, pos))
            # shadow straight below, on the roof or the ground under the aircraft
            ground = self.city.height_at(s.north, s.east) + 0.8
            tri = self._plane_body @ R.T + pos
            tri[:, :, 2] = ground
            self.shadows[k].setMeshData(vertexes=tri)
            self.shadows[k].setVisible(s.altitude > 0.3)
            # trail fading out
            if len(a.trail) > 1:
                tr = np.array(a.trail)[:, [1, 0, 2]] * [1, 1, -1]
                tr = np.vstack((tr, pos))
                alpha = np.linspace(0.0, 0.9, len(tr))
                col = np.column_stack((np.tile(a.color, (len(tr), 1)), alpha))
                self.trails[k].setData(pos=tr, color=col)
            # camera footprint
            alive = a.mode in ('SEARCH', 'TRACK', 'LAND')
            if show_fov and alive:
                fp = a.camera.footprint(s)
                corners = np.column_stack((fp[:, 1], fp[:, 0], np.full(4, 0.8)))
                tris = np.array([[pos, corners[i], corners[(i + 1) % 4]] for i in range(4)])
                self.fovs[k].setMeshData(vertexes=tris)
                self.fovs[k].setVisible(True)
                self.fov_outlines[k].setData(pos=np.vstack((corners, corners[0])))
                self.fov_outlines[k].setVisible(True)
            else:
                self.fovs[k].setVisible(False)
                self.fov_outlines[k].setVisible(False)
            # sighting ray to the truck
            truck = getattr(mission, 'truck', None)
            tp = truck.position() if truck is not None else None
            if alive and truck is not None and getattr(a, 'sees', False):
                self.rays[k].setData(pos=np.array([pos, (tp.item(1), tp.item(0), 2.0)]), color=(1, 1, 0.4, 0.8))
            else:
                self.rays[k].setData(color=(1, 1, 0.4, 0.0))
            self.labels[k].setData(pos=(pos[0], pos[1], pos[2] + 18), text=f'{a.name}')
        # truck
        if truck is not None:
            hd = truck.heading
            Rt = np.array([[np.sin(hd), -np.cos(hd), 0], [np.cos(hd), np.sin(hd), 0], [0, 0, 1]])  # forward = heading
            self.truck.setTransform(transform_from(Rt, np.array([tp.item(1), tp.item(0), 0.05])))
        self.truck.setVisible(truck is not None)
        # shared estimate
        geo = getattr(mission, 'geo', None)
        if geo is not None and geo.initialized and not geo.lost(mission.t):
            ep = geo.position()
            r = max(3 * geo.sigma_position(), 14.)
            th = np.linspace(0, 2 * np.pi, 48)
            self.estimate_ring.setData(pos=np.column_stack((ep.item(1) + r * np.cos(th), ep.item(0) + r * np.sin(th),
                                                            np.full(48, 1.2))), color=(1.0, 0.85, 0.1, 0.95))
        else:
            self.estimate_ring.setData(color=(1, 1, 0, 0))
        # engine-out: smoke and the emergency landing zone
        eo = [a for a in mission.aircraft if a.engine_out is not None]
        if eo:
            a = eo[0]
            site = a.engine_out.site
            th = np.linspace(0, 2 * np.pi, 64)
            rr = a.engine_out.R_spiral
            self.site_ring.setData(pos=np.column_stack((site['e'] + rr * np.cos(th), site['n'] + rr * np.sin(th),
                                                        np.full(64, 1.0))), color=(1.0, 0.2, 0.15, 0.9))
            self.site_label.setData(pos=(site['e'], site['n'], 30), text='EMERGENCY LZ')
            if a.mode == 'ENGINE OUT' and len(a.trail) > 2:
                tr = np.array(a.trail[-60:])[:, [1, 0, 2]] * [1, 1, -1]
                age = np.linspace(1, 0, len(tr))
                sizes = 3 + 22 * age
                col = np.column_stack((np.full((len(tr), 3), 0.35), 0.55 * (1 - age) + 0.05))
                self.smoke.setData(pos=tr, size=sizes, color=col)
            else:
                self.smoke.setData(color=(0.3, 0.3, 0.3, 0.0))

    def show_path_3d(self, points_ned, color=(0.2, 0.9, 1.0, 0.9), width=3):
        '''a planned 3D path (N x 3, NED) and its drop lines to the ground'''
        pts = np.column_stack((points_ned[:, 1], points_ned[:, 0], -points_ned[:, 2]))
        if not hasattr(self, 'path3d'):
            self.path3d = gl.GLLinePlotItem(pos=pts, width=width, color=color, antialias=True, mode='line_strip')
            self.path3d.setGLOptions('translucent')
            self.window.addItem(self.path3d)
            self.curtain = gl.GLLinePlotItem(pos=np.zeros((2, 3)), width=1, mode='lines', antialias=True)
            self.curtain.setGLOptions('translucent')
            self.window.addItem(self.curtain)
        self.path3d.setData(pos=pts, color=color)
        # thin vertical lines down to the ground every ~60 m show the altitude profile
        sel = pts[::15]
        ground = np.array([self.city.height_at(p[1], p[0]) for p in sel])
        seg = np.empty((2 * len(sel), 3))
        seg[0::2] = sel
        seg[1::2] = np.column_stack((sel[:, 0], sel[:, 1], ground + 0.5))
        self.curtain.setData(pos=seg, color=(color[0], color[1], color[2], 0.25))

    def show_tree_3d(self, segments_ned, color=(1.0, 1.0, 1.0, 0.35)):
        '''RRT tree edges as line segments (2N x 3, NED)'''
        pts = np.column_stack((segments_ned[:, 1], segments_ned[:, 0], -segments_ned[:, 2]))
        if not hasattr(self, 'tree3d'):
            self.tree3d = gl.GLLinePlotItem(pos=pts, width=1, mode='lines', color=color, antialias=True)
            self.tree3d.setGLOptions('translucent')
            self.window.addItem(self.tree3d)
        self.tree3d.setData(pos=pts, color=color)

    def show_goals_3d(self, goals):
        '''pylons and labels at the tour goals: dict(ned=(3x1), label=str)'''
        for g in goals:
            n, e, h = g['ned'].item(0), g['ned'].item(1), -g['ned'].item(2)
            base = self.city.height_at(n, e)
            pole = gl.GLLinePlotItem(pos=np.array([(e, n, base), (e, n, h)]), width=2,
                                     color=(1.0, 0.85, 0.2, 0.9), antialias=True)
            pole.setGLOptions('translucent')
            self.window.addItem(pole)
            th = np.linspace(0, 2 * np.pi, 32)
            ring = gl.GLLinePlotItem(pos=np.column_stack((e + 12 * np.cos(th), n + 12 * np.sin(th), np.full(32, h))),
                                     width=3, color=(1.0, 0.85, 0.2, 0.95), antialias=True)
            ring.setGLOptions('translucent')
            self.window.addItem(ring)
            lb = gl.GLTextItem(pos=(e, n, h + 14), text=f"{g['label']} ({h:.0f} m)", color=(255, 225, 90, 255))
            self.window.addItem(lb)

    def show_reach(self, ring_ne, alpha=0.9):
        '''ground points (N x 2, north-east) of the area still reachable by gliding'''
        if ring_ne is None:
            self.reach_ring.setData(color=(1, 0.9, 0.2, 0.0)); return
        pts = np.column_stack((ring_ne[:, 1], ring_ne[:, 0], np.full(len(ring_ne), 2.0)))
        self.reach_ring.setData(pos=np.vstack((pts, pts[:1])), color=(1.0, 0.9, 0.2, alpha))

    def show_sites(self, sites, reachable, chosen=None):
        '''rings over every emergency landing site: green reachable, grey not, red chosen'''
        th = np.linspace(0, 2 * np.pi, 40)
        while len(self.site_marks) < len(sites):
            it = gl.GLLinePlotItem(pos=np.zeros((2, 3)), width=2.5, antialias=True)
            it.setGLOptions('translucent')
            self.window.addItem(it); self.site_marks.append(it)
        for k, (s_, ok) in enumerate(zip(sites, reachable)):
            if s_ is chosen:
                self.site_marks[k].setData(color=(0, 0, 0, 0)); continue
            r = 0.45 * min(s_['half_n'], s_['half_e'])
            col = (0.2, 0.95, 0.35, 0.95) if ok else (0.55, 0.55, 0.55, 0.6)
            self.site_marks[k].setData(pos=np.column_stack((s_['e'] + r * np.cos(th), s_['n'] + r * np.sin(th),
                                                            np.full(40, 1.5))), color=col)

    def show_packages(self, packages):
        '''packages: list of objects with .position_ned() (3,), .trail (list of NED points)'''
        cube = np.array([(-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1), (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)]) * 0.35
        faces = np.array([(0, 1, 5), (0, 5, 4), (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7), (4, 5, 6), (4, 6, 7)])
        while len(self.package_items) < len(packages):
            col = np.array([(0.80, 0.62, 0.38, 1), (0.70, 0.52, 0.30, 1)] * 5)
            md = gl.MeshData(vertexes=cube, faces=faces, faceColors=col)
            it = gl.GLMeshItem(meshdata=md, smooth=False, glOptions='opaque')
            self.window.addItem(it); self.package_items.append(it)
            tr = gl.GLLinePlotItem(pos=np.zeros((2, 3)), width=2, color=(1.0, 0.85, 0.4, 0.8), antialias=True)
            tr.setGLOptions('translucent')
            self.window.addItem(tr); self.package_trails.append(tr)
        for it, tr, pk in zip(self.package_items, self.package_trails, packages):
            p = pk.position_ned()
            it.resetTransform(); it.translate(p[1], p[0], -p[2])
            it.setVisible(True)
            if len(pk.trail) > 1:
                t = np.array(pk.trail)
                tr.setData(pos=np.column_stack((t[:, 1], t[:, 0], -t[:, 2])))

    def show_ccip(self, point_ne, size=6.0, color=(1.0, 1.0, 1.0, 0.95)):
        '''bomb-sight cross on the ground where the package would land now'''
        if point_ne is None:
            self.ccip.setData(color=(1, 1, 1, 0.0)); return
        n, e = point_ne
        z = 0.9
        self.ccip.setData(pos=np.array([(e - size, n, z), (e + size, n, z), (e, n - size, z), (e, n + size, z)]),
                          color=color)

    def update_coverage(self, coverage):
        self.coverage_item.setVisible(True)
        img = np.zeros(coverage.shape[::-1] + (4,), np.ubyte)
        cov = coverage.T   # coverage[i_north, j_east] -> image[east, north]
        img[cov] = (70, 200, 255, 70)
        self.coverage_item.setData(img)

    def set_camera(self, center_enu, distance, elevation, azimuth, fov=50):
        from pyqtgraph.Qt.QtGui import QVector3D
        self.window.opts['center'] = QVector3D(*[float(x) for x in center_enu])
        self.window.opts['distance'] = distance
        self.window.opts['elevation'] = elevation
        self.window.opts['azimuth'] = azimuth
        self.window.opts['fov'] = fov
        self.window.update()

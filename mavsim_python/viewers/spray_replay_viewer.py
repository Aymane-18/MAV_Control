"""
spray_replay_viewer
    - chapters 28a and 28b: replay of a real spray flight from its recorder.
      A 3D view (crop, the lanes sprayed so far, the application map where
      there is one, the aircraft at its recorded position and direction with
      the spray behind it) beside plots on one time axis (ground speed,
      height, spray flag or boom flow).

    What is recorded: position, direction, speed, altitude changes, the spray
    flag and, for the flow logs, the flow asked for and reported. What is
    not: bank and pitch (worked out from the track) and height above ground
    (the ground is placed 3 m under the lowest spraying).

    Rendering frame: x = east, y = north, z = up. True scale, except the
    aircraft, drawn plane_scale times its size.
"""
import csv, json, os
import numpy as np
import pyqtgraph as pg
import pyqtgraph.opengl as gl
from stl import mesh as stl_mesh
from tools.rotations import euler_to_rotation
from viewers.city_world_viewer import transform_from, R_NED_TO_ENU

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
DATA = os.path.join(ROOT, 'water_release', 'agri', 'chap28')
AIRCRAFT = {'at802': ('Air Tractor 802', 18.1), 'at402b': ('Air Tractor 402B', 15.5), 'at502b': ('Air Tractor 502B (2024)', 15.9),
            'at502b_2018': ('Air Tractor 502B (2018)', 15.9)}
MAP_WIDTH = 24.4


def load_track(name):
    """a replay track of water_release/agri/chap28 as arrays, with its spray runs,
    lane width, assumed ground level and the area covered up to each row"""
    rows = list(csv.DictReader(open(os.path.join(DATA, f'replay_{name}.csv'))))
    T = {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}
    checks = json.load(open(os.path.join(ROOT, 'water_release', 'chap28a_replay_checks.json')))
    T['width'] = MAP_WIDTH if name == 'at802' else checks[name]['R2_lane_spacing_median_m']
    on = T['on'] == 1
    T['ground'] = float(np.quantile(T['z'][on], 0.02)) - 3.0
    T['h'] = T['z'] - T['ground']
    runs, s = [], None
    for i in range(len(on)):
        brk = i > 0 and (T['block'][i] != T['block'][i - 1] or T['t'][i] - T['t'][i - 1] > 2.0)
        if on[i] and (s is None or brk):
            if s is not None: runs.append((s, i - 1))
            s = i
        elif not on[i] and s is not None:
            runs.append((s, i - 1)); s = None
    if s is not None: runs.append((s, len(on) - 1))
    T['runs'] = runs
    T['map'] = [np.array(p) for p in json.load(open(os.path.join(DATA, 'replay_at802_map.json')))['polygons']] if name == 'at802' else []
    seg = np.hypot(np.diff(T['x']), np.diff(T['y'])); ok = (np.diff(T['t']) <= 2.0) & on[1:] & on[:-1]
    T['area_ha'] = np.concatenate(([0.0], np.cumsum(np.where(ok, seg, 0.0) * T['width'] / 1e4)))
    return T


def attitude(T):
    """bank and pitch from the track: coordinated turn from the rate of turn,
    pitch from the rate of climb, smoothed over nine rows"""
    t = T['t']; psi = np.unwrap(np.radians(T['dirn']))
    dt = np.gradient(t); dt[dt <= 0] = np.nan
    k = np.ones(9) / 9
    sm = lambda a: np.convolve(np.nan_to_num(a), k, mode='same')
    rate = sm(np.gradient(psi) / dt); climb = sm(np.gradient(T['z']) / dt)
    return np.clip(np.arctan(T['v'] * rate / 9.81), -1.1, 1.1), np.clip(np.arctan2(climb, T['v'].clip(20)), -0.5, 0.5), np.radians(T['dirn'])


def predicted_flow(T):
    """the frozen flow model of chapter 28b along a track that has flow channels"""
    from water_release import flow_model as FM
    P = json.load(open(os.path.join(ROOT, 'water_release', 'chap28b_plan.json')))['frozen_parameters']
    log = dict(t=T['t'], on=T['on'].copy(), required_L_min=T['required'], applied_L_min=T['applied'])
    pred = np.zeros(len(T['t']))
    for w in FM.windows(log):
        pred[w['rows']] = FM.predict_window(log, w, P)
    return pred


class SprayReplayViewer:
    def __init__(self, app, name, size=(1600, 900), plane_scale=2.0, plots=True, flow_window_s=None, view_only=False):
        """view_only=True: the 3D view alone, at exactly `size` (used to record videos)"""
        self.app, self.name = app, name
        for prog in gl.shaders.Shaders:            # a second viewer has a new GL context: its shader programs must be compiled afresh
            prog.prog = None
            for part in prog.shaders: part.compiled = None
        self.T = T = load_track(name)
        label, span = AIRCRAFT[name]
        self.span, self.plane_scale = span, plane_scale
        self.phi, self.theta, self.psi = attitude(T)
        self.pred = predicted_flow(T) if 'applied' in T else None
        self.window = pg.QtWidgets.QWidget()
        self.window.setWindowTitle(f'Chapter 28 - real spray flight replay: {label}')
        self.window.resize(*size)
        self.window.setStyleSheet('background-color: #0f1620; color: #dfe6ee;')
        lay = pg.QtWidgets.QHBoxLayout(self.window)
        lay.setContentsMargins(4, 4, 4, 4)
        # ---- 3D view
        self.view = v = gl.GLViewWidget()
        v.setBackgroundColor((168, 200, 226)); v.opts['fov'] = 50
        if view_only:
            plots = False; v.resize(*size)
        else:
            lay.addWidget(v, 3)
        ext = 9000.0
        v.addItem(gl.GLMeshItem(vertexes=np.array([[[-ext, -ext, -0.3], [ext, -ext, -0.3], [ext, ext, -0.3]], [[-ext, -ext, -0.3], [ext, ext, -0.3], [-ext, ext, -0.3]]]),
                                color=(0.36, 0.48, 0.25, 1.0), smooth=False, glOptions='opaque'))
        # a striped crop wherever the aircraft sprays
        on = T['on'] == 1; rng = np.random.default_rng(3)
        cells = {(int(np.floor(x / 400)), int(np.floor(y / 400))) for x, y in zip(T['x'][on], T['y'][on])}
        cells |= {(i + a, j + b) for i, j in cells for a in (-2, -1, 0, 1, 2) for b in (-2, -1, 0, 1, 2)}
        tex = np.zeros((200, 200, 4), np.uint8); stripe = 0.5 + 0.5 * np.sin(2 * np.pi * np.arange(200) / 3.0)
        tex[:, :, :3] = np.clip((np.array([74, 112, 50])[None, :] + np.array([26, 30, 16])[None, :] * stripe[:, None])[None, :, :] + rng.normal(0, 2, (200, 1, 1)), 0, 255)
        tex[:, :, 3] = 255
        for i, j in cells:
            it = gl.GLImageItem(tex); it.scale(2, 2, 1); it.translate(400 * i, 400 * j, -0.1); it.setGLOptions('opaque'); v.addItem(it)
        # the sprayed lanes: every quad built once, shown up to the present
        q, q_row = [], []
        for a, c in T['runs']:
            x, y = T['x'][a:c + 1], T['y'][a:c + 1]
            if len(x) < 2: continue
            dx, dy = np.gradient(x), np.gradient(y); L = np.hypot(dx, dy).clip(1e-6); nx, ny = -dy / L * T['width'] / 2, dx / L * T['width'] / 2
            for k in range(len(x) - 1):
                P = np.array([(x[k] + nx[k], y[k] + ny[k], 0.15), (x[k + 1] + nx[k + 1], y[k + 1] + ny[k + 1], 0.15),
                              (x[k + 1] - nx[k + 1], y[k + 1] - ny[k + 1], 0.15), (x[k] - nx[k], y[k] - ny[k], 0.15)])
                q += [P[[0, 1, 2]], P[[0, 2, 3]]]; q_row.append(a + k + 1)
        self.quads, self.q_row = np.array(q), np.array(q_row)
        self.lanes = gl.GLMeshItem(vertexes=self.quads[:2], color=(0.55, 0.95, 0.45, 0.0), smooth=False, glOptions='translucent'); v.addItem(self.lanes)
        for p in T['map']:
            v.addItem(gl.GLLinePlotItem(pos=np.column_stack((p[:, 0], p[:, 1], np.full(len(p), 0.3))), color=(1.0, 0.85, 0.2, 0.9), width=1.5, antialias=True))
        # the aircraft and the spray behind it
        pts = stl_mesh.Mesh.from_file(os.path.join(os.path.dirname(__file__), 'aircraft1.stl')).points.reshape(-1, 3)
        body = 4.5 * span / 18.1 * plane_scale * pts @ (np.diag([-1, -1, 1]) @ R_NED_TO_ENU.T).T
        faces = np.arange(len(body)).reshape(-1, 3)
        tri = body[faces]
        nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]); nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
        k_face = 0.55 + 0.45 * np.abs(nrm @ np.array([0.3, 0.2, -0.93]))
        col = np.column_stack((np.clip(np.outer(k_face, (0.98, 0.80, 0.10)), 0, 1), np.ones(len(faces))))
        self.plane = gl.GLMeshItem(meshdata=gl.MeshData(vertexes=body, faces=faces, faceColors=col), smooth=False, glOptions='opaque'); v.addItem(self.plane)
        self.mist = gl.GLScatterPlotItem(pos=np.zeros((1, 3)), size=0.9, color=(1, 1, 1, 0), pxMode=False); self.mist.setGLOptions('translucent'); v.addItem(self.mist)
        self.rng, self.cam = rng, None
        # ---- plots on one time axis (seconds before now)
        self.curves = {}
        if plots:
            right = pg.GraphicsLayoutWidget(); right.setBackground('#0f1620'); lay.addWidget(right, 2)
            self.span_s = flow_window_s or 120.0

            def plot(title, units, yr=None):
                p = right.addPlot(title=f'<span style="color:#dfe6ee">{title}</span>')
                p.showGrid(x=True, y=True, alpha=0.25); p.setLabel('left', units); p.setXRange(-self.span_s, 0)
                if yr: p.setYRange(*yr)
                p.addLegend(offset=(5, 5), labelTextSize='8pt'); right.nextRow()
                return p
            if self.pred is not None:
                p = plot('boom flow', 'L/min', (0, 520))
                self.curves['required'] = p.plot(pen=pg.mkPen((170, 175, 180), width=1), name='asked for')
                self.curves['pred'] = p.plot(pen=pg.mkPen((90, 170, 255), width=2), name='model frozen on the 2024 aircraft')
                self.curves['applied'] = p.plot(pen=None, symbol='o', symbolSize=5, symbolBrush=(255, 210, 100), name='reported by the recorder')
                p = plot('model minus reported', 'L/min', (-200, 200))
                self.curves['err'] = p.plot(pen=pg.mkPen((255, 120, 120), width=1.5), name='error')
            else:
                p = plot('spray flag', '', (-0.1, 1.2))
                self.curves['on'] = p.plot(pen=pg.mkPen((110, 230, 140), width=2), stepMode='right', name='on')
            p = plot('ground speed', 'm/s'); self.curves['v'] = p.plot(pen=pg.mkPen((120, 200, 255), width=1.5), name='recorded')
            p = plot('height over the assumed ground', 'm'); self.curves['h'] = p.plot(pen=pg.mkPen((220, 160, 255), width=1.5), name='GPS altitude, relative')
            p.setLabel('bottom', 'seconds before now')

    def row(self, t):
        return int(np.searchsorted(self.T['t'], t).clip(1, len(self.T['t']) - 1))

    def state(self, t):
        """position and attitude at time t, between rows (held across gaps)"""
        T = self.T; i = self.row(t); t0, t1 = T['t'][i - 1], T['t'][i]
        f = 0.0 if (t1 - t0 > 2.0 or t1 <= t0) else float(np.clip((t - t0) / (t1 - t0), 0, 1))
        lerp = lambda a: a[i - 1] + f * (a[i] - a[i - 1])
        dpsi = (self.psi[i] - self.psi[i - 1] + np.pi) % (2 * np.pi) - np.pi
        return i, np.array([lerp(T['x']), lerp(T['y']), max(lerp(T['h']), 1.0)]), lerp(self.phi), lerp(self.theta), self.psi[i - 1] + f * dpsi

    def update(self, t, follow=True, chase_distance=300.0, elevation=17.0, orbit=0.0):
        T = self.T; i, p, phi, theta, psi = self.state(t)
        n = int(np.searchsorted(self.q_row, i, side='right'))
        self.lanes.setMeshData(vertexes=self.quads[:max(2 * n, 2)], color=(0.55, 0.95, 0.45, 0.62 if n else 0.0), smooth=False)
        self.plane.setTransform(transform_from(R_NED_TO_ENU @ euler_to_rotation(phi, theta, psi), p + np.array([0, 0, 1.2 * self.plane_scale])))
        on = bool(T['on'][i - 1] == 1 and T['on'][i] == 1)
        flowing = on if self.pred is None else T['applied'][i] > 20.0     # with a flow channel the spray follows the reported flow
        if flowing:
            m = 700; back = self.rng.random(m) * 90; u = np.array([np.sin(psi), np.cos(psi)]); w = np.array([u[1], -u[0]])
            side = (self.rng.random(m) - 0.5) * (0.75 * self.span + 0.12 * back)
            pos = np.column_stack((p[0] - back * u[0] + side * w[0], p[1] - back * u[1] + side * w[1], np.clip(p[2] - back * 0.05 - self.rng.random(m) * 0.8, 0.2, None)))
            self.mist.setData(pos=pos, color=(1, 1, 1, 0.32 if self.pred is None else float(np.clip(0.32 * T['applied'][i] / 350.0, 0.05, 0.45))), size=0.9)
        else:
            self.mist.setData(color=(0, 0, 0, 0))
        if follow:
            az = (np.degrees(np.arctan2(-np.cos(psi), -np.sin(psi))) + orbit) % 360     # from behind the aircraft
            tgt = np.array([p[0], p[1], p[2], chase_distance, elevation])
            if self.cam is None:
                self.cam, self.az = tgt.copy(), az
            else:
                self.cam += 0.12 * (tgt - self.cam); self.az += 0.05 * ((az - self.az + 180) % 360 - 180)
            o = self.view.opts; o['center'] = pg.Vector(*self.cam[:3]); o['distance'] = self.cam[3]; o['elevation'] = self.cam[4]; o['azimuth'] = self.az
        self.view.update()
        if self.curves:
            m = (T['t'] > t - self.span_s) & (T['t'] <= t); x = T['t'][m] - t
            self.curves['v'].setData(x, T['v'][m]); self.curves['h'].setData(x, T['h'][m])
            if self.pred is not None:
                self.curves['required'].setData(x, T['required'][m]); self.curves['applied'].setData(x, T['applied'][m])
                self.curves['pred'].setData(x, self.pred[m]); self.curves['err'].setData(x, (self.pred - T['applied'])[m])
            else:
                self.curves['on'].setData(x, T['on'][m])
        return i, on

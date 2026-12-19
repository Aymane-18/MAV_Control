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

    The scenery around the treated crop is invented (the logs are stored
    without their place) and the aircraft is a schematic of its type; both
    come from viewers/farm_world.py and must be labelled so when shown.
    Sprayed lanes are coloured by reported flow over flow asked for where
    the log has both (red too little, green as asked, blue too much, as in
    chapters 26 and 27) and pale blue where it has only the spray flag.

    Rendering frame: x = east, y = north, z = up. True scale, except the
    aircraft, drawn plane_scale times its size.
"""
import csv, json, os
import numpy as np
import pyqtgraph as pg
import pyqtgraph.opengl as gl
from scipy.interpolate import PchipInterpolator
from viewers import farm_world as FW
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
        FW.add_sky(v, (float(np.mean(T['x'])), float(np.mean(T['y']))))
        self.ground = FW.add_ground(v, T)
        rng = np.random.default_rng(3)
        # the sprayed lanes: every quad built once, shown up to the present
        q, q_row, q_col = [], [], []
        has_flow = 'applied' in T
        for a, c in T['runs']:
            x, y = T['x'][a:c + 1], T['y'][a:c + 1]
            if len(x) < 2: continue
            dx, dy = np.gradient(x), np.gradient(y); L = np.hypot(dx, dy).clip(1e-6); nx, ny = -dy / L * T['width'] / 2, dx / L * T['width'] / 2
            for k in range(len(x) - 1):
                P = np.array([(x[k] + nx[k], y[k] + ny[k], 0.35), (x[k + 1] + nx[k + 1], y[k + 1] + ny[k + 1], 0.35),
                              (x[k + 1] - nx[k + 1], y[k + 1] - ny[k + 1], 0.35), (x[k] - nx[k], y[k] - ny[k], 0.35)])
                q += [P[[0, 1, 2]], P[[0, 2, 3]]]; q_row.append(a + k + 1)
                ratio = T['applied'][a + k + 1] / max(T['required'][a + k + 1], 1.0) if has_flow else None
                q_col.append(FW.ratio_colour(np.array([ratio]))[0] if has_flow else (0.78, 0.93, 1.0))
        self.quads, self.q_row = np.array(q), np.array(q_row)
        self.q_col = np.column_stack((np.repeat(np.array(q_col), 2, axis=0), np.full(2 * len(q_col), 0.72 if has_flow else 0.55)))
        self.q_vcol = np.repeat(self.q_col[:, None, :], 3, axis=1)                 # one colour per corner of every triangle
        self.lanes = gl.GLMeshItem(vertexes=self.quads[:2], vertexColors=self.q_vcol[:2], smooth=False, shader=None, glOptions='translucent'); v.addItem(self.lanes)
        for p in T['map']:
            v.addItem(gl.GLLinePlotItem(pos=np.column_stack((p[:, 0], p[:, 1], np.full(len(p), 0.6))), color=(1.0, 0.85, 0.2, 0.9), width=1.5, antialias=True))
        # the aircraft (a schematic of its type), its shadow and the spray behind it
        self.plane, self._plane_body = FW.aircraft_item(name, plane_scale)
        v.addItem(self.plane)
        self.shadow = gl.GLMeshItem(vertexes=np.zeros((1, 3, 3)), color=(0.0, 0.0, 0.0, 0.33), smooth=False, shader=None, glOptions='translucent', drawEdges=False); v.addItem(self.shadow)
        # smooth motion between the recorder's rows: one monotone curve per unbroken stretch of the record
        self.pieces = []
        cut = np.where(np.diff(T['t']) > 2.0)[0] + 1
        for seg in np.split(np.arange(len(T['t'])), cut):
            seg = seg[np.concatenate(([True], np.diff(T['t'][seg]) > 0))]
            if len(seg) < 3: continue
            tt = T['t'][seg]; psi = np.unwrap(self.psi[seg])
            self.pieces.append((tt[0], tt[-1], [PchipInterpolator(tt, a_) for a_ in (T['x'][seg], T['y'][seg], T['h'][seg], self.phi[seg], self.theta[seg], psi)]))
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
        """position and attitude at time t: along a smooth curve through the recorder's rows; held where the record breaks"""
        i = self.row(t)
        for t0, t1, f in self.pieces:
            if t0 <= t <= t1:
                x, y, h, phi, theta, psi = (float(g(t)) for g in f)
                return i, np.array([x, y, max(h, 1.0)]), phi, theta, psi
        T = self.T
        return i, np.array([T['x'][i], T['y'][i], max(T['h'][i], 1.0)]), self.phi[i], self.theta[i], self.psi[i]

    def update(self, t, follow=True, chase_distance=300.0, elevation=17.0, orbit=0.0):
        T = self.T; i, p, phi, theta, psi = self.state(t)
        n = int(np.searchsorted(self.q_row, i, side='right'))
        if n:
            self.lanes.setMeshData(vertexes=self.quads[:2 * n], vertexColors=self.q_vcol[:2 * n], smooth=False)
        self.lanes.setVisible(bool(n))
        R = R_NED_TO_ENU @ euler_to_rotation(phi, theta, psi); pos = p + np.array([0, 0, 1.9 * self.plane_scale])
        self.plane.setTransform(transform_from(R, pos))
        tri = self._plane_body @ R.T + pos; tri[:, :, 2] = 0.8
        self.shadow.setMeshData(vertexes=tri)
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

    def minimap(self, t, size=(300, 300), window_s=600.0):
        """the job from straight above, as a picture: the treated crop, the lanes laid so far in their colours,
        the application map where there is one, and the aircraft. North is up. Returns a PIL image."""
        from PIL import Image, ImageDraw
        T = self.T; i, p, _, _, psi = self.state(t)
        near = (T['on'] == 1) & (np.abs(T['t'] - t) <= window_s)
        if not near.any():
            k = np.where(T['on'] == 1)[0]; k = k[np.argmin(np.abs(T['t'][k] - t))]; near = (T['on'] == 1) & (np.abs(T['t'] - T['t'][k]) <= window_s)
        cx, cy = 0.5 * (T['x'][near].min() + T['x'][near].max()), 0.5 * (T['y'][near].min() + T['y'][near].max())
        half = 0.5 * max(np.ptp(T['x'][near]), np.ptp(T['y'][near])) + 250.0
        W, H = size; sc = W / (2 * half)
        to = lambda x, y: ((x - cx + half) * sc, (cy + half - y) * sc)
        im = Image.new('RGBA', size, (60, 84, 48, 255)); d = ImageDraw.Draw(im, 'RGBA')
        g = self.ground; res = g['res']
        i0, i1 = int((cx - half - g['x0']) / res), int((cx + half - g['x0']) / res); j0, j1 = int((cy - half - g['y0']) / res), int((cy + half - g['y0']) / res)
        sub = np.zeros((i1 - i0, j1 - j0), bool)
        a0, a1 = max(i0, 0), min(i1, g['treated'].shape[0]); b0, b1 = max(j0, 0), min(j1, g['treated'].shape[1])
        if a1 > a0 and b1 > b0:
            sub[a0 - i0:a1 - i0, b0 - j0:b1 - j0] = g['treated'][a0:a1, b0:b1]
        crop = Image.fromarray((sub.T[::-1] * 255).astype(np.uint8)).resize(size)
        im.paste(Image.new('RGBA', size, (36, 110, 44, 255)), (0, 0), crop)
        for poly in T['map']:
            d.line([to(x, y) for x, y in poly], fill=(255, 215, 60, 140), width=1)
        n = int(np.searchsorted(self.q_row, i, side='right'))
        for k in range(0, n):
            quad = np.vstack((self.quads[2 * k], self.quads[2 * k + 1][2:]))
            col = tuple(int(255 * c) for c in self.q_col[2 * k][:3]) + (235,)
            d.polygon([to(x, y) for x, y, _ in quad], fill=col)
        x, y = to(p[0], p[1]); u = (np.sin(psi), -np.cos(psi))
        d.polygon([(x + 9 * u[0], y + 9 * u[1]), (x - 5 * u[0] - 5 * u[1], y - 5 * u[1] + 5 * u[0]), (x - 5 * u[0] + 5 * u[1], y - 5 * u[1] - 5 * u[0])], fill=(255, 235, 60, 255), outline=(0, 0, 0, 255))
        bar = 500.0 if half > 900 else 200.0
        d.line((12, H - 14, 12 + bar * sc, H - 14), fill=(255, 255, 255, 255), width=3); d.text((12, H - 32), f'{bar:.0f} m', fill=(255, 255, 255, 255))
        d.text((W - 22, 8), 'N', fill=(255, 255, 255, 255)); d.line((W - 18, 40, W - 18, 22), fill=(255, 255, 255, 255), width=2); d.polygon([(W - 18, 18), (W - 22, 26), (W - 14, 26)], fill=(255, 255, 255, 255))
        d.rectangle((0, 0, W - 1, H - 1), outline=(255, 255, 255, 200), width=2)
        return im

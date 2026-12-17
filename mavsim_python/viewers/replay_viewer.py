"""
replay_viewer
    - chapter 18: replay of a recorded flight. A 3D view (flown waypoints,
      the whole track, the aircraft at its recorded attitude, its recent
      trail, the GPS fixes) beside plots on one time axis (altitude from
      three sources, attitude, control commands, speeds) with a time cursor.
      Gaps in a stream are shaded, never joined up.

    Rendering frame: x = east, y = north, z = up.
"""
import os
import numpy as np
import pyqtgraph as pg
import pyqtgraph.opengl as gl
from stl import mesh as stl_mesh
from tools.rotations import euler_to_rotation
from viewers.city_world_viewer import transform_from, R_NED_TO_ENU


def _with_gaps(t, y, max_gap):
    """insert NaN where the stream has a gap so plots do not join across it"""
    t, y = np.asarray(t, float), np.asarray(y, float)
    if len(t) < 2:
        return t, y
    cut = np.nonzero(np.diff(t) > max_gap)[0] + 1
    return np.insert(t, cut, np.nan), np.insert(y, cut, np.nan)


class ReplayViewer:
    def __init__(self, app, rec, waypoints=None, size=(1600, 900), plane_scale=10.0):
        self.app, self.rec = app, rec
        s = rec.streams['telemetry']
        self.s = s
        self.t0 = s.t[0]
        self.window = pg.QtWidgets.QWidget()
        self.window.setWindowTitle(f'Chapter 18 - flight replay: {rec.source} {rec.flight_id}')
        self.window.resize(*size)
        self.window.setStyleSheet('background-color: #0f1620; color: #dfe6ee;')
        lay = pg.QtWidgets.QHBoxLayout(self.window)
        lay.setContentsMargins(4, 4, 4, 4)
        # ---- 3D view
        self.view = gl.GLViewWidget()
        self.view.setBackgroundColor((190, 212, 232))
        self.view.opts['fov'] = 45
        lay.addWidget(self.view, 3)
        n, e, h = s['north'], s['east'], s['altitude']
        c = np.array([np.mean(e), np.mean(n), 0.0])
        size_m = 1.3 * max(np.ptp(n), np.ptp(e), 200)
        ground = gl.GLMeshItem(vertexes=np.array([[[c[0] - size_m, c[1] - size_m, 0], [c[0] + size_m, c[1] - size_m, 0], [c[0] + size_m, c[1] + size_m, 0]],
                                                  [[c[0] - size_m, c[1] - size_m, 0], [c[0] + size_m, c[1] + size_m, 0], [c[0] - size_m, c[1] + size_m, 0]]]),
                               color=(0.50, 0.62, 0.38, 1.0), smooth=False, glOptions='opaque')
        self.view.addItem(ground)
        grid = gl.GLGridItem(); grid.setSize(2 * size_m, 2 * size_m); grid.setSpacing(100, 100)
        grid.translate(c[0], c[1], 0.3); grid.setColor((40, 60, 30, 120))
        self.view.addItem(grid)
        # the whole flown track, faint, with its shadow on the ground
        track = np.column_stack((e, n, h))
        tr = gl.GLLinePlotItem(pos=track, color=(1.0, 1.0, 1.0, 0.35), width=1.5, antialias=True)
        tr.setGLOptions('translucent'); self.view.addItem(tr)
        sh = gl.GLLinePlotItem(pos=np.column_stack((e, n, np.full_like(h, 0.5))), color=(0.1, 0.15, 0.1, 0.35), width=1.5)
        sh.setGLOptions('translucent'); self.view.addItem(sh)
        # flown waypoints (navigation targets)
        if waypoints is not None:
            waypoints, numbers = waypoints
            for k, (wn, we, wh) in enumerate(waypoints):
                pole = gl.GLLinePlotItem(pos=np.array([(we, wn, 0), (we, wn, wh)]), color=(1.0, 0.85, 0.2, 0.8), width=2)
                pole.setGLOptions('translucent'); self.view.addItem(pole)
                th = np.linspace(0, 2 * np.pi, 24)
                ring = gl.GLLinePlotItem(pos=np.column_stack((we + 8 * np.cos(th), wn + 8 * np.sin(th), np.full(24, wh))),
                                         color=(1.0, 0.85, 0.2, 0.95), width=3)
                ring.setGLOptions('translucent'); self.view.addItem(ring)
                self.view.addItem(gl.GLTextItem(pos=(we, wn, wh + 10), text=f'WP{numbers[k]}', color=(255, 225, 90, 255)))
        # aircraft, trail and GPS fixes
        pts = stl_mesh.Mesh.from_file(os.path.join(os.path.dirname(__file__), 'aircraft1.stl')).points.reshape(-1, 3)
        body = plane_scale * pts @ (np.diag([-1, -1, 1]) @ R_NED_TO_ENU.T).T
        faces = np.arange(len(body)).reshape(-1, 3)
        tri = body[faces]
        nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]); nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
        k_face = 0.55 + 0.45 * np.abs(nrm @ np.array([0.3, 0.2, -0.93]))
        col = np.column_stack((np.clip(np.outer(k_face, (0.95, 0.35, 0.15)), 0, 1), np.ones(len(faces))))
        self.plane = gl.GLMeshItem(meshdata=gl.MeshData(vertexes=body, faces=faces, faceColors=col), smooth=False, glOptions='opaque')
        self.view.addItem(self.plane)
        self.trail = gl.GLLinePlotItem(pos=np.zeros((2, 3)), width=3, antialias=True); self.trail.setGLOptions('translucent')
        self.view.addItem(self.trail)
        self.drop = gl.GLLinePlotItem(pos=np.zeros((2, 3)), color=(1, 1, 1, 0.5), width=1); self.drop.setGLOptions('translucent')
        self.view.addItem(self.drop)
        self.gps_dots = gl.GLScatterPlotItem(pos=np.zeros((1, 3)), size=6, color=(0.2, 0.9, 1.0, 0.9))
        self.gps_dots.setGLOptions('translucent'); self.view.addItem(self.gps_dots)
        # optional second aircraft: a model prediction flying alongside the record
        colg = np.column_stack((np.clip(np.outer(k_face, (0.25, 0.55, 1.0)), 0, 1), np.full(len(faces), 0.85)))
        self.ghost = gl.GLMeshItem(meshdata=gl.MeshData(vertexes=body, faces=faces, faceColors=colg), smooth=False,
                                   glOptions='translucent')
        self.ghost.setVisible(False)
        self.view.addItem(self.ghost)
        self.ghost_trail = gl.GLLinePlotItem(pos=np.zeros((2, 3)), width=3, color=(0.3, 0.6, 1.0, 0.9), antialias=True)
        self.ghost_trail.setGLOptions('translucent')
        self.view.addItem(self.ghost_trail)
        self.true_seg = gl.GLLinePlotItem(pos=np.zeros((2, 3)), width=3, color=(1.0, 0.55, 0.2, 0.9), antialias=True)
        self.true_seg.setGLOptions('translucent')
        self.view.addItem(self.true_seg)
        self.view.opts['center'] = pg.Vector(c[0], c[1], np.mean(h))
        self.view.opts['distance'] = 1.6 * size_m
        self.view.opts['elevation'] = 28
        self.view.opts['azimuth'] = -60
        # ---- plots on one time axis
        right = pg.GraphicsLayoutWidget()
        right.setBackground('#0f1620')
        lay.addWidget(right, 2)
        T = lambda: s.t - self.t0
        self.plots, self.cursors = [], []

        def plot(title, units):
            p = right.addPlot(title=f'<span style="color:#dfe6ee">{title}</span>')
            p.showGrid(x=True, y=True, alpha=0.25)
            p.setLabel('left', units)
            p.addLegend(offset=(5, 5), labelTextSize='8pt')
            if self.plots:
                p.setXLink(self.plots[0])
            self.plots.append(p)
            cur = pg.InfiniteLine(angle=90, pen=pg.mkPen((255, 140, 50), width=2))
            p.addItem(cur); self.cursors.append(cur)
            right.nextRow()
            return p

        p = plot('altitude', 'm')
        p.plot(T(), s['altitude'], pen=pg.mkPen((255, 140, 50), width=2), name='navigation')
        p.plot(T(), s['baro_altitude'], pen=pg.mkPen((200, 200, 200), width=1), name='barometer')
        p.plot(T(), s['target_altitude'], pen=pg.mkPen((255, 215, 70), width=1, style=pg.QtCore.Qt.PenStyle.DashLine), name='target')
        g = rec.streams.get('gps')
        if g is not None and len(g.t) > 1:
            gt, ga = _with_gaps(g.t - self.t0, g['alt_msl'] - (np.median(g['alt_msl'] - np.interp(g.t, s.t, s['altitude']))), g.max_gap)
            p.plot(gt, ga, pen=None, symbol='o', symbolSize=3, symbolBrush=(60, 220, 255), name='GPS (offset removed)')
            for a, b in g.gaps():
                p.addItem(pg.LinearRegionItem((a - self.t0, b - self.t0), movable=False, brush=(255, 80, 60, 50)))
        p = plot('attitude', 'deg')
        p.plot(T(), np.degrees(s['phi']), pen=pg.mkPen((255, 120, 120), width=1.5), name='roll')
        p.plot(T(), np.degrees(s['theta']), pen=pg.mkPen((120, 200, 255), width=1.5), name='pitch')
        p = plot('commands (servo PWM - 1500, throttle x 500)', 'us')
        p.plot(T(), s['elevator_us'] - 1500, pen=pg.mkPen((120, 200, 255), width=1), name='elevator')
        p.plot(T(), s['aileron_l_us'] - 1500, pen=pg.mkPen((255, 120, 120), width=1), name='flaperons')
        p.plot(T(), s['rudder_us'] - 1500, pen=pg.mkPen((180, 255, 140), width=1), name='rudder')
        p.plot(T(), 500 * s['throttle'], pen=pg.mkPen((255, 215, 70), width=1.5), name='throttle')
        p = plot('speed', 'm/s')
        p.plot(T(), np.hypot(s['v_north'], s['v_east']), pen=pg.mkPen((200, 200, 200), width=1), name='ground speed')
        if not np.all(np.isnan(s['wind_north'])):
            p.plot(T(), np.hypot(s['v_north'] - s['wind_north'], s['v_east'] - s['wind_east']),
                   pen=pg.mkPen((255, 140, 50), width=1.5), name='airspeed (derived: ground - INAV wind)')
        self.plots[-1].setLabel('bottom', 'time since start of lap (s)')
        self.hud = pg.QtWidgets.QLabel(self.view)
        self.hud.setStyleSheet('QLabel { background-color: rgba(10, 16, 24, 175); color: white; padding: 8px; '
                               'border-radius: 6px; font-family: Menlo, monospace; font-size: 12px; }')
        self.hud.move(10, 10)
        self.window.show()

    def show_prediction(self, ned_path, euler, true_path):
        """model prediction: path so far (N x 3, NED), current attitude
        (phi, theta, psi), and the recorded path over the same time"""
        if ned_path is None:
            self.ghost.setVisible(False)
            self.ghost_trail.setData(pos=np.zeros((2, 3)), color=(0, 0, 0, 0))
            self.true_seg.setData(pos=np.zeros((2, 3)), color=(0, 0, 0, 0))
            return
        enu = np.column_stack((ned_path[:, 1], ned_path[:, 0], -ned_path[:, 2]))
        R = R_NED_TO_ENU @ euler_to_rotation(*euler)
        self.ghost.setTransform(transform_from(R, enu[-1]))
        self.ghost.setVisible(True)
        self.ghost_trail.setData(pos=enu, color=(0.3, 0.6, 1.0, 0.9))
        tr = np.column_stack((true_path[:, 1], true_path[:, 0], -true_path[:, 2]))
        self.true_seg.setData(pos=tr, color=(1.0, 0.55, 0.2, 0.9))

    def update(self, t, trail_seconds=40.0, follow=True, window_s=None, chase_distance=None):
        s, rec = self.s, self.rec
        st, bridged = rec.state_at(t)
        R = R_NED_TO_ENU @ euler_to_rotation(st.phi, st.theta, st.psi)
        pos = np.array([st.east, st.north, st.altitude])
        self.plane.setTransform(transform_from(R, pos))
        i0, i1 = np.searchsorted(s.t, [t - trail_seconds, t])
        if i1 - i0 > 1:
            tr = np.column_stack((s['east'][i0:i1], s['north'][i0:i1], s['altitude'][i0:i1]))
            a = np.linspace(0.0, 1.0, len(tr))
            self.trail.setData(pos=tr, color=np.column_stack((np.full(len(tr), 1.0), np.full(len(tr), 0.55), np.full(len(tr), 0.2), a)))
        self.drop.setData(pos=np.array([pos, (pos[0], pos[1], 0.5)]))
        g = rec.streams.get('gps')
        gps_txt = 'no GPS in this lap'
        if g is not None and len(g.t) > 1:
            j0, j1 = np.searchsorted(g.t, [t - 10, t])
            if j1 > j0:
                off_n = np.median(g['north'] - np.interp(g.t, s.t, s['north']))
                off_e = np.median(g['east'] - np.interp(g.t, s.t, s['east']))
                self.gps_dots.setData(pos=np.column_stack((g['east'][j0:j1] - off_e, g['north'][j0:j1] - off_n,
                                                           np.interp(g.t[j0:j1], s.t, s['altitude']))))
            gps_txt = 'GPS: ' + ('fix' if g.covers(t) else '<span style="color:#ff6a50">GAP</span>')
        for cur in self.cursors:
            cur.setValue(t - self.t0)
        if window_s:
            self.plots[0].setXRange(t - self.t0 - window_s, t - self.t0 + 0.15 * window_s, padding=0)
        if follow:
            self.view.opts['center'] = pg.Vector(*pos)
            if chase_distance is not None:
                # behind the aircraft and a little to the side, turning smoothly
                az_target = np.degrees(np.arctan2(np.cos(st.chi), np.sin(st.chi))) + 200
                d = (az_target - self.view.opts['azimuth'] + 180) % 360 - 180
                self.view.opts['azimuth'] += 0.04 * d
                self.view.opts['distance'] += 0.05 * (chase_distance - self.view.opts['distance'])
                self.view.opts['elevation'] += 0.05 * (22 - self.view.opts['elevation'])
        wp = int(s['waypoint'][max(np.searchsorted(s.t, t, side='right') - 1, 0)]) if not np.all(np.isnan(s['waypoint'])) else None
        rows = [f'<b>RECORDED FLIGHT REPLAY</b> &nbsp; {rec.flight_id}',
                f'T+{t - self.t0:6.1f} s' + (' &nbsp;<span style="color:#ff6a50">(interpolated across a gap)</span>' if bridged else ''),
                f'altitude {st.altitude:6.1f} m &nbsp; ground speed {st.Vg:4.1f} m/s',
                f'roll {np.degrees(st.phi):+6.1f} &nbsp; pitch {np.degrees(st.theta):+5.1f} &nbsp; heading {np.degrees(st.psi) % 360:5.1f} deg',
                (f'waypoint {wp} &nbsp; ' if wp else '') + gps_txt]
        self.hud.setText('<br>'.join(rows)); self.hud.adjustSize()

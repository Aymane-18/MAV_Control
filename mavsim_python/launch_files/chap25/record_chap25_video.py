"""Record the chapter 25 video: one pass of an Air Tractor 802A with a
mixed-nozzle boom (two 0.078 orifices, then one 0.125, repeating), at the
conditions of the field trial of Butts et al. (2022). Drops are coloured by the
nozzle size they came from. The pass is shown in real time, the drift that
follows four times faster and labelled so. The last shot sets the model beside
the field means and the paper's AGDISP curve (water_release/chap25_results.json).

usage: xvfb-run -a python launch_files/chap25/record_chap25_video.py out.mp4
"""
import os, sys, json, subprocess
from pathlib import Path
sys.path.insert(0, os.fspath(Path(__file__).resolve().parents[2]))
import numpy as np, warnings; warnings.filterwarnings('ignore')
import pyqtgraph as pg
import pyqtgraph.opengl as gl
from pyqtgraph.Qt.QtGui import QImage
from PIL import Image, ImageDraw, ImageFont
from stl import mesh as stl_mesh
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from water_release.spray_boom import rosin_rammler
from water_release.mixed_boom import layout, spray_mixed
from water_release import physics_config as PC
from viewers.city_world_viewer import transform_from, R_NED_TO_ENU
from tools.rotations import euler_to_rotation

out = sys.argv[1]
SCR = Path(os.environ.get('TMPDIR', '/tmp'))
W, H, FPS = 1600, 900, 25
ROOT = Path(__file__).resolve().parents[2]
D = json.load(open(ROOT / 'water_release' / 'agri' / 'butts2022_at802a.json'))
RES = json.load(open(ROOT / 'water_release' / 'chap25_results.json'))
I = D['inputs']
U, HEIGHT, SWATH = I['airspeed_km_h'] / 3.6, I['flight_height_m'], I['swath_width_m']
SPAN, MASS, BOOM, NNOZ = 18.06, 5100.0, 0.75, 60
WIND, RATE = I['wind_km_h'] / 3.6, I['spray_volume_L_ha'] * 1e-7
PASS_LEN, T_END = 320.0, 40.0
Y_DATUM = -SWATH
ST = np.array([r[0] for r in D['figure5']])
G = {g['orifice']: g for g in D['nozzle_groups']}
SPEC = {o: rosin_rammler(g['Dv10_um'] * 1e-6, g['Dv90_um'] * 1e-6) for o, g in G.items()}
SHARES = {o: g['flow_share'] for o, g in G.items()}
ORIF = sorted(G)
COL = {0.078: (1.0, 0.62, 0.35), 0.125: (0.55, 0.85, 1.0)}
NAME = {0.078: 'small orifice (0.078) · 2 of every 3 nozzles · 42 % of the flow', 0.125: 'large orifice (0.125) · 1 of every 3 nozzles · 58 % of the flow'}

ny_, orifice = layout(NNOZ, BOOM * SPAN, [0.078, 0.078, 0.125])
print('simulating', flush=True)
r = spray_mixed(ny_, orifice, SPEC, RATE * SWATH * U, shares=SHARES, n_drops=240000, seed=4, U=U, height_m=HEIGHT, P_pa=I['pressure_kPa'] * 1e3,
                deflection_deg=0.0, pass_length_m=PASS_LEN, wind=(0.0, -WIND), T_a=273.15 + I['temp_C'], RH=I['RH_pct'] / 100.0,
                wake=PC.make_wake(SPAN, MASS, U, wind=(0.0, -WIND)), solids=0.01, y_stop=Y_DATUM - 130.0, record=2, record_points=16000,
                **PC.flight_kwargs())
runs = {}
for o in ORIF:
    p = r['groups'][o]
    fr = [f for f in p['frames'] if f['t'] <= T_END + 1]
    idx = fr[0]['index']
    P = np.stack([f['pos'] for f in fr]).astype(np.float32); R = np.stack([f['r'] for f in fr]).astype(np.float32)
    A = np.stack([f['alive'] for f in fr]); ft = np.array([f['t'] for f in fr])
    K, n = A.shape
    gone = ~A
    kl = np.where(gone.any(axis=0), gone.argmax(axis=0), K - 1)
    cols = np.arange(n)
    yl, zl = P[np.maximum(kl - 1, 0), cols, 1], P[np.maximum(kl - 1, 0), cols, 2]
    landed = gone.any(axis=0) & (zl < 1.0)
    runs[o] = dict(P=P, R=R, A=A, ft=ft, t_rel=p['t_release'][idx], tau_land=np.where(landed, ft[kl], np.inf), y_land=yl)
X0, X1, Y0, Y1 = -20.0, PASS_LEN + 40.0, Y_DATUM - 110.0, 25.0
nx, ny = int(X1 - X0), int(Y1 - Y0)
grid = np.zeros((ny, nx))
xi = (r['x'] - X0).astype(int); yi = (r['y'] - Y0).astype(int)
ok = (xi >= 0) & (xi < nx) & (yi >= 0) & (yi < ny)
np.add.at(grid, (yi[ok], xi[ok]), r['w_tracer'][ok])
grid = 100 * grid / RATE

LEV = [0.5, 2, 5, 20, 60]
cmap = plt.get_cmap('YlGnBu')
LVCOL = [tuple(int(255 * v) for v in cmap(0.28 + 0.15 * i)[:3]) for i in range(len(LEV))]

app = pg.QtWidgets.QApplication([])
view = gl.GLViewWidget(); view.resize(W, H); view.setBackgroundColor((168, 200, 226)); view.opts['fov'] = 50
view.addItem(gl.GLMeshItem(vertexes=np.array([[[-4000, -4000, -0.2], [5000, -4000, -0.2], [5000, 4000, -0.2]],
                                              [[-4000, -4000, -0.2], [5000, 4000, -0.2], [-4000, 4000, -0.2]]]),
                           color=(0.40, 0.47, 0.27, 1.0), smooth=False, glOptions='opaque'))
FX0, FX1, FY0, FY1 = -200.0, PASS_LEN + 200.0, -230.0, 110.0
rng = np.random.default_rng(3)
rows_y = np.arange(int(FY1 - FY0))
stripe = 0.5 + 0.5 * np.sin(2 * np.pi * rows_y / 3.0)
tex = np.zeros((int(FX1 - FX0), len(rows_y), 4), np.uint8)
base = np.array([98, 138, 62]); dark = np.array([70, 108, 46])
tex[:, :, :3] = np.clip((dark[None, :] + (base - dark)[None, :] * stripe[:, None])[None, :, :] + rng.normal(0, 2, (tex.shape[0], 1, 1)), 0, 255)
tex[:, :, 3] = 255
fi = gl.GLImageItem(tex); fi.translate(FX0, FY0, 0.0); fi.setGLOptions('opaque'); view.addItem(fi)
z = 0.25
XM = PASS_LEN / 2
sw = np.array([[0, -SWATH / 2, z], [PASS_LEN, -SWATH / 2, z], [PASS_LEN, SWATH / 2, z], [0, SWATH / 2, z], [0, -SWATH / 2, z]], float)
view.addItem(gl.GLLinePlotItem(pos=sw, color=(1, 1, 1, 0.85), width=2))
view.addItem(gl.GLLinePlotItem(pos=np.array([[-10, Y_DATUM, z], [PASS_LEN + 10, Y_DATUM, z]]), color=(1.0, 0.85, 0.3, 0.9), width=2))
cards = np.column_stack((np.full(len(ST), XM), Y_DATUM - ST, np.full(len(ST), 0.5)))
view.addItem(gl.GLScatterPlotItem(pos=cards, size=1.6, color=(1, 1, 1, 1), pxMode=False))
view.addItem(gl.GLTextItem(pos=(XM + 4, Y_DATUM - 61, 2.0), text='collectors, 1 to 61 m', color=(255, 255, 255, 255)))
view.addItem(gl.GLTextItem(pos=(PASS_LEN + 12, Y_DATUM, 1.5), text='datum', color=(255, 225, 120, 255)))
arrow = np.array([[-40, 45, 0.5], [-40, 5, 0.5], [-45, 13, 0.5], [-40, 5, 0.5], [-35, 13, 0.5]])
view.addItem(gl.GLLinePlotItem(pos=arrow, color=(1, 1, 1, 0.9), width=3))
view.addItem(gl.GLTextItem(pos=(-44, 50, 1), text='wind 3.6 m/s', color=(255, 255, 255, 230)))
dep_item = gl.GLImageItem(np.zeros((2, 2, 4), np.uint8)); dep_item.setGLOptions('translucent'); view.addItem(dep_item)

pts = stl_mesh.Mesh.from_file(os.fspath(ROOT / 'viewers' / 'aircraft1.stl')).points.reshape(-1, 3)
body = 4.5 * pts @ (np.diag([-1, -1, 1]) @ R_NED_TO_ENU.T).T
faces = np.arange(len(body)).reshape(-1, 3)
tri = body[faces]; nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
kf = 0.55 + 0.45 * np.abs(nrm @ np.array([0.3, 0.2, -0.93]))
fc = np.column_stack((np.clip(np.outer(kf, (0.98, 0.80, 0.10)), 0, 1), np.ones(len(faces))))
plane = gl.GLMeshItem(meshdata=gl.MeshData(vertexes=body, faces=faces, faceColors=fc), smooth=False, glOptions='opaque')
view.addItem(plane)
Rb = R_NED_TO_ENU @ euler_to_rotation(0.0, 0.0, np.pi / 2)
boom = gl.GLLinePlotItem(pos=np.zeros((2, 3)), color=(0.95, 0.95, 0.95, 1), width=3); view.addItem(boom)
noz = gl.GLScatterPlotItem(pos=np.zeros((1, 3)), size=0.3, color=(1, 1, 1, 0), pxMode=False); view.addItem(noz)
NOZ_COL = np.array([(*COL[float(o)], 1.0) for o in orifice]); NOZ_SIZE = np.where(orifice > 0.1, 0.42, 0.28)
drop_items = {o: gl.GLScatterPlotItem(pos=np.zeros((1, 3)), size=0.3, color=(1, 1, 1, 0), pxMode=False) for o in ORIF}
for it in drop_items.values():
    it.setGLOptions('translucent'); view.addItem(it)
view.show()
F = lambda s_, b=False: ImageFont.truetype('DejaVuSans-Bold.ttf' if b else 'DejaVuSans.ttf', s_)
ff = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}',
                       '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '25', '-preset', 'slow',
                       '-movflags', '+faststart', out], stdin=subprocess.PIPE)


def grab():
    im = view.grabFramebuffer().convertToFormat(QImage.Format_RGB888)
    a = np.frombuffer(im.constBits().asstring(im.sizeInBytes()), np.uint8).reshape(im.height(), im.bytesPerLine())
    return Image.fromarray(a[:, :im.width() * 3].reshape(im.height(), im.width(), 3).copy()).resize((W, H))


def show_drops(o, t, big=1.0, floor=0.09):
    """every recorded drop at its own time since the boom released it"""
    q = runs[o]
    tau = t - q['t_rel']
    ft = q['ft']; K = len(ft)
    j = np.clip(np.searchsorted(ft, tau), 1, K - 1)
    a = np.clip((tau - ft[j - 1]) / (ft[j] - ft[j - 1]), 0, 1).astype(np.float32)
    cols = np.arange(len(tau))
    vis = (tau > ft[0]) & (tau < ft[-1]) & q['A'][j, cols]
    if not vis.any():
        drop_items[o].setData(color=(0, 0, 0, 0)); return
    jv, cv, av = j[vis], cols[vis], a[vis][:, None]
    p = q['P'][jv - 1, cv] * (1 - av) + q['P'][jv, cv] * av
    radius = q['R'][jv, cv]
    c = np.clip(radius / 2.5e-4, 0, 1)
    colr = np.column_stack((np.tile(COL[o], (len(p), 1)), 0.40 + 0.45 * c))
    drop_items[o].setData(pos=p, color=colr, size=np.maximum(np.clip(radius * 1300, 0.09, 0.34) * big, floor))


def show_deposit(t):
    xs = X0 + np.arange(nx) + 0.5; ys = Y0 + np.arange(ny) + 0.5
    t_cell = xs[None, :] / U + 1.5 + np.maximum(-ys[:, None] - 8, 0) / WIND          # when the cloud has got there
    rgba = np.zeros((ny, nx, 4), np.uint8)
    for i, lv in enumerate(LEV):
        rgba[(grid >= lv) & (t_cell < t)] = (*LVCOL[i], 205)
    dep_item.setData(np.ascontiguousarray(rgba.transpose(1, 0, 2)))
    dep_item.resetTransform(); dep_item.translate(X0, Y0, 0.12)


def tallies(o, t):
    q = runs[o]
    down = (t - q['t_rel']) >= q['tau_land']
    y = q['y_land']; n = len(y)
    return (100 * np.sum(down & (y >= Y_DATUM)) / n, 100 * np.sum(down & (y < Y_DATUM) & (y >= Y_DATUM - 61)) / n)


def panel(d, x0, y0, o, t, w=470):
    a, b = tallies(o, t)
    d.rounded_rectangle((x0, y0, x0 + w, y0 + 116), radius=10, fill=(8, 18, 10, 195))
    d.ellipse((x0 + 14, y0 + 12, x0 + 28, y0 + 26), fill=tuple(int(255 * v) for v in COL[o]))
    d.text((x0 + 36, y0 + 9), NAME[o], fill='white', font=F(13, True))
    for i, (lab, v, colr) in enumerate((('landed before the datum', a, (150, 220, 160)), ('landed on the collector line, 0-61 m', b, (255, 225, 140)))):
        yy = y0 + 38 + 36 * i
        d.text((x0 + 14, yy), lab, fill=(220, 230, 222), font=F(13))
        d.rectangle((x0 + 14, yy + 18, x0 + 14 + (w - 110) * min(v, 100) / 100, yy + 28), fill=colr)
        d.text((x0 + w - 84, yy + 6), f'{v:5.1f} %', fill='white', font=F(16, True))


def hud(img, title, sub, speed, t, extra=None):
    im = Image.new('RGBA', (W, H), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    d.rounded_rectangle((14, 12, 900, 82), radius=10, fill=(8, 18, 10, 190))
    d.text((28, 19), 'CHAPTER 25 · A MIXED-NOZZLE BOOM', fill='white', font=F(21, True))
    d.text((28, 52), 'Air Tractor 802A · 65 m/s · boom 4.6 m above the ground · 70 L/ha · 3.6 m/s crosswind · two nozzle sizes on one boom',
           fill=(212, 230, 214), font=F(13))
    d.rounded_rectangle((14, H - 92, 900, H - 14), radius=10, fill=(8, 18, 10, 195))
    d.text((28, H - 84), title, fill='white', font=F(20, True))
    d.text((28, H - 52), sub, fill=(212, 230, 214), font=F(15))
    fast = speed != 1
    d.rounded_rectangle((914, 12, 1084, 52), radius=10, fill=(150, 60, 20, 225) if fast else (8, 18, 10, 190))
    d.text((928, 21), f'{speed}× faster' if fast else 'real time', fill='white', font=F(17, True))
    for i, o in enumerate(ORIF):
        panel(d, W - 484, 12 + 126 * i, o, t)
    x0, y0 = 14, 96
    d.rounded_rectangle((x0, y0, x0 + 236, y0 + 160), radius=10, fill=(8, 18, 10, 175))
    d.text((x0 + 12, y0 + 6), 'on the ground, % of the', fill='white', font=F(12, True))
    d.text((x0 + 12, y0 + 22), 'intended application rate', fill='white', font=F(12, True))
    for i, lv in enumerate(LEV):
        yy = y0 + 46 + 21 * i
        d.rectangle((x0 + 14, yy, x0 + 40, yy + 15), fill=LVCOL[i]); d.text((x0 + 50, yy), f'at least {lv}', fill=(226, 232, 230), font=F(12))
    if extra is not None:
        im.alpha_composite(extra, (W - extra.width - 14, H - extra.height - 14))
    return Image.alpha_composite(img.convert('RGBA'), im).convert('RGB')


def set_cam(c):
    view.opts['center'] = pg.Vector(*c[:3]); view.opts['distance'] = c[3]; view.opts['elevation'] = c[4]; view.opts['azimuth'] = c[5]


frame_no = 0
T_pass = PASS_LEN / U
cam = None
t = -1.6
while t < T_END:
    xp = U * t
    plane.setTransform(transform_from(Rb, np.array([xp, 0.0, HEIGHT + 0.7])))
    boom.setData(pos=np.array([[xp - 1.0, -BOOM * SPAN / 2, HEIGHT], [xp - 1.0, BOOM * SPAN / 2, HEIGHT]]))
    noz.setData(pos=np.column_stack((np.full(NNOZ, xp - 1.0), ny_, np.full(NNOZ, HEIGHT - 0.12))), color=NOZ_COL, size=NOZ_SIZE)
    passing = t < T_pass + 1.0
    for o in ORIF:
        show_drops(o, t, floor=0.09 if passing else min(0.5, 0.09 + 0.2 * (t - T_pass - 1.0)))
    show_deposit(t)
    if t < 1.2:                    # close on the boom: the two nozzle sizes side by side
        tgt = np.array([xp - 6, 0.0, HEIGHT - 0.5, 26.0, 8.0, 205.0])
        title, sub, speed = 'two nozzle sizes on one boom', 'orange: small orifice, slightly finer spray.   blue: large orifice, most of the flow', 1
    elif passing:
        tgt = np.array([np.clip(xp, -40, PASS_LEN + 20) - 16, -6.0, 2.5, 70.0, 9.0, 236.0])
        title, sub, speed = 'the pass', 'every drop keeps the colour of the nozzle it left', 1
    else:
        s = (t - T_pass - 1.0) / (T_END - T_pass - 1.0)
        tgt = np.array([XM + 10, Y_DATUM - 20.0, 3.0, 170.0 - 20 * s, 10.0 + 10 * s, 292.0 - 34 * s])
        title, sub, speed = 'the crosswind carries the swath across the collector line', 'the datum is one swath width (21.9 m) downwind of the flight line, as in the trial', 4
    cam = tgt.copy() if cam is None else cam + (0.12 if passing else 0.05) * (tgt - cam)
    set_cam(cam); app.processEvents()
    ff.stdin.write(hud(grab(), title, sub, speed, t).tobytes()); frame_no += 1
    t += (1.0 if passing else 4.0) / FPS

# ---- from above, with the comparison
plane.setVisible(False); boom.setVisible(False); noz.setVisible(False)
C = RES['C_field']
fig, ax = plt.subplots(figsize=(6.0, 3.6), facecolor=(0.04, 0.08, 0.05))
ax.set_facecolor((0.04, 0.08, 0.05)); ax.tick_params(colors='w'); [s_.set_color('w') for s_ in ax.spines.values()]
se = [0 if v is None else v for v in C['field_se']]
ax.errorbar(ST, C['field'], yerr=se, fmt='o', color='w', capsize=3, label='measured, mean of ten passes')
ax.plot(ST, C['agdisp'], '--', color=(0.8, 0.8, 0.8), label="the paper's AGDISP 8.29 curve")
ax.plot(ST, C['model'], 's-', color=(0.35, 0.72, 0.90), label='this model')
ax.set_yscale('log'); ax.set_xlabel('metres beyond the datum', color='w', fontsize=9); ax.set_ylabel('deposit, % of application rate', color='w', fontsize=9)
ax.legend(fontsize=8, facecolor=(0.1, 0.15, 0.1), labelcolor='w')
ax.set_title(f"within a factor of two of the field: model {C['model_within_factor_2']} of 9, AGDISP {C['agdisp_within_factor_2']} of 9", color='w', fontsize=9)
fig.tight_layout(); fig.savefig(SCR / '_c25.png', dpi=100, facecolor=fig.get_facecolor()); plt.close(fig)
chart = Image.open(SCR / '_c25.png').convert('RGBA')
tgt = np.array([XM, Y_DATUM - 10.0, 0.0, 520.0, 52.0, 270.0])
n_replay, n_hold = int(7 * FPS), int(8 * FPS)
for i in range(n_replay + n_hold):
    t = min(T_END - 0.5, (T_END - 0.5) * i / n_replay)
    for o in ORIF:
        show_drops(o, t, big=3.0, floor=1.5)
    show_deposit(t)
    cam = cam + 0.08 * (tgt - cam)
    set_cam(cam); app.processEvents()
    hold = i >= n_replay
    ff.stdin.write(hud(grab(), 'the same pass from above' if not hold else 'against the field trial (Butts et al. 2022)',
                       'the two nozzle sizes land almost in the same place: their drop sizes are close' if not hold else
                       'pass marks fixed beforehand; see water_release/chap25_report.md for what passed and what did not',
                       6 if not hold else 1, t, chart if hold else None).tobytes()); frame_no += 1
ff.stdin.close(); ff.wait(); print('frames', frame_no)

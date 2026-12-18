"""Record the second chapter 24 video: the field drift trial the model was
tested against (Fritz et al. 2011), flown twice in the simulation, once with
the fine reference nozzles and once with the coarse drift-reducing nozzles.

Both passes use the repaired wake of chapter 24d, the measured drop-size spectra and the conditions the paper's
own model run used (1.3 m/s crosswind, 28.5 C, 81 % RH). The aircraft pass is
shown in real time; the slow drift that follows is shown four times faster and
labelled so. Each drop is drawn at its own time since the boom released it.

usage: xvfb-run -a python launch_files/chap24/record_chap24_field_video.py out.mp4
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
from water_release.spray_boom import spray, rosin_rammler
from water_release import physics_config as PC
from viewers.city_world_viewer import transform_from, R_NED_TO_ENU
from tools.rotations import euler_to_rotation

out = sys.argv[1]
SCR = Path(os.environ.get('TMPDIR', '/tmp'))
W, H, FPS = 1600, 900, 25
ROOT = Path(__file__).resolve().parents[2]
D = json.load(open(ROOT / 'water_release' / 'agri' / 'fritz2011_aerial.json'))
RES = json.load(open(ROOT / 'water_release' / 'chap24d_results.json'))['24a']      # repaired wake, corrected evaporation
C = D['common']
U, HEIGHT, SWATH = C['airspeed_m_s'], C['release_height_m'], 20.0
SPAN, MASS, BOOM = 15.57, 3000.0, 0.75
WIND, TEMP, RHUM, SOLIDS = 1.3, 28.5, 0.81, 0.0025
PASS_LEN, T_END = 300.0, 52.0
FLOW = C['application_rate_L_ha'] * 1e-7 * SWATH * U
Y_EDGE, Y_TOWER, TOWER_H = -SWATH / 2, -SWATH / 2 - 50.0, 12.5
GAP = 420.0                                  # the two plots side by side in the last shot
NAMES = dict(reference=('fine reference nozzles', 'volume median 109 µm · 44 % of the spray in drops under 100 µm'),
             DRT=('coarse drift-reducing nozzles', 'volume median 335 µm · 3 % of the spray in drops under 100 µm'))

runs = {}
for name in ('reference', 'DRT'):
    t = D['treatments'][name]
    spec = rosin_rammler(t['Dv10_um'] * 1e-6, t['Dv90_um'] * 1e-6)
    print('simulating', name, flush=True)
    r = spray(U=U, height_m=HEIGHT, n_nozzles=t['nozzle_count'], span_m=BOOM * SPAN, P_pa=t['pressure_kPa'] * 1e3,
              deflection_deg=90.0, pass_length_m=PASS_LEN, spectrum=spec, wind=(0.0, -WIND), T_a=273.15 + TEMP, RH=RHUM,
              n_drops=160000, wake=PC.make_wake(SPAN, MASS, U, wind=(0.0, -WIND)), flow_m3s=FLOW, seed=4, solids=SOLIDS, **PC.flight_kwargs(),
              y_stop=Y_TOWER - 60.0, record=2, record_points=22000)
    fr = [f for f in r['frames'] if f['t'] <= T_END + 1]
    idx = fr[0]['index']
    P = np.stack([f['pos'] for f in fr]).astype(np.float32); R = np.stack([f['r'] for f in fr]).astype(np.float32)
    A = np.stack([f['alive'] for f in fr]); ft = np.array([f['t'] for f in fr])
    K, n = A.shape
    # what became of each recorded drop, and when (time since its own release)
    gone = ~A
    kl = np.where(gone.any(axis=0), gone.argmax(axis=0), K - 1)
    cols = np.arange(n)
    yl, zl = P[np.maximum(kl - 1, 0), cols, 1], P[np.maximum(kl - 1, 0), cols, 2]
    landed = gone.any(axis=0) & (zl < 1.0)
    past = P[:, :, 1] < Y_TOWER
    kt = np.where(past.any(axis=0), past.argmax(axis=0), K - 1)
    tower = past.any(axis=0) & (P[kt, cols, 2] <= TOWER_H)
    dry = R <= 1.08 * R[0][None, :] * SOLIDS ** (1 / 3)
    # ground deposit of the whole pass, % of the application rate, 1 m cells
    X0, X1, Y0, Y1 = -20.0, PASS_LEN + 40.0, Y_TOWER - 30.0, 25.0
    nx, ny = int(X1 - X0), int(Y1 - Y0)
    g = np.zeros((ny, nx))
    xi = (r['x'] - X0).astype(int); yi = (r['y'] - Y0).astype(int)
    ok = (xi >= 0) & (xi < nx) & (yi >= 0) & (yi < ny)
    np.add.at(g, (yi[ok], xi[ok]), r['w_tracer'][ok])
    g = 100 * g / (FLOW / U / SWATH)
    runs[name] = dict(P=P, R=R, A=A, ft=ft, t_rel=r['t_release'][idx], dry=dry, grid=g, ext=(X0, Y0, nx, ny),
                      tau_land=np.where(landed, ft[kl], np.inf), y_land=yl,
                      tau_tower=np.where(tower, ft[kt], np.inf))
    print('  landed %.0f %%' % (100 * r['on_ground']), flush=True)

LEV = [2, 10, 30, 60, 90]
cmap = plt.get_cmap('YlGnBu')
LVCOL = [tuple(int(255 * v) for v in cmap(0.28 + 0.15 * i)[:3]) for i in range(len(LEV))]

app = pg.QtWidgets.QApplication([])
view = gl.GLViewWidget(); view.resize(W, H); view.setBackgroundColor((168, 200, 226)); view.opts['fov'] = 50
far = gl.GLMeshItem(vertexes=np.array([[[-4000, -4000, -0.2], [5000, -4000, -0.2], [5000, 4000, -0.2]],
                                       [[-4000, -4000, -0.2], [5000, 4000, -0.2], [-4000, 4000, -0.2]]]),
                    color=(0.40, 0.47, 0.27, 1.0), smooth=False, glOptions='opaque')
view.addItem(far)
FX0, FX1, FY0, FY1 = -200.0, PASS_LEN + GAP + 200.0, -190.0, 110.0
rng = np.random.default_rng(3)
rows_y = np.arange(int(FY1 - FY0))
stripe = 0.5 + 0.5 * np.sin(2 * np.pi * rows_y / 3.0)
tex = np.zeros((int(FX1 - FX0), len(rows_y), 4), np.uint8)
base = np.array([98, 138, 62]); dark = np.array([70, 108, 46])
col = dark[None, :] + (base - dark)[None, :] * stripe[:, None]
tex[:, :, :3] = np.clip(col[None, :, :] + rng.normal(0, 2, (tex.shape[0], 1, 1)), 0, 255)
tex[:, :, 3] = 255
field_item = gl.GLImageItem(tex); field_item.translate(FX0, FY0, 0.0); field_item.setGLOptions('opaque'); view.addItem(field_item)


def trial_site(x_off, label=None):
    """the swath, the line of ground collectors and the 50 m tower of one plot"""
    items = []
    z = 0.25
    sw = np.array([[0, Y_EDGE, z], [PASS_LEN, Y_EDGE, z], [PASS_LEN, -Y_EDGE, z], [0, -Y_EDGE, z], [0, Y_EDGE, z]], float)
    sw[:, 0] += x_off
    items.append(gl.GLLinePlotItem(pos=sw, color=(1, 1, 1, 0.85), width=2))
    xm = x_off + PASS_LEN / 2
    ys = np.concatenate((np.arange(Y_EDGE + 20, Y_EDGE - 0.1, -5.0), Y_EDGE - np.array([1, 2, 5, 10, 20.0])))
    cards = np.column_stack((np.full(len(ys), xm), ys, np.full(len(ys), 0.4)))
    items.append(gl.GLScatterPlotItem(pos=cards, size=1.3, color=(1, 1, 1, 1), pxMode=False))
    line = np.array([[x_off - 10, Y_TOWER, z], [x_off + PASS_LEN + 10, Y_TOWER, z]])
    items.append(gl.GLLinePlotItem(pos=line, color=(1.0, 0.85, 0.3, 0.9), width=2))
    tw = [[xm, Y_TOWER, 0], [xm, Y_TOWER, TOWER_H]]
    for hz in (2.5, 5.0, 7.5, 10.0, 12.5):
        tw += [[xm - 1.5, Y_TOWER, hz], [xm + 1.5, Y_TOWER, hz], [xm, Y_TOWER, hz]]
    items.append(gl.GLLinePlotItem(pos=np.array(tw, float), color=(1.0, 0.85, 0.3, 1), width=4))
    items.append(gl.GLTextItem(pos=(xm + 3, Y_TOWER, TOWER_H + 1.5), text='tower, 50 m downwind', color=(255, 225, 120, 255)))
    if label:
        items.append(gl.GLTextItem(pos=(x_off + 20, 18, 2), text=label, color=(255, 255, 255, 255)))
    for it in items:
        view.addItem(it)
    return items


site = trial_site(0.0)
arrow = np.array([[-40, 45, 0.5], [-40, 5, 0.5], [-45, 13, 0.5], [-40, 5, 0.5], [-35, 13, 0.5]])
view.addItem(gl.GLLinePlotItem(pos=arrow, color=(1, 1, 1, 0.9), width=3))
view.addItem(gl.GLTextItem(pos=(-44, 50, 1), text='wind 1.3 m/s', color=(255, 255, 255, 230)))
dep_items = [gl.GLImageItem(np.zeros((2, 2, 4), np.uint8)) for _ in range(2)]
for it in dep_items:
    it.setGLOptions('translucent'); view.addItem(it)

pts = stl_mesh.Mesh.from_file(os.fspath(ROOT / 'viewers' / 'aircraft1.stl')).points.reshape(-1, 3)
body = 3.9 * pts @ (np.diag([-1, -1, 1]) @ R_NED_TO_ENU.T).T
faces = np.arange(len(body)).reshape(-1, 3)
tri = body[faces]; nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
kf = 0.55 + 0.45 * np.abs(nrm @ np.array([0.3, 0.2, -0.93]))
fc = np.column_stack((np.clip(np.outer(kf, (0.98, 0.80, 0.10)), 0, 1), np.ones(len(faces))))
plane = gl.GLMeshItem(meshdata=gl.MeshData(vertexes=body, faces=faces, faceColors=fc), smooth=False, glOptions='opaque')
view.addItem(plane)
Rb = R_NED_TO_ENU @ euler_to_rotation(0.0, 0.0, np.pi / 2)
boom = gl.GLLinePlotItem(pos=np.zeros((2, 3)), color=(0.95, 0.95, 0.95, 1), width=3); view.addItem(boom)
drop_items = [gl.GLScatterPlotItem(pos=np.zeros((1, 3)), size=0.3, color=(1, 1, 1, 0), pxMode=False) for _ in range(2)]
for it in drop_items:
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


def show_drops(slot, name, t, x_off=0.0, big=1.0, floor=0.09):
    """every recorded drop at its own time since the boom released it"""
    r = runs[name]
    tau = t - r['t_rel']
    ft = r['ft']; K = len(ft)
    j = np.clip(np.searchsorted(ft, tau), 1, K - 1)
    a = np.clip((tau - ft[j - 1]) / (ft[j] - ft[j - 1]), 0, 1).astype(np.float32)
    cols = np.arange(len(tau))
    vis = (tau > ft[0]) & (tau < ft[-1]) & r['A'][j, cols]
    if not vis.any():
        drop_items[slot].setData(color=(0, 0, 0, 0)); return
    jv, cv, av = j[vis], cols[vis], a[vis][:, None]
    p = r['P'][jv - 1, cv] * (1 - av) + r['P'][jv, cv] * av
    p[:, 0] += x_off
    rad = r['R'][jv, cv]; dry = r['dry'][jv, cv]
    c = np.clip(rad / 2.0e-4, 0, 1)
    colr = np.column_stack((0.82 + 0.18 * (1 - c), 0.92 + 0.08 * (1 - c), np.ones(len(p)), 0.40 + 0.45 * c))
    colr[dry] = (1.0, 0.86, 0.55, 0.75)            # dried to its residue, still carrying the dye
    drop_items[slot].setData(pos=p, color=colr, size=np.maximum(np.clip(rad * 1500, 0.09, 0.32) * big, floor))


def show_deposit(slot, name, t, x_off=0.0):
    r = runs[name]; X0, Y0, nx, ny = r['ext']
    g = r['grid']
    xs = X0 + np.arange(nx) + 0.5; ys = Y0 + np.arange(ny) + 0.5
    t_cell = xs[None, :] / U + 1.5 + np.maximum(Y_EDGE + 8 - ys[:, None], 0) / WIND     # when the cloud has got there
    rgba = np.zeros((ny, nx, 4), np.uint8)
    for i, lv in enumerate(LEV):
        rgba[(g >= lv) & (t_cell < t)] = (*LVCOL[i], 205)
    it = dep_items[slot]
    it.setData(np.ascontiguousarray(rgba.transpose(1, 0, 2)))
    it.resetTransform(); it.translate(X0 + x_off, Y0, 0.12)


def tallies(name, t):
    r = runs[name]
    tau = t - r['t_rel']
    down = tau >= r['tau_land']
    y = r['y_land']
    n = len(tau)
    return (100 * np.sum(down & (y >= Y_EDGE) & (y <= -Y_EDGE)) / n, 100 * np.sum(down & (y < Y_EDGE) & (y >= Y_EDGE - 20)) / n,
            100 * np.sum(tau >= r['tau_tower']) / n)


def panel(d, x0, y0, name, t, w=400):
    a, b, c = tallies(name, t)
    d.rounded_rectangle((x0, y0, x0 + w, y0 + 150), radius=10, fill=(8, 18, 10, 195))
    d.text((x0 + 14, y0 + 8), NAMES[name][0], fill='white', font=F(15, True))
    for i, (lab, v, colr) in enumerate((('landed in the swath', a, (150, 220, 160)), ('landed 0-20 m downwind', b, (255, 225, 140)),
                                        ('airborne past the 50 m tower', c, (255, 160, 140)))):
        yy = y0 + 40 + 35 * i
        d.text((x0 + 14, yy), lab, fill=(220, 230, 222), font=F(13))
        d.rectangle((x0 + 14, yy + 18, x0 + 14 + (w - 110) * min(v, 100) / 100, yy + 28), fill=colr)
        d.text((x0 + w - 84, yy + 6), f'{v:5.1f} %', fill='white', font=F(16, True))


def hud(img, title, sub, speed, names, t, extra=None):
    im = Image.new('RGBA', (W, H), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    d.rounded_rectangle((14, 12, 880, 82), radius=10, fill=(8, 18, 10, 190))
    d.text((28, 19), 'CHAPTER 24 · A FIELD DRIFT TRIAL, REPRODUCED', fill='white', font=F(21, True))
    d.text((28, 52), 'Air Tractor 402B · 58 m/s · boom 3 m above the crop · 20 m swath · 1.3 m/s crosswind · measured drop sizes',
           fill=(212, 230, 214), font=F(13))
    d.rounded_rectangle((14, H - 92, 880, H - 14), radius=10, fill=(8, 18, 10, 195))
    d.text((28, H - 84), title, fill='white', font=F(20, True))
    d.text((28, H - 52), sub, fill=(212, 230, 214), font=F(15))
    fast = speed != 1
    d.rounded_rectangle((894, 12, 1064, 52), radius=10, fill=(150, 60, 20, 225) if fast else (8, 18, 10, 190))
    d.text((908, 21), f'{speed}× faster' if fast else 'real time', fill='white', font=F(17, True))
    for i, nm in enumerate(names):
        panel(d, W - 414, 12 + 160 * i, nm, t[i] if isinstance(t, (list, tuple)) else t)
    x0, y0 = 14, 96
    d.rounded_rectangle((x0, y0, x0 + 236, y0 + 176), radius=10, fill=(8, 18, 10, 175))
    d.text((x0 + 12, y0 + 6), 'on the ground, % of the', fill='white', font=F(12, True))
    d.text((x0 + 12, y0 + 22), 'intended application rate', fill='white', font=F(12, True))
    for i, lv in enumerate(LEV):
        yy = y0 + 46 + 21 * i
        d.rectangle((x0 + 14, yy, x0 + 40, yy + 15), fill=LVCOL[i]); d.text((x0 + 50, yy), f'at least {lv}', fill=(226, 232, 230), font=F(12))
    d.ellipse((x0 + 20, y0 + 154, x0 + 32, y0 + 166), fill=(255, 220, 140)); d.text((x0 + 50, y0 + 152), 'dried residue (keeps its dye)', fill=(226, 232, 230), font=F(11))
    if extra is not None:
        im.alpha_composite(extra, (W - extra.width - 14, H - extra.height - 14))
    return Image.alpha_composite(img.convert('RGBA'), im).convert('RGB')


def set_cam(c):
    view.opts['center'] = pg.Vector(*c[:3]); view.opts['distance'] = c[3]; view.opts['elevation'] = c[4]; view.opts['azimuth'] = c[5]


frame_no = 0
T_pass = PASS_LEN / U
XM = PASS_LEN / 2
for name in ('reference', 'DRT'):
    drop_items[1].setData(color=(0, 0, 0, 0)); dep_items[1].setData(np.zeros((2, 2, 4), np.uint8))
    plane.setVisible(True); boom.setVisible(True)
    cam = None
    t = -1.6
    while t < T_END:
        xp = U * t
        plane.setTransform(transform_from(Rb, np.array([xp, 0.0, HEIGHT + 0.6])))
        boom.setData(pos=np.array([[xp - 1.0, -BOOM * SPAN / 2, HEIGHT], [xp - 1.0, BOOM * SPAN / 2, HEIGHT]]))
        passing = t < T_pass + 1.0
        show_drops(0, name, t, floor=0.09 if passing else min(0.55, 0.09 + 0.25 * (t - T_pass - 1.0)))
        show_deposit(0, name, t)
        if passing:                # low, from the downwind side and a little behind
            tgt = np.array([np.clip(xp, -40, PASS_LEN + 20) - 14, -4.0, 2.5, 62.0, 9.0, 236.0])
            title, sub, speed = f'pass with the {NAMES[name][0]}', NAMES[name][1], 1
        else:                      # from beyond the tower, watching the cloud come
            s = (t - T_pass - 1.0) / (T_END - T_pass - 1.0)
            tgt = np.array([XM + 10, -28.0, 3.0, 150.0 - 20 * s, 9.0 + 9 * s, 292.0 - 34 * s])
            title = 'the fine drops dry out and ride the wind towards the tower' if name == 'reference' else 'the coarse drops are already on the ground'
            sub, speed = 'the study catches them on the ground cards and on the tower, 50 m beyond the swath', 4
        cam = tgt.copy() if cam is None else cam + (0.12 if passing else 0.05) * (tgt - cam)
        set_cam(cam); app.processEvents()
        ff.stdin.write(hud(grab(), title, sub, speed, [name], t).tobytes()); frame_no += 1
        t += (1.0 if passing else 4.0) / FPS

# ---- both plots side by side, from above
plane.setVisible(False); boom.setVisible(False)
trial_site(GAP, 'coarse drift-reducing nozzles')
view.addItem(gl.GLTextItem(pos=(20, 18, 2), text='fine reference nozzles', color=(255, 255, 255, 255)))
cam = None
t = 0.0
tgt = np.array([(PASS_LEN + GAP) / 2, -28.0, 0.0, 980.0, 50.0, 270.0])
fr_ = dict(field=D['field_reduction_percent'], model=RES['reductions']['base'])
fig, ax = plt.subplots(figsize=(5.6, 3.3), facecolor=(0.04, 0.08, 0.05))
ax.set_facecolor((0.04, 0.08, 0.05)); ax.tick_params(colors='w'); [s_.set_color('w') for s_ in ax.spines.values()]
xs = np.arange(2)
ax.bar(xs - 0.2, [fr_['field']['downwind']['mean'], fr_['field']['tower_50m']['mean']], 0.4, yerr=[fr_['field']['downwind']['sd'], fr_['field']['tower_50m']['sd']],
       color=(0.85, 0.85, 0.85), ecolor='w', capsize=5, label='measured in the field')
ax.bar(xs + 0.2, [fr_['model']['downwind']['mean'], fr_['model']['tower']['mean']], 0.4, color=(0.35, 0.72, 0.90), label='this model')
ax.set_xticks(xs); ax.set_xticklabels(['on the ground,\n0-20 m downwind', 'airborne at the\n50 m tower'], color='w')
ax.set_ylabel('drift cut by the coarse nozzle (%)', color='w', fontsize=9); ax.set_ylim(0, 105)
ax.legend(fontsize=8, facecolor=(0.1, 0.15, 0.1), labelcolor='w', loc='upper left')
ax.set_title('three valid field replicates, each at its own weather', color='w', fontsize=9)
fig.tight_layout(); fig.savefig(SCR / '_c24f.png', dpi=100, facecolor=fig.get_facecolor()); plt.close(fig)
chart = Image.open(SCR / '_c24f.png').convert('RGBA')
n_replay, n_hold = int(8 * FPS), int(8 * FPS)
for i in range(n_replay + n_hold):
    t = min(T_END - 0.5, (T_END - 0.5) * i / n_replay)
    show_drops(0, 'reference', t, 0.0, big=4.0, floor=2.4); show_drops(1, 'DRT', t, GAP, big=4.0, floor=2.4)
    show_deposit(0, 'reference', t, 0.0); show_deposit(1, 'DRT', t, GAP)
    cam = tgt.copy() if cam is None else cam + 0.08 * (tgt - cam)
    set_cam(cam); app.processEvents()
    hold = i >= n_replay
    ff.stdin.write(hud(grab(), 'the same pass, two nozzle sets' if not hold else 'this trial: both reductions fall inside the measured range',
                       'left: fine reference nozzles.   right: coarse drift-reducing nozzles' if not hold else
                       'pass mark fixed beforehand. Two further studies were then failed: deposit width and release height (see the report).',
                       6 if not hold else 1, ['reference', 'DRT'], t, chart if hold else None).tobytes()); frame_no += 1
ff.stdin.close(); ff.wait(); print('frames', frame_no)

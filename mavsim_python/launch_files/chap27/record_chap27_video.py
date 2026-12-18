"""Record the chapter 27 video: three passes of the simulated Air Tractor 402B
over the same four management zones (28, 47, 56 and 37 L/ha, 81 m each), on
three lanes side by side:
  1. no lead time: every rate change arrives late,
  2. the 0.5 s lead the authors of the 2009 study set, position fixes at 5 Hz,
  3. the same lead with fixes at 20 Hz.
The ground is coloured by what was laid against what was prescribed. The
flow lag, the delay from position to command and the throw of the spray come
from water_release/chap27_results.json. Shown slower than real time and
labelled so.

usage: xvfb-run -a python launch_files/chap27/record_chap27_video.py out.mp4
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
from water_release import variable_rate as VR
from viewers.city_world_viewer import transform_from, R_NED_TO_ENU
from tools.rotations import euler_to_rotation

out = sys.argv[1]
SCR = Path(os.environ.get('TMPDIR', '/tmp'))
W, H, FPS = 1600, 900, 25
ROOT = Path(__file__).resolve().parents[2]
RES = json.load(open(ROOT / 'water_release' / 'chap27_results.json'))
TAU, DELAY = RES['A_flow_response']['tau_s'], RES['A_flow_response']['delay_s']
SYS = RES['C2_onset_after_one_calibration']['system_delay_s']
KER = (np.array(RES['throw']['rate|47']['off']), np.array(RES['throw']['rate|47']['share']))
U, HEIGHT, SWATH, ZONE, S0, DT = 65.0, 3.0, 18.3, 81.0, 150.0, 0.01
RATES = [28, 47, 56, 37]
FIELD_L = 2 * S0 + 4 * ZONE
LANE_Y = [0.0, 32.0, 64.0]
SLOW = 3                                           # playback, times slower than real time
PX = 0.5                                           # metres per pixel of the ground picture
PRESC = VR.Prescription(S0 + ZONE * np.arange(5), RATES)
SCEN = [dict(lead=0.0, hz=5.0, title='no lead time', sub='the command follows the position fix; every change of rate arrives late'),
        dict(lead=0.5, hz=5.0, title='lead 0.5 s, position 5 times a second', sub='the setting of the 2009 field study: the controller looks half a second ahead'),
        dict(lead=0.5, hz=20.0, title='lead 0.5 s, position 20 times a second', sub='faster fixes: the changes of rate land closer to the boundaries')]
cmap = plt.get_cmap('RdYlGn')


def colour(ratio):
    """deposit / prescribed rate -> colour: red too little, green right, blue too much"""
    r = np.clip(ratio, 0, 2)
    c = np.zeros(r.shape + (3,))
    lo = r <= 1
    c[lo] = np.array(cmap(0.08 + 0.80 * r[lo]))[:, :3]
    hi = ~lo
    t = (r[hi] - 1)[:, None]
    c[hi] = (1 - t) * np.array(cmap(0.88))[:3] + t * np.array([0.10, 0.25, 0.75])
    return (255 * c).astype(np.uint8)


FL = VR.steady_pass(U, HEIGHT, FIELD_L / U, DT)
XS = (np.arange(int(FIELD_L / PX)) + 0.5) * PX
for sc in SCEN:
    cmd = VR.command(FL, PRESC, SWATH, sc['lead'], sc['hz'], SYS, 0.35 / sc['hz'])
    q = VR.boom_flow(cmd, DT, TAU, DELAY)
    g, dep = VR.deposit(FL, q, KER, SWATH, s_range=(0.0, FIELD_L))
    dep = dep / KER[1].sum()
    sc.update(cmd=cmd, q=q, g=g, dep=dep, acc=VR.zone_accuracy(g, dep, PRESC))
    want = PRESC.rate(XS); got = np.interp(XS, g, dep)
    ratio = np.where(want > 0, got / np.maximum(want, 1e-9), np.where(got > 1.0, 2.0, 0.0))
    sc['rgb'] = colour(ratio); sc['alpha'] = np.where((want > 0) | (got > 1.0), 225, 0)

app = pg.QtWidgets.QApplication([])
view = gl.GLViewWidget(); view.resize(W, H); view.setBackgroundColor((168, 200, 226)); view.opts['fov'] = 50
view.addItem(gl.GLMeshItem(vertexes=np.array([[[-4000, -4000, -0.2], [5000, -4000, -0.2], [5000, 4000, -0.2]],
                                              [[-4000, -4000, -0.2], [5000, 4000, -0.2], [-4000, 4000, -0.2]]]),
                           color=(0.40, 0.47, 0.27, 1.0), smooth=False, glOptions='opaque'))
rng = np.random.default_rng(3)
tex = np.zeros((int(FIELD_L + 400), 400, 4), np.uint8)
stripe = 0.5 + 0.5 * np.sin(2 * np.pi * np.arange(tex.shape[1]) / 3.0)
base = np.array([98, 138, 62]); dark = np.array([70, 108, 46])
tex[:, :, :3] = np.clip((dark[None, :] + (base - dark)[None, :] * stripe[:, None])[None, :, :] + rng.normal(0, 2, (tex.shape[0], 1, 1)), 0, 255)
tex[:, :, 3] = 255
fi = gl.GLImageItem(tex); fi.translate(-200, -170, 0.0); fi.setGLOptions('opaque'); view.addItem(fi)
for e in PRESC.edges:                                # zone boundaries across all three lanes
    view.addItem(gl.GLLinePlotItem(pos=np.array([[e, LANE_Y[0] - 16, .3], [e, LANE_Y[-1] + 16, .3]]), color=(1, 1, 1, 0.95), width=2))
NY = int(SWATH / PX)
dep_items = []
for yl in LANE_Y:
    it = gl.GLImageItem(np.zeros((2, 2, 4), np.uint8)); it.setGLOptions('translucent')
    it.scale(PX, PX, 1.0); it.translate(0, yl - SWATH / 2, 0.12); view.addItem(it); dep_items.append(it)
pts = stl_mesh.Mesh.from_file(os.fspath(ROOT / 'viewers' / 'aircraft1.stl')).points.reshape(-1, 3)
body = 4.5 * pts @ (np.diag([-1, -1, 1]) @ R_NED_TO_ENU.T).T
faces = np.arange(len(body)).reshape(-1, 3)
tri = body[faces]; nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
kf = 0.55 + 0.45 * np.abs(nrm @ np.array([0.3, 0.2, -0.93]))
fc = np.column_stack((np.clip(np.outer(kf, (0.98, 0.80, 0.10)), 0, 1), np.ones(len(faces))))
plane = gl.GLMeshItem(meshdata=gl.MeshData(vertexes=body, faces=faces, faceColors=fc), smooth=False, glOptions='opaque'); view.addItem(plane)
R_fwd = R_NED_TO_ENU @ euler_to_rotation(0.0, 0.0, np.pi / 2)
mist = gl.GLScatterPlotItem(pos=np.zeros((1, 3)), size=0.5, color=(1, 1, 1, 0), pxMode=False); mist.setGLOptions('translucent'); view.addItem(mist)
view.show()
F = lambda s_, b=False: ImageFont.truetype('DejaVuSans-Bold.ttf' if b else 'DejaVuSans.ttf', s_)
ff = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}',
                       '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '25', '-preset', 'slow',
                       '-movflags', '+faststart', out], stdin=subprocess.PIPE)
CW, CH, AX = 760, 250, (0.09, 0.20, 0.89, 0.72)      # chart size (px) and axes box (figure fractions)


def chart(sc):
    fig = plt.figure(figsize=(CW / 100, CH / 100), facecolor=(0.04, 0.08, 0.05))
    a = fig.add_axes(AX); a.set_facecolor((0.04, 0.08, 0.05)); a.tick_params(colors='w', labelsize=8); [s_.set_color('w') for s_ in a.spines.values()]
    a.step(PRESC.edges, RATES + [RATES[-1]], where='post', color='w', lw=1.2); a.plot([PRESC.edges[0]] * 2, [0, RATES[0]], 'w', lw=1.2); a.plot([PRESC.edges[-1]] * 2, [0, RATES[-1]], 'w', lw=1.2)
    a.plot(sc['g'], sc['dep'], color=(0.5, 0.85, 1.0), lw=1.6)
    a.set_xlim(0, FIELD_L); a.set_ylim(0, 65); a.set_xlabel('along the track (m)', color='w', fontsize=8); a.set_ylabel('L/ha', color='w', fontsize=8)
    a.text(0.01, 0.9, 'white: prescription    blue: laid on the ground', color='w', fontsize=8, transform=a.transAxes)
    fig.savefig(SCR / '_c27.png', dpi=100, facecolor=fig.get_facecolor()); plt.close(fig)
    full = Image.open(SCR / '_c27.png').convert('RGBA')
    fig = plt.figure(figsize=(CW / 100, CH / 100), facecolor=(0.04, 0.08, 0.05))
    a = fig.add_axes(AX); a.set_facecolor((0.04, 0.08, 0.05)); a.tick_params(colors='w', labelsize=8); [s_.set_color('w') for s_ in a.spines.values()]
    a.step(PRESC.edges, RATES + [RATES[-1]], where='post', color='w', lw=1.2); a.plot([PRESC.edges[0]] * 2, [0, RATES[0]], 'w', lw=1.2); a.plot([PRESC.edges[-1]] * 2, [0, RATES[-1]], 'w', lw=1.2)
    a.set_xlim(0, FIELD_L); a.set_ylim(0, 65); a.set_xlabel('along the track (m)', color='w', fontsize=8); a.set_ylabel('L/ha', color='w', fontsize=8)
    a.text(0.01, 0.9, 'white: prescription    blue: laid on the ground', color='w', fontsize=8, transform=a.transAxes)
    fig.savefig(SCR / '_c27.png', dpi=100, facecolor=fig.get_facecolor()); plt.close(fig)
    return full, Image.open(SCR / '_c27.png').convert('RGBA')


def chart_at(pair, x):
    """the chart with the deposit drawn up to position x"""
    full, empty = pair
    px = int(np.clip((AX[0] + AX[2] * x / FIELD_L) * CW, 0, CW))
    im = empty.copy(); im.paste(full.crop((0, 0, px, CH)), (0, 0))
    return im


def grab():
    im = view.grabFramebuffer().convertToFormat(QImage.Format_RGB888)
    a = np.frombuffer(im.constBits().asstring(im.sizeInBytes()), np.uint8).reshape(im.height(), im.bytesPerLine())
    return Image.fromarray(a[:, :im.width() * 3].reshape(im.height(), im.width(), 3).copy()).resize((W, H))


def hud(img, title, sub, slow, right, extra=None):
    im = Image.new('RGBA', (W, H), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    d.rounded_rectangle((14, 12, 760, 82), radius=10, fill=(8, 18, 10, 190))
    d.text((28, 19), 'CHAPTER 27 · VARIABLE-RATE PASS', fill='white', font=F(21, True))
    d.text((28, 52), 'Air Tractor 402B · 65 m/s · four zones of 81 m: 28, 47, 56, 37 L/ha · white lines: zone boundaries', fill=(212, 230, 214), font=F(13))
    d.rounded_rectangle((14, H - 92, 820, H - 14), radius=10, fill=(8, 18, 10, 195))
    d.text((28, H - 84), title, fill='white', font=F(20, True)); d.text((28, H - 52), sub, fill=(212, 230, 214), font=F(15))
    d.rounded_rectangle((774, 12, 944, 52), radius=10, fill=(150, 60, 20, 225) if slow != 1 else (8, 18, 10, 190))
    d.text((788, 21), f'{slow}× slower' if slow != 1 else 'real time', fill='white', font=F(17, True))
    d.rounded_rectangle((W - 600, 12, W - 14, 22 + 34 * len(right)), radius=10, fill=(8, 18, 10, 195))
    for i, (txt, col) in enumerate(right):
        d.text((W - 586, 20 + 34 * i), txt, fill=col, font=F(18, True))
    x0, y0 = 14, 96
    d.rounded_rectangle((x0, y0, x0 + 270, y0 + 122), radius=10, fill=(8, 18, 10, 175))
    d.text((x0 + 12, y0 + 6), 'laid / prescribed', fill='white', font=F(12, True))
    for i, (v, lab) in enumerate(((0.3, 'far too little'), (0.7, 'too little'), (1.0, 'as prescribed'), (1.6, 'too much, or where none was wanted'))):
        yy = y0 + 30 + 21 * i
        d.rectangle((x0 + 14, yy, x0 + 40, yy + 15), fill=tuple(int(c) for c in colour(np.array([v]))[0])); d.text((x0 + 50, yy), f'{v:.1f}  {lab}', fill=(226, 232, 230), font=F(12))
    if extra is not None:
        im.alpha_composite(extra, (W - extra.width - 14, H - extra.height - 14))
    return Image.alpha_composite(img.convert('RGBA'), im).convert('RGB')


def set_cam(c):
    view.opts['center'] = pg.Vector(*c[:3]); view.opts['distance'] = c[3]; view.opts['elevation'] = c[4]; view.opts['azimuth'] = c[5]


def show_lane(k, upto):
    sc = SCEN[k]
    n = int(np.clip(upto / PX, 0, len(XS)))
    rgba = np.zeros((len(XS), NY, 4), np.uint8)
    rgba[:n, :, :3] = sc['rgb'][:n, None, :]; rgba[:n, :, 3] = sc['alpha'][:n, None]
    rgba[:, :2, 3] = rgba[:, :2, 3] // 2; rgba[:, -2:, 3] = rgba[:, -2:, 3] // 2
    dep_items[k].setData(np.ascontiguousarray(rgba))


WHITE, GOOD, BAD = (255, 255, 255), (150, 220, 160), (255, 170, 140)
frame_no = 0
cam = None
for k, sc in enumerate(SCEN):
    pair = chart(sc)
    right = [(f"fixes {sc['hz']:.0f} per second · lead {sc['lead']:.1f} s", WHITE)]
    done = right + [(f"within 10 % of the prescribed rate: {100 * sc['acc']:.0f} % of the length", GOOD if sc['acc'] > 0.85 else BAD)]
    t = -1.0
    while t < FIELD_L / U + 0.6:
        xp = U * t
        show_lane(k, xp - 6.0)
        plane.setVisible(True); plane.setTransform(transform_from(R_fwd, np.array([xp, LANE_Y[k], HEIGHT + 0.7])))
        n = 900; back = rng.random(n) * 60
        xm = xp - back
        flow = np.interp(xm, FL['s'], sc['q'], left=0, right=0)
        on = flow > 5
        mp = np.column_stack((xm, LANE_Y[k] + (rng.random(n) - 0.5) * (0.75 * 15.5 + 0.12 * back), np.clip(HEIGHT - back * 0.06 - rng.random(n) * 0.8, 0.2, None)))
        mist.setData(pos=mp[on] if on.any() else np.zeros((1, 3)), color=(1, 1, 1, 0.35 if on.any() else 0.0), size=0.45)
        tgt = np.array([xp - 35, LANE_Y[k], 2.0, 150.0, 24.0, 205.0])
        cam = tgt.copy() if cam is None else cam + 0.10 * (tgt - cam)
        set_cam(cam); app.processEvents()
        ff.stdin.write(hud(grab(), f'pass {k + 1}: ' + sc['title'], sc['sub'], SLOW, right, chart_at(pair, xp - 6.0)).tobytes()); frame_no += 1
        t += 1.0 / (SLOW * FPS)
    plane.setVisible(False); mist.setData(color=(0, 0, 0, 0)); show_lane(k, FIELD_L)
    for i in range(int(5 * FPS)):
        tgt = np.array([FIELD_L / 2, LANE_Y[1], 0.0, 430.0, 50.0, 250.0])
        cam = cam + 0.06 * (tgt - cam); set_cam(cam); app.processEvents()
        ff.stdin.write(hud(grab(), f'pass {k + 1}: ' + sc['title'], sc['sub'], 1, done, pair[0]).tobytes()); frame_no += 1
summary = [(f"pass {k + 1}: {sc['title']}:  {100 * sc['acc']:.0f} %", GOOD if sc['acc'] > 0.85 else BAD) for k, sc in enumerate(SCEN)]
for i in range(int(7 * FPS)):
    tgt = np.array([FIELD_L / 2, LANE_Y[1], 0.0, 400.0, 66.0, 270.0])
    cam = cam + 0.05 * (tgt - cam); set_cam(cam); app.processEvents()
    ff.stdin.write(hud(grab(), 'the three passes side by side', 'share of the prescribed length within 10 % of its rate; delays fitted to the 2005 trials',
                       1, summary).tobytes()); frame_no += 1
ff.stdin.close(); ff.wait(); print('frames', frame_no)

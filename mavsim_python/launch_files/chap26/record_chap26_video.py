"""Record the chapter 26 video: the same field sprayed twice by the simulated
Air Tractor 802A, once with the lanes too far apart and once at the effective
swath found by the pattern test. The deposit laid by each pass is the
single-pass pattern of water_release/chap26_results.json (boom 75 % of span,
no crosswind); alternate passes are flown in opposite directions.
The passes are shown faster than real time and labelled so.

usage: xvfb-run -a python launch_files/chap26/record_chap26_video.py out.mp4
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
from water_release import swath as SW
from viewers.city_world_viewer import transform_from, R_NED_TO_ENU
from tools.rotations import euler_to_rotation

out = sys.argv[1]
SCR = Path(os.environ.get('TMPDIR', '/tmp'))
W, H, FPS = 1600, 900, 25
ROOT = Path(__file__).resolve().parents[2]
RES = json.load(open(ROOT / 'water_release' / 'chap26_results.json'))
run = RES['runs']['W|boom|0.75']
YP, PAT = np.array(run['y']), np.array(run['pattern'])
SPAC = np.array(RES['spacings_m']); CVC = 100 * np.array(run['back_and_forth']['cv'])
EFF = run['back_and_forth']['swath_cv15']
WIDE = round(1.6 * EFF)
U, HEIGHT, SPAN, BOOM = 64.7, 3.0, 18.06, 0.75
FIELD_L, FIELD_W = 600.0, 200.0
SPEED = 3                                         # playback, times real time
cmap = plt.get_cmap('RdYlGn')


def colour(ratio):
    """deposit / intended rate -> colour: red too little, green right, blue too much"""
    r = np.clip(ratio, 0, 2)
    rgb = np.where((r <= 1)[..., None], np.array(cmap(np.clip(r, 0, 1) * 0.5 + 0.5 * (r > 0.85) * 0.0))[..., :3] if False else 0, 0)
    c = np.zeros(r.shape + (3,))
    lo = r <= 1
    c[lo] = np.array(cmap(0.08 + 0.80 * r[lo]))[:, :3]                 # red -> yellow -> green
    hi = ~lo
    t = (r[hi] - 1)[:, None]
    c[hi] = (1 - t) * np.array(cmap(0.88))[:3] + t * np.array([0.10, 0.25, 0.75])
    return (255 * c).astype(np.uint8)


def lanes(spacing):
    n = int(np.floor(FIELD_W / spacing))
    y0 = (FIELD_W - (n - 1) * spacing) / 2
    return [y0 + k * spacing for k in range(n)]


def deposit_map(spacing, t):
    """deposit / intended rate on a 1 m grid at time t of the job (passes one after another, turns of 6 s)"""
    ys = np.arange(FIELD_W) + 0.5; xs = np.arange(FIELD_L) + 0.5
    g = np.zeros((len(ys), len(xs)))
    T = FIELD_L / U + 6.0
    for k, yl in enumerate(lanes(spacing)):
        tk = t - k * T
        if tk <= 0:
            break
        prof = np.interp((ys - yl) * (-1 if k % 2 else 1), YP, PAT, left=0, right=0) * spacing
        xa = min(tk * U, FIELD_L)
        done = (xs <= xa) if k % 2 == 0 else (xs >= FIELD_L - xa)
        g[:, done] += prof[:, None]
    return g


def plane_state(spacing, t):
    T = FIELD_L / U + 6.0
    ls = lanes(spacing)
    k = int(t // T)
    if k >= len(ls):
        return None
    tk = t - k * T
    xa = -60 + tk * U
    if xa > FIELD_L + 60:
        return None
    return (xa if k % 2 == 0 else FIELD_L - xa, ls[k], k % 2)


app = pg.QtWidgets.QApplication([])
view = gl.GLViewWidget(); view.resize(W, H); view.setBackgroundColor((168, 200, 226)); view.opts['fov'] = 50
view.addItem(gl.GLMeshItem(vertexes=np.array([[[-4000, -4000, -0.2], [5000, -4000, -0.2], [5000, 4000, -0.2]],
                                              [[-4000, -4000, -0.2], [5000, 4000, -0.2], [-4000, 4000, -0.2]]]),
                           color=(0.40, 0.47, 0.27, 1.0), smooth=False, glOptions='opaque'))
rng = np.random.default_rng(3)
tex = np.zeros((int(FIELD_L + 400), int(FIELD_W + 300), 4), np.uint8)
stripe = 0.5 + 0.5 * np.sin(2 * np.pi * np.arange(tex.shape[1]) / 3.0)
base = np.array([98, 138, 62]); dark = np.array([70, 108, 46])
tex[:, :, :3] = np.clip((dark[None, :] + (base - dark)[None, :] * stripe[:, None])[None, :, :] + rng.normal(0, 2, (tex.shape[0], 1, 1)), 0, 255)
tex[:, :, 3] = 255
fi = gl.GLImageItem(tex); fi.translate(-200, -150, 0.0); fi.setGLOptions('opaque'); view.addItem(fi)
edge = np.array([[0, 0, .3], [FIELD_L, 0, .3], [FIELD_L, FIELD_W, .3], [0, FIELD_W, .3], [0, 0, .3]], float)
view.addItem(gl.GLLinePlotItem(pos=edge, color=(1, 1, 1, 0.9), width=2))
dep_item = gl.GLImageItem(np.zeros((2, 2, 4), np.uint8)); dep_item.setGLOptions('translucent'); dep_item.translate(0, 0, 0.12); view.addItem(dep_item)
pts = stl_mesh.Mesh.from_file(os.fspath(ROOT / 'viewers' / 'aircraft1.stl')).points.reshape(-1, 3)
body = 4.5 * pts @ (np.diag([-1, -1, 1]) @ R_NED_TO_ENU.T).T
faces = np.arange(len(body)).reshape(-1, 3)
tri = body[faces]; nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
kf = 0.55 + 0.45 * np.abs(nrm @ np.array([0.3, 0.2, -0.93]))
fc = np.column_stack((np.clip(np.outer(kf, (0.98, 0.80, 0.10)), 0, 1), np.ones(len(faces))))
plane = gl.GLMeshItem(meshdata=gl.MeshData(vertexes=body, faces=faces, faceColors=fc), smooth=False, glOptions='opaque'); view.addItem(plane)
R_fwd = R_NED_TO_ENU @ euler_to_rotation(0.0, 0.0, np.pi / 2); R_back = R_NED_TO_ENU @ euler_to_rotation(0.0, 0.0, -np.pi / 2)
mist = gl.GLScatterPlotItem(pos=np.zeros((1, 3)), size=0.5, color=(1, 1, 1, 0), pxMode=False); mist.setGLOptions('translucent'); view.addItem(mist)
view.show()
F = lambda s_, b=False: ImageFont.truetype('DejaVuSans-Bold.ttf' if b else 'DejaVuSans.ttf', s_)
ff = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}',
                       '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '25', '-preset', 'slow',
                       '-movflags', '+faststart', out], stdin=subprocess.PIPE)


def grab():
    im = view.grabFramebuffer().convertToFormat(QImage.Format_RGB888)
    a = np.frombuffer(im.constBits().asstring(im.sizeInBytes()), np.uint8).reshape(im.height(), im.bytesPerLine())
    return Image.fromarray(a[:, :im.width() * 3].reshape(im.height(), im.width(), 3).copy()).resize((W, H))


def chart(spacing):
    fig, ax = plt.subplots(1, 2, figsize=(7.6, 2.9), facecolor=(0.04, 0.08, 0.05))
    for a in ax:
        a.set_facecolor((0.04, 0.08, 0.05)); a.tick_params(colors='w', labelsize=8); [s_.set_color('w') for s_ in a.spines.values()]
    yy, tot = SW.overlap(YP, PAT, spacing, 'back_and_forth')
    ax[0].plot(np.concatenate((yy, yy + yy[-1] + 0.5)), np.tile(tot * spacing, 2), color=(0.5, 0.85, 1.0))
    ax[0].axhline(1, color='w', ls='--', lw=0.8); ax[0].set_ylim(0, 2.2)
    ax[0].set_xlabel('across the field (m)', color='w', fontsize=8); ax[0].set_ylabel('deposit / intended', color='w', fontsize=8)
    ax[1].plot(SPAC, CVC, color=(0.5, 0.85, 1.0)); ax[1].axhline(15, color='w', ls='--', lw=0.8)
    ax[1].plot([spacing], [np.interp(spacing, SPAC, CVC)], 'o', color=(1, 0.6, 0.3), ms=8)
    ax[1].set_ylim(0, 80); ax[1].set_xlim(4, 50); ax[1].set_xlabel('lane spacing (m)', color='w', fontsize=8); ax[1].set_ylabel('unevenness, CV (%)', color='w', fontsize=8)
    fig.tight_layout(); fig.savefig(SCR / '_c26.png', dpi=100, facecolor=fig.get_facecolor()); plt.close(fig)
    return Image.open(SCR / '_c26.png').convert('RGBA')


def hud(img, title, sub, speed, spacing, extra=None):
    im = Image.new('RGBA', (W, H), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    d.rounded_rectangle((14, 12, 900, 82), radius=10, fill=(8, 18, 10, 190))
    d.text((28, 19), 'CHAPTER 26 · CALIBRATING THE SWATH', fill='white', font=F(21, True))
    d.text((28, 52), 'Air Tractor 802A · boom 75 % of the span · 3 m above the crop · no crosswind · passes flown back and forth',
           fill=(212, 230, 214), font=F(13))
    d.rounded_rectangle((14, H - 92, 900, H - 14), radius=10, fill=(8, 18, 10, 195))
    d.text((28, H - 84), title, fill='white', font=F(20, True)); d.text((28, H - 52), sub, fill=(212, 230, 214), font=F(15))
    d.rounded_rectangle((914, 12, 1084, 52), radius=10, fill=(150, 60, 20, 225) if speed != 1 else (8, 18, 10, 190))
    d.text((928, 21), f'{speed}× faster' if speed != 1 else 'real time', fill='white', font=F(17, True))
    cvv = float(np.interp(spacing, SPAC, CVC))
    d.rounded_rectangle((W - 330, 12, W - 14, 100), radius=10, fill=(8, 18, 10, 195))
    d.text((W - 316, 20), f'lane spacing {spacing:.0f} m', fill='white', font=F(19, True))
    d.text((W - 316, 54), f'unevenness (CV) {cvv:.0f} %', fill=(255, 170, 140) if cvv > 15 else (150, 220, 160), font=F(19, True))
    x0, y0 = 14, 96
    d.rounded_rectangle((x0, y0, x0 + 250, y0 + 122), radius=10, fill=(8, 18, 10, 175))
    d.text((x0 + 12, y0 + 6), 'deposit / intended rate', fill='white', font=F(12, True))
    for i, (v, lab) in enumerate(((0.3, 'far too little'), (0.7, 'too little'), (1.0, 'as intended'), (1.6, 'too much'))):
        yy = y0 + 30 + 21 * i
        d.rectangle((x0 + 14, yy, x0 + 40, yy + 15), fill=tuple(int(c) for c in colour(np.array([v]))[0])); d.text((x0 + 50, yy), f'{v:.1f}  {lab}', fill=(226, 232, 230), font=F(12))
    if extra is not None:
        im.alpha_composite(extra, (W - extra.width - 14, H - extra.height - 14))
    return Image.alpha_composite(img.convert('RGBA'), im).convert('RGB')


def set_cam(c):
    view.opts['center'] = pg.Vector(*c[:3]); view.opts['distance'] = c[3]; view.opts['elevation'] = c[4]; view.opts['azimuth'] = c[5]


frame_no = 0
cam = None
for spacing, title, sub in ((WIDE, 'lanes too far apart', 'each pass lays its pattern; between the lanes the crop gets too little'),
                            (EFF, 'lanes at the effective swath', 'the widest spacing at which the overlapped deposit stays within 15 % unevenness')):
    T_job = len(lanes(spacing)) * (FIELD_L / U + 6.0)
    ch = chart(spacing)
    t = 0.0
    while t < T_job + 1.0:
        g = deposit_map(spacing, t)
        rgba = np.zeros(g.shape + (4,), np.uint8); rgba[..., :3] = colour(g); rgba[..., 3] = np.where(g > 0.02, 215, 0)
        dep_item.setData(np.ascontiguousarray(rgba.transpose(1, 0, 2)))
        ps = plane_state(spacing, t)
        if ps is None:
            plane.setVisible(False); mist.setData(color=(0, 0, 0, 0))
        else:
            xp, yp, back = ps
            plane.setVisible(True); plane.setTransform(transform_from(R_back if back else R_fwd, np.array([xp, yp, HEIGHT + 0.7])))
            n = 900; s_ = rng.random(n) * 70
            on = (xp - s_ * (-1 if back else 1) > 0) & (xp - s_ * (-1 if back else 1) < FIELD_L)
            mp = np.column_stack((xp - s_ * (-1 if back else 1), yp + (rng.random(n) - 0.5) * (BOOM * SPAN + 0.12 * s_), np.clip(HEIGHT - s_ * 0.05 - rng.random(n) * 0.8, 0.2, None)))
            mist.setData(pos=mp[on], color=(1, 1, 1, 0.35), size=0.45)
        if t < 5.0 and ps is not None:
            tgt = np.array([ps[0] - 30, ps[1], 3.0, 110.0, 12.0, 215.0])
        else:
            tgt = np.array([FIELD_L / 2, FIELD_W / 2 - 15, 0.0, 560.0, 46.0, 250.0])
        cam = tgt.copy() if cam is None else cam + 0.06 * (tgt - cam)
        set_cam(cam); app.processEvents()
        ff.stdin.write(hud(grab(), title, sub, SPEED, spacing).tobytes()); frame_no += 1
        t += SPEED / FPS
    plane.setVisible(False); mist.setData(color=(0, 0, 0, 0))
    for i in range(int(5 * FPS)):
        tgt = np.array([FIELD_L / 2, FIELD_W / 2 - 15, 0.0, 520.0, 62.0, 270.0])
        cam = cam + 0.06 * (tgt - cam); set_cam(cam); app.processEvents()
        ff.stdin.write(hud(grab(), title + ': the finished field', 'left: deposit across the field.   right: unevenness against lane spacing, with this job marked',
                           1, spacing, ch).tobytes()); frame_no += 1
ff.stdin.close(); ff.wait(); print('frames', frame_no)

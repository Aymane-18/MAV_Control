"""Record the chapter 24 video: a spray aircraft treating a field in four passes.

Shown in real time. Each droplet appears when the boom releases it (the
simulation flies a whole pass at once, so the replay offsets every droplet by
its own release time). Scene units are metres.

The drop-size spectrum is illustrative, not a measured one, and the video
says so on screen. The wake is the repaired one of chapter 24d.

usage: xvfb-run -a python launch_files/chap24/record_chap24_video.py out.mp4
"""
import os, sys, subprocess
from pathlib import Path
sys.path.insert(0, os.fspath(Path(__file__).resolve().parents[2]))
import numpy as np, warnings; warnings.filterwarnings('ignore')
import pyqtgraph as pg
import pyqtgraph.opengl as gl
from pyqtgraph.Qt.QtGui import QImage
from PIL import Image, ImageDraw, ImageFont
from stl import mesh as stl_mesh
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from water_release.spray_boom import spray
from water_release.cloud_model import KNOT
from water_release import physics_config as PC
from viewers.city_world_viewer import transform_from, R_NED_TO_ENU
from tools.rotations import euler_to_rotation

out = sys.argv[1]
W, H, FPS = 1600, 900, 25
U_KN, HEIGHT, WIND = 120.0, 4.0, 2.5
SPAN, SWATH, N_PASS, PASS_LEN, EMPTY = 14.0, 12.0, 4, 600.0, 3000.0
U = U_KN * KNOT
REC = 2                                   # record every 2 steps of 0.02 s
ROOT = Path(__file__).resolve().parents[2]

print('simulating %d passes...' % N_PASS, flush=True)
passes = []
for i in range(N_PASS):
    y0 = ((N_PASS - 1) / 2 - i) * SWATH               # start upwind, work downwind
    r = spray(U=U, height_m=HEIGHT, span_m=SPAN, wind=(0.0, -WIND), RH=0.5, pass_length_m=PASS_LEN,
              n_drops=80000, wake=PC.make_wake(SPAN, EMPTY, U, wind=(0.0, -WIND)), impact_interp=PC.IMPACT_INTERP, seed=10 + i, record=REC, y_offset=y0, record_points=16000)
    fr = r['frames']
    idx = fr[0]['index']
    r['P'] = np.stack([f['pos'] for f in fr]); r['R'] = np.stack([f['r'] for f in fr]); r['A'] = np.stack([f['alive'] for f in fr])
    r['t_rel'] = r['t_release'][idx]                                  # when the boom let each drop go
    r['tau0'] = fr[0]['t']; r['dtau'] = fr[1]['t'] - fr[0]['t']
    r['y0'] = y0; r['frames'] = None
    passes.append(r)
    print('  pass %d at y %+.0f m: %.0f %% reaches the ground' % (i + 1, y0, 100 * r['on_ground']), flush=True)

# ---- deposition grids (L/ha), one per pass, on a common field grid
DX = 2.0
X0, X1, Y0, Y1 = -40.0, PASS_LEN + 60.0, -85.0, 55.0
nx, ny = int((X1 - X0) / DX), int((Y1 - Y0) / DX)
grids = []
for r in passes:
    g = np.zeros((ny, nx))
    xi = ((r['x'] - X0) / DX).astype(int); yi = ((r['y'] - Y0) / DX).astype(int)
    ok = (xi >= 0) & (xi < nx) & (yi >= 0) & (yi < ny)
    np.add.at(g, (yi[ok], xi[ok]), r['w'][ok] * 1e3 / (DX * DX / 1e4))
    grids.append(g)
LEV = [2, 5, 10, 15, 20, 30]
cmap = plt.get_cmap('YlGnBu')
LVCOL = [tuple(int(255 * v) for v in cmap(0.30 + 0.13 * i)[:3]) for i in range(len(LEV))]

app = pg.QtWidgets.QApplication([])
view = gl.GLViewWidget(); view.resize(W, H); view.setBackgroundColor((168, 200, 226)); view.opts['fov'] = 50
# surroundings, then the field with crop rows
far = gl.GLMeshItem(vertexes=np.array([[[-3000, -3000, -0.2], [4000, -3000, -0.2], [4000, 3000, -0.2]],
                                       [[-3000, -3000, -0.2], [4000, 3000, -0.2], [-3000, 3000, -0.2]]]),
                    color=(0.40, 0.47, 0.27, 1.0), smooth=False, glOptions='opaque')
view.addItem(far)
FX0, FX1, FY0, FY1 = -120.0, PASS_LEN + 160.0, -150.0, 110.0
rng = np.random.default_rng(3)
rows_y = np.arange(int(FY1 - FY0))
stripe = 0.5 + 0.5 * np.sin(2 * np.pi * rows_y / 3.0)                 # a crop row every 3 m
tex = np.zeros((int(FX1 - FX0), len(rows_y), 4), np.uint8)
base = np.array([98, 138, 62]); dark = np.array([70, 108, 46])
col = dark[None, :] + (base - dark)[None, :] * stripe[:, None]
tex[:, :, :3] = np.clip(col[None, :, :] + rng.normal(0, 2, (tex.shape[0], 1, 1)), 0, 255)
tex[:, :, 3] = 255
field_item = gl.GLImageItem(tex); field_item.translate(FX0, FY0, 0.0); field_item.setGLOptions('opaque'); view.addItem(field_item)
dep_item = gl.GLImageItem(np.zeros((2, 2, 4), np.uint8)); dep_item.setGLOptions('translucent'); view.addItem(dep_item)
# wind arrow on the upwind headland
arrow = np.array([[-70, 40, 0.5], [-70, -30, 0.5], [-78, -18, 0.5], [-70, -30, 0.5], [-62, -18, 0.5]])
view.addItem(gl.GLLinePlotItem(pos=arrow, color=(1, 1, 1, 0.9), width=3))
view.addItem(gl.GLTextItem(pos=(-74, 46, 1), text='wind %.1f m/s' % WIND, color=(255, 255, 255, 230)))

pts = stl_mesh.Mesh.from_file(os.fspath(ROOT / 'viewers' / 'aircraft1.stl')).points.reshape(-1, 3)
body = 3.5 * pts @ (np.diag([-1, -1, 1]) @ R_NED_TO_ENU.T).T          # 14 m span
faces = np.arange(len(body)).reshape(-1, 3)
tri = body[faces]; nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
kf = 0.55 + 0.45 * np.abs(nrm @ np.array([0.3, 0.2, -0.93]))
fc = np.column_stack((np.clip(np.outer(kf, (0.98, 0.80, 0.10)), 0, 1), np.ones(len(faces))))
plane = gl.GLMeshItem(meshdata=gl.MeshData(vertexes=body, faces=faces, faceColors=fc), smooth=False, glOptions='opaque')
view.addItem(plane)
Rb = R_NED_TO_ENU @ euler_to_rotation(0.0, 0.0, np.pi / 2)
boom = gl.GLLinePlotItem(pos=np.zeros((2, 3)), color=(0.95, 0.95, 0.95, 1), width=3); view.addItem(boom)
drops_item = gl.GLScatterPlotItem(pos=np.zeros((1, 3)), size=0.3, color=(1, 1, 1, 0), pxMode=False)
drops_item.setGLOptions('translucent'); view.addItem(drops_item)
view.show()
F = lambda s_, b=False: ImageFont.truetype('DejaVuSans-Bold.ttf' if b else 'DejaVuSans.ttf', s_)
ff = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}',
                       '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '27', '-preset', 'slow',
                       '-movflags', '+faststart', out], stdin=subprocess.PIPE)


def grab():
    im = view.grabFramebuffer().convertToFormat(QImage.Format_RGB888)
    a = np.frombuffer(im.constBits().asstring(im.sizeInBytes()), np.uint8).reshape(im.height(), im.bytesPerLine())
    return Image.fromarray(a[:, :im.width() * 3].reshape(im.height(), im.width(), 3).copy()).resize((W, H))


def show_field(done, cur, x_front):
    """deposition of the finished passes plus the current one up to x_front"""
    tot = sum(grids[j] for j in range(done)) if done else np.zeros((ny, nx))
    if cur is not None:
        g = grids[cur].copy()
        k = int(np.clip((x_front - X0) / DX, 0, nx))
        g[:, k:] = 0.0
        tot = tot + g
    rgba = np.zeros((ny, nx, 4), np.uint8)
    for i, lv in enumerate(LEV):
        rgba[tot >= lv] = (*LVCOL[i], 200)
    dep_item.setData(np.ascontiguousarray(rgba.transpose(1, 0, 2)))
    dep_item.resetTransform(); dep_item.scale(DX, DX, 1); dep_item.translate(X0, Y0, 0.15)
    return tot


def hud(img, title, sub, pass_i, extra=None):
    im = Image.new('RGBA', (W, H), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    d.rounded_rectangle((14, 12, 900, 104), radius=10, fill=(8, 18, 10, 190))
    d.text((28, 19), 'CHAPTER 24 · SPRAYING A FIELD', fill='white', font=F(21, True))
    d.text((28, 50), f'{U_KN:.0f} kn · boom {HEIGHT:.0f} m above the crop · {SPAN:.0f} m boom, {SWATH:.0f} m between passes · '
           f'{WIND:.1f} m/s crosswind · real time', fill=(212, 230, 214), font=F(13))
    d.text((28, 74), 'drop sizes here are illustrative, not a measured spectrum; the field tests of chapter 24 use measured ones',
           fill=(255, 170, 150), font=F(12, True))
    d.rounded_rectangle((14, H - 92, 900, H - 14), radius=10, fill=(8, 18, 10, 195))
    d.text((28, H - 84), title, fill='white', font=F(20, True))
    d.text((28, H - 52), sub, fill=(212, 230, 214), font=F(15))
    d.text((760, H - 84), f'pass {pass_i}/{N_PASS}', fill=(255, 235, 150), font=F(16, True))
    x0, y0 = W - 250, 12
    d.rounded_rectangle((x0, y0, W - 14, y0 + 200), radius=10, fill=(8, 18, 10, 190))
    d.text((x0 + 14, y0 + 8), 'on the crop (L/ha)', fill='white', font=F(13, True))
    for i, lv in enumerate(LEV):
        yy = y0 + 34 + 26 * i
        d.rectangle((x0 + 16, yy, x0 + 44, yy + 18), fill=LVCOL[i])
        d.text((x0 + 54, yy), f'at least {lv}', fill=(226, 232, 230), font=F(13))
    if extra is not None:
        im.alpha_composite(extra, (W - extra.width - 14, H - extra.height - 14))
    return Image.alpha_composite(img.convert('RGBA'), im).convert('RGB')


CAPTIONS = [('the boom releases about 1.8 litres a second', 'forty nozzles; each drop leaves at the jet speed and is caught by the airflow'),
            ('the crosswind sorts the drops by size', 'heavy drops fall under the boom, fine ones ride the wind off the swath'),
            ('each pass overlaps the last', 'the swath lands downwind of the boom, so the lanes have to be planned for the wind'),
            ('the field fills in', 'what never lands has evaporated or is still drifting')]


def camera(pi, xp, y0, t):
    if pi == 0:      # chase, behind and above
        return np.array([xp - 6, y0, HEIGHT, 46.0, 14.0, 180.0])
    if pi == 1:      # from the downwind side, low, looking back up the wind
        return np.array([xp - 18, y0 - 6, 2.0, 70.0, 7.0, 262.0])
    if pi == 2:      # high three-quarter
        return np.array([xp - 30, y0 - 8, 0.0, 125.0, 28.0, 215.0])
    return np.array([min(xp, PASS_LEN * 0.55) - 20, -14.0, 0.0, 330.0 + 12 * t, min(38.0 + 5.0 * t, 80.0), 250.0])


cam = None
frame_no = 0
for pi, r in enumerate(passes):
    y0 = r['y0']
    T_pass = PASS_LEN / U
    t = -1.2 if pi else -2.0                           # the aircraft runs in before the boom opens
    K = len(r['P'])
    cam = None if pi < 3 else cam                       # cut between the first shots
    while t < T_pass + 2.6:
        xp = U * t
        plane.setTransform(transform_from(Rb, np.array([xp, y0, HEIGHT + 0.6])))
        boom.setData(pos=np.array([[xp - 1.0, y0 - SPAN / 2, HEIGHT], [xp - 1.0, y0 + SPAN / 2, HEIGHT]]))
        # every drop is shown at its own time since the boom released it
        tau = t - r['t_rel']
        k = np.round((tau - r['tau0']) / r['dtau']).astype(int)
        vis = (tau > 0) & (k < K)
        kk = np.clip(k, 0, K - 1)
        cols = np.arange(len(tau))
        vis &= r['A'][kk, cols]
        if vis.any():
            p = r['P'][kk[vis], cols[vis]]
            rad = r['R'][kk[vis], cols[vis]]
            c = np.clip(rad / 2.5e-4, 0, 1)
            colr = np.column_stack((0.80 + 0.2 * (1 - c), 0.90 + 0.1 * (1 - c), np.ones(len(p)), 0.35 + 0.45 * c))
            drops_item.setData(pos=p, color=colr, size=np.clip(rad * 1500, 0.07, 0.30))
        else:
            drops_item.setData(color=(0, 0, 0, 0))
        show_field(pi, pi, xp - U * 1.3)
        tgt = camera(pi, np.clip(xp, -60, PASS_LEN + 80), y0, max(t - 1.0, 0.0))
        cam = tgt.copy() if cam is None else cam + 0.10 * (tgt - cam)
        view.opts['center'] = pg.Vector(*cam[:3]); view.opts['distance'] = cam[3]
        view.opts['elevation'] = cam[4]; view.opts['azimuth'] = cam[5]
        app.processEvents()
        ff.stdin.write(hud(grab(), *CAPTIONS[pi], pi + 1).tobytes()); frame_no += 1
        t += 1.0 / FPS                                  # real time

# ---- the finished field from above, with the cross-field profile
tot = show_field(N_PASS, None, 0)
drops_item.setData(color=(0, 0, 0, 0)); plane.setVisible(False); boom.setVisible(False)
mid = tot[:, int((100 - X0) / DX):int((PASS_LEN - 100 - X0) / DX)].mean(axis=1)
yy = Y0 + (np.arange(ny) + 0.5) * DX
landed = np.mean([p_['on_ground'] for p_ in passes])
fig, ax = plt.subplots(figsize=(6.4, 3.0), facecolor=(0.04, 0.08, 0.05))
ax.set_facecolor((0.04, 0.08, 0.05)); ax.tick_params(colors='w'); [s_.set_color('w') for s_ in ax.spines.values()]
ax.fill_between(yy, 0, mid, color=(0.35, 0.72, 0.80), alpha=.7)
for r in passes:
    ax.axvspan(r['y0'] - SPAN / 2, r['y0'] + SPAN / 2, ymin=0.94, ymax=1.0, color=(0.98, 0.80, 0.10))
ax.set_xlabel('across the field (m); wind blows towards the left', color='w', fontsize=9)
ax.set_ylabel('L/ha', color='w'); ax.set_xlim(-80, 50)
ax.set_title('what landed (yellow: where the boom flew)', color='w', fontsize=10)
fig.tight_layout(); fig.savefig('/tmp/_c24.png', dpi=100, facecolor=fig.get_facecolor()); plt.close(fig)
chart = Image.open('/tmp/_c24.png').convert('RGBA')
for i in range(int(7 * FPS)):
    tgt = np.array([PASS_LEN / 2, -30.0, 0.0, 560.0, 86.0, 270.0])
    cam = cam + 0.06 * (tgt - cam)
    view.opts['center'] = pg.Vector(*cam[:3]); view.opts['distance'] = cam[3]
    view.opts['elevation'] = cam[4]; view.opts['azimuth'] = cam[5]
    app.processEvents()
    ff.stdin.write(hud(grab(), 'the treated field', f'{100 * landed:.0f} % of what was sprayed reached the ground; '
                       'the pattern sits downwind of the flight lanes', N_PASS, chart).tobytes()); frame_no += 1
ff.stdin.close(); ff.wait(); print('frames', frame_no)

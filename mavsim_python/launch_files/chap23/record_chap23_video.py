"""Record the chapter 23 video: a load becoming a cloud, and the cloud becoming a pattern.

The simulation flies the whole 4 s release at once; the replay shows every
part of the load at its own time since it left the aircraft, so nothing
appears ahead of the aeroplane.

usage: xvfb-run -a python launch_files/chap23/record_chap23_video.py out.mp4
"""
import os, sys, subprocess
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, os.fspath(ROOT))
import numpy as np, warnings; warnings.filterwarnings('ignore')
import pyqtgraph as pg
import pyqtgraph.opengl as gl
from pyqtgraph.Qt.QtGui import QImage
from PIL import Image, ImageDraw, ImageFont
from stl import mesh as stl_mesh
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from water_release.cloud_model import run, coverage_grid, line_lengths, Wake, GAL, FT, KNOT, MODES
from viewers.city_world_viewer import transform_from, R_NED_TO_ENU
from tools.rotations import euler_to_rotation

out = sys.argv[1]
W, H, FPS = 1600, 900, 25
# the drop in the picture: gum-study drop 102 conditions, a CDF S-2T
V_GAL, Q_GPS, U_KN, H_FT, WIND_MPH = 1209.0, 301.0, 128.0, 109.0, 7.0
SPAN, EMPTY = 22.12, 8500.0
U = U_KN * KNOT
wake = Wake(SPAN, EMPTY + V_GAL * GAL * 1000.0, U)
print('simulating...', flush=True)
res = run(V_GAL * GAL, Q_GPS * GAL, U, H_FT * FT, wind=(0.0, -WIND_MPH * 0.44704),
          n_drops=90000, mass='load', wake=wake, history=True, record=2, record_points=14000)
frames = res['frames']
R_LOAD = (3 * V_GAL * GAL / (4 * np.pi)) ** (1 / 3) / FT      # whole-load sphere radius, ft
hist = res['history']
mass_f = [f for f in frames if f['phase'] == 'mass']
drop_f = [f for f in frames if f['phase'] == 'drops']
print('frames', len(mass_f), len(drop_f), 'recovered %.2f' % res['recovered'], flush=True)
T_REL = res['release_s']; NS = res['n_slices']
idx = drop_f[0]['index']
P = np.stack([f['pos'] for f in drop_f]); RR = np.stack([f['r'] for f in drop_f]); AL = np.stack([f['alive'] for f in drop_f])
t_rel = (idx // res['per_slice'] + 0.5) * T_REL / NS          # when each drop's part of the load left the tank
TAU0 = drop_f[0]['t']; DTAU = drop_f[1]['t'] - drop_f[0]['t']; KF = len(drop_f)
slice_t = (np.arange(NS) + 0.5) * T_REL / NS
mass_path = np.array([f['mass_pos'] for f in mass_f]); mass_tt = np.array([f['t'] for f in mass_f])
xs, ys, cov = coverage_grid(res, 10.0, 10.0)
LEV = [0.5, 1, 2, 3, 4, 6, 8, 10]
ll = line_lengths(res, LEV, 5.0, 5.0)
cmap = plt.get_cmap('turbo')
LVCOL = [tuple(int(255 * v) for v in cmap(0.12 + 0.11 * i)[:3]) for i in range(8)]

app = pg.QtWidgets.QApplication([])
view = gl.GLViewWidget(); view.resize(W, H); view.setBackgroundColor((150, 178, 205)); view.opts['fov'] = 50
M = 1 / FT                                           # metres -> feet for drawing
G_L, G_W = 2010.0, 225.0
ground = gl.GLMeshItem(vertexes=np.array([[[-600, -1200, 0], [2600, -1200, 0], [2600, 1200, 0]],
                                          [[-600, -1200, 0], [2600, 1200, 0], [-600, 1200, 0]]]),
                       color=(0.52, 0.56, 0.36, 1.0), smooth=False, glOptions='opaque')
view.addItem(ground)
grid = gl.GLGridItem(); grid.setSize(3200, 2400); grid.setSpacing(100, 100); grid.translate(1000, 0, 0.3)
grid.setColor((40, 55, 30, 70)); view.addItem(grid)
# the cup grid of the drop test
gx0 = float(np.average(res['x'] / FT, weights=res['w'])) - G_L / 2
rect = np.array([[gx0, -G_W / 2, 1], [gx0 + G_L, -G_W / 2, 1], [gx0 + G_L, G_W / 2, 1], [gx0, G_W / 2, 1], [gx0, -G_W / 2, 1]])
view.addItem(gl.GLLinePlotItem(pos=rect, color=(1, 1, 1, 0.75), width=2))
view.addItem(gl.GLTextItem(pos=(gx0 + 40, G_W / 2 + 25, 2), text='cup grid, 2010 x 225 ft', color=(255, 255, 255, 220)))
# the ground pattern, revealed as it lands
img_item = gl.GLImageItem(np.zeros((2, 2, 4), np.uint8)); img_item.setGLOptions('translucent'); view.addItem(img_item)
rgba = np.zeros(cov.shape + (4,), np.uint8)
for i, lv in enumerate(LEV):
    rgba[cov >= lv] = (*LVCOL[i], 240)
rgba_t = np.ascontiguousarray(rgba.transpose(1, 0, 2))


def show_pattern(frac):
    k = int(np.clip(frac, 0, 1) * rgba_t.shape[0])
    a = rgba_t.copy(); a[k:, :, 3] = 0
    img_item.setData(a)
    img_item.resetTransform(); img_item.scale(10.0, 10.0, 1); img_item.translate(xs.min(), ys.min(), 0.6)


pts = stl_mesh.Mesh.from_file(os.fspath(ROOT / 'viewers' / 'aircraft1.stl')).points.reshape(-1, 3)
body = 9.0 * pts @ (np.diag([-1, -1, 1]) @ R_NED_TO_ENU.T).T
faces = np.arange(len(body)).reshape(-1, 3)
tri = body[faces]; nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
kf = 0.55 + 0.45 * np.abs(nrm @ np.array([0.3, 0.2, -0.93]))
fc = np.column_stack((np.clip(np.outer(kf, (0.90, 0.35, 0.20)), 0, 1), np.ones(len(faces))))
plane = gl.GLMeshItem(meshdata=gl.MeshData(vertexes=body, faces=faces, faceColors=fc), smooth=False, glOptions='opaque')
view.addItem(plane)
Rb = R_NED_TO_ENU @ euler_to_rotation(0.0, 0.0, np.pi / 2)
sheet = gl.GLScatterPlotItem(pos=np.zeros((1, 3)), size=5.0, color=(0.3, 0.62, 1.0, 0), pxMode=False)
sheet.setGLOptions('translucent'); view.addItem(sheet)
drops_item = gl.GLScatterPlotItem(pos=np.zeros((1, 3)), size=3.0, color=(0.8, 0.9, 1, 0), pxMode=False)
drops_item.setGLOptions('translucent'); view.addItem(drops_item)
# the wake vortex pair, drawn as two lines trailing the wing tips
vort = [gl.GLLinePlotItem(pos=np.zeros((2, 3)), color=(1, 1, 1, 0.35), width=3) for _ in range(2)]
for v_ in vort:
    v_.setGLOptions('translucent'); view.addItem(v_)
view.show()
F = lambda s_, b=False: ImageFont.truetype('DejaVuSans-Bold.ttf' if b else 'DejaVuSans.ttf', s_)
ff = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}',
                       '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '25',
                       '-movflags', '+faststart', out], stdin=subprocess.PIPE)


def grab():
    im = view.grabFramebuffer().convertToFormat(QImage.Format_RGB888)
    a = np.frombuffer(im.constBits().asstring(im.sizeInBytes()), np.uint8).reshape(im.height(), im.bytesPerLine())
    return Image.fromarray(a[:, :im.width() * 3].reshape(im.height(), im.width(), 3).copy()).resize((W, H))


STAGES = [(0.0, 'the load pours out for %.0f seconds' % T_REL, 'flow %.0f gal/s, %.0f gal, %.0f kn, %.0f ft' % (Q_GPS, V_GAL, U_KN, H_FT)),
          (0.25, 'drag flattens the liquid', 'it widens about tenfold before it breaks (Honeywell 1973)'),
          (hist['breakup_s'], 'it breaks, part by part', 'Bond-number clock t* = 65 B^-1/4 (Simpkins & Bales 1972): %.2f s after leaving the tank' % hist['breakup_s']),
          (hist['breakup_s'] + 1.2, 'drops, from 0.1 to 2 mm', 'sizes measured by Legendre (2024): ligament, bag rim, bag film'),
          (T_REL + 1.5, 'they fall, drift and evaporate', 'Clift-Gauvin drag, wet-bulb evaporation, wing-tip vortices'),
          (12.0, 'the pattern forms', 'coverage in gallons per 100 square feet')]


def hud(img, t, landed_frac):
    im = Image.new('RGBA', (W, H), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    d.rounded_rectangle((14, 12, 980, 126), radius=10, fill=(8, 14, 22, 195))
    d.text((28, 20), 'CHAPTER 23 - PREDICTING THE CLOUD', fill='white', font=F(21, True))
    d.text((28, 52), 'A CDF S-2T drops %.0f gal of water at %.0f gal/s, %.0f kn, %.0f ft, %.0f mph crosswind'
           % (V_GAL, Q_GPS, U_KN, H_FT, WIND_MPH), fill=(214, 224, 234), font=F(14))
    d.text((28, 74), 'every constant from published physics; nothing fitted to drop tests', fill=(255, 226, 140), font=F(13, True))
    d.text((28, 98), 't = %5.2f s' % t, fill=(190, 205, 220), font=F(14))
    d.text((300, 98), 'drops drawn far larger than life, so they can be seen', fill=(150, 168, 185), font=F(12))
    stage = [s for s in STAGES if t >= s[0]][-1]
    d.rounded_rectangle((14, H - 112, 1120, H - 14), radius=10, fill=(8, 14, 22, 200))
    d.text((28, H - 102), stage[1], fill='white', font=F(20, True))
    d.text((28, H - 70), stage[2], fill=(214, 224, 234), font=F(15))
    d.text((28, H - 42), 'landed so far: %3.0f %% of the load   (model total %.0f %%, evaporated %.0f %%)'
           % (100 * landed_frac * res['recovered'], 100 * res['recovered'], 100 * hist['evaporated_fraction']),
           fill=(160, 220, 255), font=F(14))
    x0, y0 = W - 300, 12
    d.rounded_rectangle((x0, y0, W - 14, y0 + 250), radius=10, fill=(8, 14, 22, 195))
    d.text((x0 + 14, y0 + 8), 'coverage (gal/100 sq ft)', fill='white', font=F(13, True))
    for i, lv in enumerate(LEV):
        yy = y0 + 32 + 26 * i
        d.rectangle((x0 + 16, yy, x0 + 44, yy + 18), fill=LVCOL[i])
        d.text((x0 + 54, yy), 'at least %g   line %4.0f ft' % (lv, ll[lv]), fill=(226, 232, 238), font=F(12))
    return Image.alpha_composite(img.convert('RGBA'), im).convert('RGB')


def plane_pos(t):
    return np.array([U * t * M, 0.0, H_FT])


cam = None
t_end = 20.0
frame_no = 0
t = 0.0
TB = hist['breakup_s']
cols = np.arange(len(idx))
while t < t_end + 0.01:
    # slow through release and breakup, then faster
    rate = 0.2 if t < TB + 1.5 else (0.6 if t < T_REL + 2.0 else 1.6)
    plane.setTransform(transform_from(Rb, plane_pos(t)))
    for s_, v_ in zip((+1, -1), vort):
        xs_v = np.linspace(max(0.0, t - 6) * U * M, t * U * M, 40)
        age = t - xs_v / (U * M)
        zz = np.maximum(H_FT - wake.w0 * M * age, wake.bp / 2 * M)
        v_.setData(pos=np.column_stack((xs_v, np.full_like(xs_v, s_ * wake.bp / 2 * M), zz)), color=(1, 1, 1, 0.30))
    # the liquid still intact: every part of the release at its own age
    tau_s = t - slice_t
    act = (tau_s >= 0) & (tau_s < TB)
    if act.any():
        ps = np.column_stack([np.interp(tau_s[act], mass_tt, mass_path[:, j]) for j in range(3)])
        ps[:, 0] += U * slice_t[act]
        size = 7.0 + 60.0 * (tau_s[act] / TB) ** 2
        sheet.setData(pos=ps * M, size=size, color=(0.28, 0.60, 1.0, 0.55))
    else:
        sheet.setData(color=(0, 0, 0, 0))
    # the drops, each at its own time since its part of the load left the tank
    tau = t - t_rel
    k = np.round((tau - TAU0) / DTAU).astype(int)
    vis = (k >= 0) & (k < KF)
    kk = np.clip(k, 0, KF - 1)
    vis &= AL[kk, cols]
    if vis.any():
        p = P[kk[vis], cols[vis]] * M
        rad = RR[kk[vis], cols[vis]]
        c = np.clip((rad - 1e-4) / 1.2e-3, 0, 1)
        col = np.column_stack((0.70 + 0.30 * c, 0.86 - 0.20 * c, np.ones(len(p)), 0.45 + 0.4 * c))
        drops_item.setData(pos=p, color=col, size=np.clip(rad * 2600, 0.8, 4.0))
    else:
        drops_item.setData(color=(0, 0, 0, 0))
    x_front = U * (t - TB - 3.0) * M
    landed = float(np.clip((x_front - xs.min()) / max(xs.max() - xs.min(), 1.0), 0, 1)) if t < t_end - 0.5 else 1.0
    show_pattern(landed)
    if t < TB + 1.5:
        tgt = np.array([plane_pos(t)[0] - 25, 0.0, 75.0, 210.0, 6.0, 248.0])
    elif t < 10:
        tgt = np.array([plane_pos(min(t, 7.0))[0] - 330, 0.0, 50.0, 820.0, 14.0, 252.0])
    else:
        tgt = np.array([gx0 + G_L / 2, 0.0, 0.0, 2500.0, 87.0, 270.0])
    rate_cam = 0.12 if t >= 10 else 0.05
    cam = tgt.copy() if cam is None else cam + rate_cam * (tgt - cam)
    view.opts['center'] = pg.Vector(*cam[:3]); view.opts['distance'] = cam[3]
    view.opts['elevation'] = cam[4]; view.opts['azimuth'] = cam[5]
    app.processEvents()
    ff.stdin.write(hud(grab(), t, landed).tobytes()); frame_no += 1
    t += rate / FPS            # rate = seconds of physics per second of video
last = hud(grab(), t_end, 1.0)
for _ in range(60):
    ff.stdin.write(last.tobytes()); frame_no += 1
ff.stdin.close(); ff.wait(); print('frames', frame_no)

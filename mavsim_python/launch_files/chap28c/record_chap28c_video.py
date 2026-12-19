"""Record the chapter 28c video: one field pass of the PZL M-18B with rotary
atomizers (Zhang et al. 2015, pass 2: 5 m, 180 km/h, into a 1.1 m/s wind)
simulated with the fixed spray model over the line of cards, then the cards'
readings against the model for that pass, and the result on all eight.

What is data: the cards' coverage, the flight settings, the wind speed. What
is assumed: drop sizes (median near 200 um), ten atomizers and their places,
the angle to the wind (7.5 degrees). What is invented: the scenery, and the
aircraft's shape is a schematic. The video says so on screen.

usage: xvfb-run -a python launch_files/chap28c/record_chap28c_video.py out.mp4
"""
import os, sys, json, subprocess
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, os.fspath(ROOT)); sys.path.insert(0, os.fspath(ROOT / 'tools'))
import numpy as np, warnings; warnings.filterwarnings('ignore')
import pyqtgraph as pg
import pyqtgraph.opengl as gl
from pyqtgraph.Qt.QtGui import QImage
from PIL import Image, ImageDraw, ImageFont
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from water_release import physics_config as PC
from water_release.spray_boom import spray, rosin_rammler
from viewers import farm_world as FW
from viewers.city_world_viewer import transform_from, R_NED_TO_ENU
from tools.rotations import euler_to_rotation
import test_rotary_patterns as TR

out = sys.argv[1]
SCR = Path(os.environ.get('TMPDIR', '/tmp'))
W, H, FPS = 1600, 900, 25
RES = json.load(open(ROOT / 'water_release' / 'chap28c_results.json'))
PID = 'M18B_2'; R = RES['passes'][PID]; P, _ = TR.load(); p = P[PID]
SPAN, MASS, U, HEIGHT, WIND, ANG = float(p['wingspan_m']), TR.MASS[p['aircraft']], float(p['speed_km_h']) / 3.6, float(p['flight_height_m']), float(p['weather_wind_m_s']), 7.5
PASS_LEN, T_END, XM = 360.0, 46.0, 180.0
ST = np.array(R['stations']); COV = np.array(R['coverage']); MOD = np.array(R['model']['primary|7.5|10']['coverage_at_stations'])
head, cross = WIND * np.cos(np.radians(ANG)), WIND * np.sin(np.radians(ANG))
print('simulating', flush=True)
r = spray(U=U, height_m=HEIGHT - 0.6, P_pa=1.0, deflection_deg=0.0, pass_length_m=PASS_LEN, wind=(-head, -cross), T_a=273.15 + float(p['weather_temp_C']), RH=float(p['weather_rh_pct']) / 100.0,
          wake=PC.make_model(SPAN, MASS, U, (-head, -cross))[0], solids=0.03, y_stop=-300.0, nozzle_y=TR.atomizers(SPAN, 10), span_m=0.78 * SPAN,
          spectrum=rosin_rammler(100e-6, 320e-6), flow_m3s=float(p['flow_L_min']) / 6e4, n_drops=90000, seed=3, record=2, record_points=14000, **PC.flight_kwargs())
fr = [f for f in r['frames'] if f['t'] <= T_END + 1]
idx = fr[0]['index']
Pp = np.stack([f['pos'] for f in fr]).astype(np.float32); Rr = np.stack([f['r'] for f in fr]).astype(np.float32); A = np.stack([f['alive'] for f in fr]); ft = np.array([f['t'] for f in fr])
Pp[:, :, 2] += 0.6                                             # the cards stand 0.6 m above the ground
t_rel = r['t_release'][idx]

app = pg.QtWidgets.QApplication([])
view = gl.GLViewWidget(); view.resize(W, H); view.setBackgroundColor((168, 200, 226)); view.opts['fov'] = 50
# an airfield lawn for the pass (the trial was flown over the grass of an airport); everything around it is invented
n_ = 200; tx = np.linspace(-150, PASS_LEN + 150, n_)
T = dict(x=tx, y=np.zeros(n_), on=np.ones(n_), dirn=np.full(n_, 90.0), width=130.0)
FW.add_sky(view, (XM, 0.0)); FW.add_ground(view, T, margin=1300.0, res=2.0)
cards = np.column_stack((np.full(len(ST), XM), -ST, np.full(len(ST), 0.6)))
view.addItem(gl.GLScatterPlotItem(pos=cards, size=1.1, color=(1, 1, 0.85, 1), pxMode=False))
poles = np.empty((2 * len(ST), 3)); poles[0::2] = cards * [1, 1, 0]; poles[1::2] = cards
view.addItem(gl.GLLinePlotItem(pos=poles, mode='lines', color=(0.9, 0.9, 0.85, 0.9), width=1.5))
view.addItem(gl.GLLinePlotItem(pos=np.array([[-60, 0, 0.3], [PASS_LEN + 60, 0, 0.3]]), color=(1, 1, 1, 0.6), width=1.5))
view.addItem(gl.GLTextItem(pos=(XM + 3, -ST[-1] - 4, 2.0), text='cards every 3 m', color=(255, 255, 255, 255)))
arrow = np.array([[PASS_LEN + 90, 0, 0.5], [PASS_LEN + 40, 0 - 50 * np.tan(np.radians(ANG)), 0.5]])
view.addItem(gl.GLLinePlotItem(pos=arrow, color=(1, 1, 1, 0.9), width=3)); view.addItem(gl.GLTextItem(pos=(PASS_LEN + 60, 8, 2), text=f'wind {WIND} m/s', color=(255, 255, 255, 230)))
bar_meas = gl.GLLinePlotItem(pos=np.zeros((2, 3)), mode='lines', color=(0.92, 0.92, 0.92, 1), width=7); view.addItem(bar_meas)
bar_mod = gl.GLLinePlotItem(pos=np.zeros((2, 3)), mode='lines', color=(0.30, 0.62, 1.0, 1), width=7); view.addItem(bar_mod)
plane, body = FW.aircraft_item('m18b'); view.addItem(plane)
shadow = gl.GLMeshItem(vertexes=np.zeros((1, 3, 3)), color=(0, 0, 0, 0.33), smooth=False, shader=None, glOptions='translucent'); view.addItem(shadow)
Rb = R_NED_TO_ENU @ euler_to_rotation(0.0, 0.0, np.pi / 2)
units = gl.GLScatterPlotItem(pos=np.zeros((1, 3)), size=0.45, color=(0.9, 0.9, 0.95, 1), pxMode=False); view.addItem(units)
drops = gl.GLScatterPlotItem(pos=np.zeros((1, 3)), size=0.3, color=(1, 1, 1, 0), pxMode=False); drops.setGLOptions('translucent'); view.addItem(drops)
view.show()
F = lambda s_, b=False: ImageFont.truetype('DejaVuSans-Bold.ttf' if b else 'DejaVuSans.ttf', s_)
PANEL = (8, 18, 10, 200); SOFT = (212, 230, 214)
ff = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
                       '-crf', '24', '-preset', 'slow', '-movflags', '+faststart', out], stdin=subprocess.PIPE)
cmap = plt.get_cmap('plasma')


def grab():
    im = view.grabFramebuffer().convertToFormat(QImage.Format_RGB888)
    a = np.frombuffer(im.constBits().asstring(im.sizeInBytes()), np.uint8).reshape(im.height(), im.bytesPerLine())
    return Image.fromarray(a[:, :im.width() * 3].reshape(im.height(), im.width(), 3).copy()).resize((W, H))


def show_drops(t, big=1.0, floor=0.10):
    """every recorded drop at its own time since its atomizer released it, coloured by its size"""
    tau = t - t_rel; K = len(ft)
    j = np.clip(np.searchsorted(ft, tau), 1, K - 1)
    a = np.clip((tau - ft[j - 1]) / (ft[j] - ft[j - 1]), 0, 1).astype(np.float32); cols = np.arange(len(tau))
    vis = (tau > ft[0]) & (tau < ft[-1]) & A[j, cols]
    if not vis.any():
        drops.setData(color=(0, 0, 0, 0)); return
    jv, cv, av = j[vis], cols[vis], a[vis][:, None]
    pos = Pp[jv - 1, cv] * (1 - av) + Pp[jv, cv] * av; rad = Rr[jv, cv]
    c = np.array(cmap(np.clip(1.0 - rad / 2.2e-4, 0.05, 0.95))); c[:, 3] = 0.75
    drops.setData(pos=pos, color=c, size=np.maximum(np.clip(rad * 1500, 0.08, 0.36) * big, floor))


def show_bars(frac):
    k = 2.2                                                    # metres of bar per % of coverage
    for item, v, dx in ((bar_meas, COV, -1.0), (bar_mod, MOD, 1.0)):
        seg = np.empty((2 * len(ST), 3)); seg[0::2] = np.column_stack((np.full(len(ST), XM + dx), -ST, np.full(len(ST), 0.7))); seg[1::2] = seg[0::2] + np.column_stack((np.zeros(len(ST)), np.zeros(len(ST)), k * v * frac + 0.01))
        item.setData(pos=seg)


def hud(img, title, sub, speed, extra=None, bars=False):
    im = Image.new('RGBA', (W, H), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    d.rounded_rectangle((14, 12, 960, 82), radius=10, fill=PANEL)
    d.text((28, 19), 'CHAPTER 28c · A FIELD PASS WITH ROTARY ATOMIZERS', fill='white', font=F(21, True))
    d.text((28, 52), 'PZL M-18B · 5 m above the ground · 180 km/h · into a 1.1 m/s wind · one of eight passes of Zhang et al. (2015)', fill=SOFT, font=F(13))
    d.rounded_rectangle((974, 12, 1144, 52), radius=10, fill=(150, 60, 20, 225) if speed != 1 else PANEL); d.text((988, 21), f'{speed}× faster' if speed != 1 else 'real time', fill='white', font=F(17, True))
    d.rounded_rectangle((14, H - 92, 1010, H - 14), radius=10, fill=PANEL); d.text((28, H - 84), title, fill='white', font=F(20, True)); d.text((28, H - 52), sub, fill=SOFT, font=F(15))
    x0, y0 = 14, 96
    d.rounded_rectangle((x0, y0, x0 + 330, y0 + (176 if bars else 124)), radius=10, fill=PANEL); d.text((x0 + 12, y0 + 6), 'drop size (assumed spectrum)', fill='white', font=F(12, True))
    for i, (um, lab) in enumerate(((60, 'fine: carried by the wind'), (200, 'median'), (400, 'coarse: falls fast'))):
        c = cmap(np.clip(1.0 - um * 0.5e-6 / 2.2e-4, 0.05, 0.95)); d.ellipse((x0 + 16, y0 + 32 + 28 * i, x0 + 32, y0 + 48 + 28 * i), fill=tuple(int(255 * v) for v in c[:3])); d.text((x0 + 44, y0 + 32 + 28 * i), f'{um} µm · {lab}', fill=SOFT, font=F(12))
    if bars:
        d.rectangle((x0 + 16, y0 + 122, x0 + 40, y0 + 134), fill=(235, 235, 235)); d.text((x0 + 50, y0 + 119), 'cards: coverage measured', fill=SOFT, font=F(12))
        d.rectangle((x0 + 16, y0 + 146, x0 + 40, y0 + 158), fill=(77, 158, 255)); d.text((x0 + 50, y0 + 143), 'model, centred on the cards', fill=SOFT, font=F(12))
    d.rounded_rectangle((W - 566, H - 76, W - 14, H - 14), radius=8, fill=PANEL)
    d.text((W - 554, H - 71), 'data: card readings, flight settings, wind speed', fill=SOFT, font=F(11))
    d.text((W - 554, H - 53), 'assumed: drop sizes, ten atomizers and their places, 7.5° to the wind', fill=SOFT, font=F(11))
    d.text((W - 554, H - 35), 'invented: the scenery · the aircraft is a schematic of its type', fill=SOFT, font=F(11))
    if extra is not None:
        im.alpha_composite(extra, (W - extra.width - 14, 96))
    return Image.alpha_composite(img.convert('RGBA'), im).convert('RGB')


def set_cam(c):
    view.opts['center'] = pg.Vector(*c[:3]); view.opts['distance'] = c[3]; view.opts['elevation'] = c[4]; view.opts['azimuth'] = c[5]


def card(lines, secs):
    im = Image.new('RGB', (W, H), (11, 18, 32)); d = ImageDraw.Draw(im)
    for txt, size, col, y in lines:
        d.text((W / 2, y), txt, fill=col, font=F(size, size >= 30), anchor='mm')
    for _ in range(int(secs * FPS)): ff.stdin.write(im.tobytes())


card([('A spray model meets a field trial it was never set up for', 38, 'white', 300), ('Eight passes with rotary atomizers over a line of cards (Zhang et al. 2015)', 22, SOFT, 375),
      ('The cards are real. The paper gives no drop sizes and no atomizer positions: both are assumed here.', 18, SOFT, 440), ('The marks were fixed before any run.', 16, (150, 165, 190), 490)], 5.0)
T_pass = PASS_LEN / U; cam = None; t = -1.5; show_bars(0.0); uy = TR.atomizers(SPAN, 10)
while t < T_END:
    xp = U * t; pos = np.array([xp, 0.0, HEIGHT + 0.9])
    plane.setTransform(transform_from(Rb, pos)); tri = body @ Rb.T + pos; tri[:, :, 2] = 0.5; shadow.setMeshData(vertexes=tri)
    units.setData(pos=np.column_stack((np.full(10, xp - 1.6), uy, np.full(10, HEIGHT + 0.15))))
    passing = t < T_pass + 1.0
    show_drops(t, floor=0.10 if passing else min(0.55, 0.10 + 0.05 * (t - T_pass - 1.0)))
    if t < 1.6:
        tgt = np.array([xp - 5, 0.0, HEIGHT, 30.0, 9.0, 205.0]); title, sub, speed = 'ten spinning atomizers under the wing', 'each throws a cloud of drops; the fine ones (yellow) hang in the air, the coarse ones (purple) fall', 1
    elif passing:
        tgt = np.array([np.clip(xp, -40, PASS_LEN) - 20, -6.0, 3.0, 85.0, 10.0, 232.0]); title, sub, speed = 'the pass over the card line', 'flown into the wind, 5 m up; the wing-tip vortices roll the outer spray outwards', 1
    else:
        s = (t - T_pass - 1.0) / (T_END - T_pass - 1.0)
        tgt = np.array([XM + 5, -12.0, 2.0, 150.0 - 25 * s, 12.0 + 8 * s, 300.0 - 28 * s]); title, sub, speed = 'the spray settles on the cards', 'half a minute later the fine drops are still drifting: this is where model and cards part', 5
    cam = tgt.copy() if cam is None else cam + (0.12 if passing else 0.05) * (tgt - cam)
    set_cam(cam); app.processEvents(); ff.stdin.write(hud(grab(), title, sub, speed).tobytes())
    t += (1.0 if passing else 5.0) / FPS
plane.setVisible(False); shadow.setVisible(False); units.setVisible(False)
fig, ax = plt.subplots(figsize=(6.4, 3.9), facecolor=(0.04, 0.08, 0.05)); ax.set_facecolor((0.04, 0.08, 0.05)); ax.tick_params(colors='w'); [s_.set_color('w') for s_ in ax.spines.values()]
ids = list(RES['passes']); xs = np.arange(len(ids))
ax.bar(xs - 0.2, [RES['passes'][i]['measured']['w80_m'] for i in ids], 0.4, color='0.85', label='cards'); ax.bar(xs + 0.2, [RES['passes'][i]['model']['primary|7.5|10']['w80_m'] for i in ids], 0.4, color=(0.30, 0.62, 1.0), label='model')
ax.set_xticks(xs); ax.set_xticklabels([i.replace('M18B_', 'M-18B ').replace('T510G_', 'Thrush ') for i in ids], rotation=30, fontsize=8, color='w'); ax.set_ylabel('width holding 80 % of the coverage (m)', color='w', fontsize=9)
ax.legend(fontsize=8, facecolor=(0.1, 0.15, 0.1), labelcolor='w'); ax.set_title('all eight passes: the model is 1.5 to 5.5 times too wide', color='w', fontsize=10)
fig.tight_layout(); fig.savefig(SCR / '_c28c.png', dpi=100, facecolor=fig.get_facecolor()); plt.close(fig); chart = Image.open(SCR / '_c28c.png').convert('RGBA')
n_grow, n_hold = int(5 * FPS), int(9 * FPS)
for i in range(n_grow + n_hold):
    show_bars(min(1.0, i / n_grow)); show_drops(T_END - 0.5, big=1.0, floor=0.5)
    tgt = np.array([XM, -8.0, 4.0, 95.0, 14.0, 180.0 + 0.0]) if i < n_grow + 2 * FPS else np.array([XM, -8.0, 4.0, 110.0, 20.0, 196.0])
    cam = cam + 0.06 * (tgt - cam); set_cam(cam); app.processEvents(); hold = i >= n_grow + 2 * FPS
    ff.stdin.write(hud(grab(), 'what the cards read, against the model' if not hold else 'the middle is right; the model adds a tail of fine spray the cards do not show',
                       'white bars: coverage on each card.  blue: the model for this pass' if not hold else
                       '4 of 5 marks met; width fails on all 8 passes. Was the real spray coarser, or did the cards miss the finest drops?',
                       1, chart if hold else None, bars=True).tobytes())
ff.stdin.close(); ff.wait()

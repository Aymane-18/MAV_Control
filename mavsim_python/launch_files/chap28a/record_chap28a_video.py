"""Chapter 28a video: three real spray flights replayed in the 3D world from their recorders.

    usage: xvfb-run -a python launch_files/chap28a/record_chap28a_video.py out.mp4
"""
import os, subprocess, sys
from pathlib import Path
sys.path.insert(0, os.fspath(Path(__file__).resolve().parents[2]))
import numpy as np
import pyqtgraph as pg
from pyqtgraph.Qt.QtGui import QImage
from PIL import Image, ImageDraw, ImageFont
from viewers.spray_replay_viewer import SprayReplayViewer, load_track, AIRCRAFT

out = sys.argv[1]
W, H, FPS, SPEED, SEG_S = 1600, 900, 25, 8.0, 26.0
F = lambda s_, b=False: ImageFont.truetype('DejaVuSans-Bold.ttf' if b else 'DejaVuSans.ttf', s_)
PANEL = (8, 18, 10, 195); SOFT = (212, 230, 214)
app = pg.QtWidgets.QApplication([])
ff = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-', '-c:v', 'libx264',
                       '-pix_fmt', 'yuv420p', '-crf', '24', '-preset', 'slow', '-movflags', '+faststart', out], stdin=subprocess.PIPE)


def grab(view):
    im = view.grabFramebuffer().convertToFormat(QImage.Format_RGB888)
    a = np.frombuffer(im.constBits().asstring(im.sizeInBytes()), np.uint8).reshape(im.height(), im.bytesPerLine())
    return Image.fromarray(a[:, :im.width() * 3].reshape(im.height(), im.width(), 3).copy()).resize((W, H))


def strip_chart(d, box, x, y, lo, hi, col, title, on=None, y2=None):
    x0, y0, x1, y1 = box
    d.rounded_rectangle(box, radius=8, fill=PANEL); d.text((x0 + 10, y0 + 5), title, fill=SOFT, font=F(12))
    px = lambda v: x0 + 10 + (v + 120) / 120 * (x1 - x0 - 20); py = lambda v: y1 - 8 - (np.clip(v, lo, hi) - lo) / max(hi - lo, 1e-6) * (y1 - y0 - 34)
    if on is not None:
        for k in range(len(x) - 1):
            if on[k] == 1 and on[k + 1] == 1: d.rectangle((px(x[k]), y0 + 24, px(x[k + 1]), y1 - 6), fill=(60, 150, 80, 150))
    for yy, c in ((y2, (150, 160, 170)), (y, col)):
        if yy is not None and len(x) > 1: d.line([(px(a), py(b)) for a, b in zip(x, yy)], fill=c, width=2)


def card(lines, secs, bg=(11, 18, 32)):
    im = Image.new('RGB', (W, H), bg); d = ImageDraw.Draw(im)
    for txt, size, col, y in lines:
        d.text((W / 2, y), txt, fill=col, font=F(size, size >= 30), anchor='mm')
    for _ in range(int(secs * FPS)): ff.stdin.write(im.tobytes())


def best_start(T, span):
    best = (-1, 0.0)
    for t0 in np.arange(T['t'][0], T['t'][-1] - span, 10.0):
        m = (T['t'] >= t0) & (T['t'] <= t0 + span)
        if m.sum() < 10 or T['block'][m][0] != T['block'][m][-1] or (np.diff(T['t'][m]) > 2).any(): continue
        sc = np.sum(np.diff(T['t'][m]) * (T['on'][m][1:] == 1))
        if sc > best[0]: best = (sc, t0)
    return best[1]


def segment(name, note):
    w = SprayReplayViewer(app, name, (W, H), view_only=True); w.view.show(); T = w.T; span = SEG_S * SPEED; t0 = best_start(T, span); n = int(SEG_S * FPS)
    a0 = T['area_ha'][w.row(t0)]
    for f in range(n):
        t = t0 + span * f / (n - 1)
        wide = f > n * 0.72                                            # the last part from higher up, to see the lanes laid so far
        i, on = w.update(t, chase_distance=900.0 if wide else 300.0, elevation=38.0 if wide else 17.0, orbit=35.0 if wide else 0.0)
        app.processEvents(); img = grab(w.view).convert('RGBA')
        ov = Image.new('RGBA', (W, H), (0, 0, 0, 0)); d = ImageDraw.Draw(ov)
        d.rounded_rectangle((14, 12, 900, 82), radius=10, fill=PANEL)
        d.text((28, 19), f'CHAPTER 28a · REAL FLIGHT REPLAY · {AIRCRAFT[name][0].upper()}', fill='white', font=F(21, True)); d.text((28, 52), note, fill=SOFT, font=F(13))
        d.rounded_rectangle((914, 12, 1084, 52), radius=10, fill=(150, 60, 20, 225)); d.text((928, 21), f'{SPEED:.0f}× faster', fill='white', font=F(17, True))
        d.rounded_rectangle((W - 330, 12, W - 14, 132), radius=10, fill=PANEL)
        d.text((W - 316, 20), f"{T['v'][i]:.0f} m/s  ·  {T['v'][i] * 3.6:.0f} km/h", fill='white', font=F(19, True))
        d.text((W - 316, 52), 'SPRAY ON' if on else 'spray off', fill=(150, 235, 160) if on else (170, 175, 180), font=F(19, True))
        done = sum(1 for s, c in T['runs'] if T['t'][s] >= t0 and c <= i)
        d.text((W - 316, 86), f"runs {done}   covered {T['area_ha'][i] - a0:.0f} ha", fill=SOFT, font=F(15)); d.text((W - 316, 108), f"height over assumed ground {T['h'][i]:.0f} m", fill=SOFT, font=F(12))
        m = (T['t'] > t - 120) & (T['t'] <= t); x = T['t'][m] - t
        strip_chart(d, (14, H - 150, 394, H - 14), x, T['v'][m], 40, 80, (120, 200, 255), 'ground speed, 40 to 80 m/s', T['on'][m])
        strip_chart(d, (404, H - 150, 784, H - 14), x, T['h'][m], 0, 80, (220, 160, 255), 'height over the assumed ground, 0 to 80 m', T['on'][m])
        if 'applied' in T:
            strip_chart(d, (794, H - 150, 1174, H - 14), x, T['applied'][m], 0, 500, (255, 210, 100), 'boom flow, 0 to 500 L/min: asked for (grey), reported (yellow)', None, T['required'][m])
        d.rounded_rectangle((W - 420, H - 62, W - 14, H - 14), radius=8, fill=PANEL)
        d.text((W - 408, H - 56), f'position, direction, speed and spray flag: recorded', fill=SOFT, font=F(11))
        d.text((W - 408, H - 38), f'bank and pitch: worked out from the track · aircraft drawn 2× size', fill=SOFT, font=F(11))
        ff.stdin.write(Image.alpha_composite(img, ov).convert('RGB').tobytes())
    w.view.close()


import json
C = json.load(open(Path(__file__).resolve().parents[2] / 'water_release' / 'chap28a_replay_checks.json'))
card([('Real spray flights, replayed from their recorders', 40, 'white', 330), ('Three Air Tractor aircraft · public recorder logs · spraying work only', 22, SOFT, 410),
      ('Light green: where the recorder says the spray was on, one lane wide', 18, SOFT, 470), ('No place, date or time is stored or shown', 16, (150, 165, 190), 520)], 3.5)
segment('at802', "one position fix a second · gold outlines: the aircraft's own application map")
segment('at402b', 'the aircraft type of chapter 27 · track and spray flag only')
segment('at502b', 'five fixes a second while spraying · with the flow the controller asked for and the flow it reported')
f3 = C['at802']['R3_footprint']
im = Image.new('RGB', (W, H), (11, 18, 32)); d = ImageDraw.Draw(im); d.text((90, 80), 'What the recorders agree on', fill='white', font=F(38, True))
rows = [('All seven recorder tables read', '83,849 rows; every published count reproduced', 'met', (110, 231, 160)),
        ('Speed and direction rebuild the track', f"error {C['at402b']['R1_median_error_pct']:.1f} % and {C['at502b']['R1_median_error_pct']:.1f} % of a run; {C['at802']['R1_median_error_pct']:.1f} % on the one-fix-a-second log (limit 2 %)", 'met for 2 of 3', (255, 209, 102)),
        ('Lane spacing against the application map', f"{C['at802']['R2_lane_spacing_median_m']:.1f} m flown; 24.4 m on the map", 'met', (110, 231, 160)),
        ('Ground covered against the application map', f"{f3['swept_area_ha']:.0f} ha rebuilt; {f3['map_area_ha']:.0f} ha on the map", 'reported', SOFT)]
for k, (a, b, v, c) in enumerate(rows):
    y = 200 + 120 * k; d.text((110, y), a, fill='white', font=F(26, True)); d.text((110, y + 40), b, fill=SOFT, font=F(19)); d.text((W - 110, y + 14), v, fill=c, font=F(24, True), anchor='ra')
d.text((110, 720), 'This checks the importer and the timing. It does not test the aircraft model,', fill=SOFT, font=F(20)); d.text((110, 750), 'the height above the crop, or what reached the ground.', fill=SOFT, font=F(20))
for _ in range(8 * FPS): ff.stdin.write(im.tobytes())
ff.stdin.close(); ff.wait()

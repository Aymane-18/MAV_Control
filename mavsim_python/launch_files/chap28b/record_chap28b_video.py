"""Chapter 28b video: the flow model built on one Air Tractor 502B and tested on
another, both replayed in the 3D world from their recorders.

    usage: xvfb-run -a python launch_files/chap28b/record_chap28b_video.py out.mp4

Needs water_release/chap28b_results.json (tools/test_flow_transfer.py).
"""
import json, os, subprocess, sys
from pathlib import Path
sys.path.insert(0, os.fspath(Path(__file__).resolve().parents[2]))
ROOT = Path(__file__).resolve().parents[2]
import numpy as np
import pyqtgraph as pg
from pyqtgraph.Qt.QtGui import QImage
from PIL import Image, ImageDraw, ImageFont
from viewers.spray_replay_viewer import SprayReplayViewer, load_track, AIRCRAFT
from viewers.farm_world import ratio_colour

out = sys.argv[1]
RES = json.load(open(ROOT / 'water_release' / 'chap28b_results.json'))
W, H, FPS = 1600, 900, 25
F = lambda s_, b=False: ImageFont.truetype('DejaVuSans-Bold.ttf' if b else 'DejaVuSans.ttf', s_)
PANEL = (8, 18, 10, 205); SOFT = (212, 230, 214); BLUE = (90, 170, 255); YEL = (255, 210, 100); GREY = (160, 168, 176)
app = pg.QtWidgets.QApplication([])
ff = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-', '-c:v', 'libx264',
                       '-pix_fmt', 'yuv420p', '-crf', '24', '-preset', 'slow', '-movflags', '+faststart', out], stdin=subprocess.PIPE)


def grab(view):
    im = view.grabFramebuffer().convertToFormat(QImage.Format_RGB888)
    a = np.frombuffer(im.constBits().asstring(im.sizeInBytes()), np.uint8).reshape(im.height(), im.bytesPerLine())
    return Image.fromarray(a[:, :im.width() * 3].reshape(im.height(), im.width(), 3).copy()).resize((W, H))


def card(lines, secs):
    im = Image.new('RGB', (W, H), (11, 18, 32)); d = ImageDraw.Draw(im)
    for txt, size, col, y in lines:
        d.text((W / 2, y), txt, fill=col, font=F(size, size >= 30), anchor='mm')
    for _ in range(int(secs * FPS)): ff.stdin.write(im.tobytes())


def flow_chart(d, box, x, req, app_, pred, span=24.0, top=520.0):
    x0, y0, x1, y1 = box
    d.rounded_rectangle(box, radius=10, fill=PANEL)
    d.text((x0 + 14, y0 + 8), 'boom flow (L/min)', fill='white', font=F(15, True))
    for k, (lab, c) in enumerate((('asked for', GREY), ('reported by the recorder', YEL), ('model', BLUE))):
        d.rectangle((x0 + 200 + 235 * k, y0 + 13, x0 + 222 + 235 * k, y0 + 23), fill=c); d.text((x0 + 230 + 235 * k, y0 + 9), lab, fill=SOFT, font=F(13))
    px = lambda v: x0 + 50 + (v + span) / span * (x1 - x0 - 66); py = lambda v: y1 - 26 - np.clip(v, 0, top) / top * (y1 - y0 - 66)
    for g in (0, 200, 400):
        d.line((px(-span), py(g), px(0), py(g)), fill=(70, 86, 74), width=1); d.text((x0 + 12, py(g) - 7), f'{g}', fill=SOFT, font=F(11))
    for s_ in range(-20, 1, 5):
        d.text((px(s_), y1 - 20), f'{s_} s' if s_ else 'now', fill=SOFT, font=F(11), anchor='ma')
    if len(x) > 1:
        d.line([(px(a), py(b)) for a, b in zip(x, req)], fill=GREY, width=2)
        d.line([(px(a), py(b)) for a, b in zip(x, pred)], fill=BLUE, width=3)
        for a, b in zip(x, app_):
            d.ellipse((px(a) - 3.5, py(b) - 3.5, px(a) + 3.5, py(b) + 3.5), fill=YEL)


def segment(name, title, note, t0, secs, speed):
    w = SprayReplayViewer(app, name, (W, H), view_only=True); w.view.show(); T = w.T; n = int(secs * FPS)
    for f in range(n):
        t = t0 + speed * secs * f / (n - 1)
        wide = 0.55 < f / n < 0.70
        i, on = w.update(t, chase_distance=800.0 if wide else 210.0, elevation=40.0 if wide else 15.0, orbit=35.0 if wide else 20.0 * np.sin(f / n * 2 * np.pi))
        app.processEvents(); img = grab(w.view).convert('RGBA')
        ov = Image.new('RGBA', (W, H), (0, 0, 0, 0)); d = ImageDraw.Draw(ov)
        d.rounded_rectangle((14, 12, 900, 82), radius=10, fill=PANEL); d.text((28, 19), title, fill='white', font=F(21, True)); d.text((28, 52), note, fill=SOFT, font=F(13))
        d.rounded_rectangle((914, 12, 1084, 52), radius=10, fill=(150, 60, 20, 225)); d.text((928, 21), f'{speed:.0f}× faster', fill='white', font=F(17, True))
        d.rounded_rectangle((W - 330, 12, W - 14, 156), radius=10, fill=PANEL)
        d.text((W - 316, 20), f"{T['v'][i]:.0f} m/s  ·  {T['v'][i] * 3.6:.0f} km/h", fill='white', font=F(19, True))
        d.text((W - 316, 52), 'SPRAY ON' if on else 'spray off', fill=(150, 235, 160) if on else (170, 175, 180), font=F(19, True))
        d.text((W - 316, 86), f"reported {T['applied'][i]:4.0f} L/min", fill=YEL, font=F(16, True)); d.text((W - 316, 110), f"model    {w.pred[i]:4.0f} L/min", fill=BLUE, font=F(16, True))
        m = (T['t'] > t - 24) & (T['t'] <= t)
        flow_chart(d, (14, H - 300, 1000, H - 14), T['t'][m] - t, T['required'][m], T['applied'][m], w.pred[m])
        el = t - t0; d.text((W - 316, 134), f"recorder clock +{int(el // 60):d}:{int(el % 60):02d}", fill=SOFT, font=F(12))
        # what the colours on the ground mean
        d.rounded_rectangle((1014, H - 300, 1270, H - 176), radius=10, fill=PANEL); d.text((1026, H - 294), 'lane colour: reported / asked', fill='white', font=F(13, True))
        for k, (v, lab) in enumerate(((0.3, 'far too little'), (0.7, 'too little'), (1.0, 'as asked'), (1.4, 'too much'))):
            d.rectangle((1026, H - 270 + 22 * k, 1050, H - 256 + 22 * k), fill=tuple(int(255 * c) for c in ratio_colour(np.array([v]))[0])); d.text((1060, H - 271 + 22 * k), lab, fill=SOFT, font=F(13))
        if f < 0.14 * n:
            cap = ('The recorder logs the flow the controller asks for and the flow it reports, row by row.', 'Blue: the model\'s prediction of the reported flow, from the asked flow and the spray switch alone.')
        elif on and T['applied'][i] < 0.8 * T['required'][i]:
            cap = ('Spray just switched on: the flow is still coming up.', 'The first metres of a lane get less than was asked: red and yellow on the ground.')
        elif on:
            cap = ('Steady spraying: reported flow within about 1 % of what was asked.', 'The lane is green; model and recorder agree.')
        else:
            cap = ('Spray off: the aircraft turns for the next lane.', 'The flow asked for keeps following ground speed even while the valve is shut.')
        d.rounded_rectangle((14, 96, 820, 156), radius=10, fill=PANEL); d.text((28, 104), cap[0], fill='white', font=F(16, True)); d.text((28, 130), cap[1], fill=SOFT, font=F(13))
        mm = w.minimap(t, (270, 270)); ov.alpha_composite(mm, (W - 284, H - 350)); d.text((W - 284, H - 370), 'the job from above (north up)', fill='white', font=F(13, True))
        d.rounded_rectangle((W - 560, H - 62, W - 14, H - 14), radius=8, fill=PANEL)
        d.text((W - 548, H - 56), 'recorded: track, speed, spray flag, flow asked for and flow reported', fill=SOFT, font=F(11))
        d.text((W - 548, H - 38), 'not recorded: bank, pitch, height · scenery invented · aircraft schematic, drawn 2× size', fill=SOFT, font=F(11))
        ff.stdin.write(Image.alpha_composite(img, ov).convert('RGB').tobytes())
    w.view.close()


s18, s24 = RES['test_2018'], RES['development_2024']
card([('One flow model, two aircraft', 44, 'white', 320), ('Air Tractor 502B spray recorders, 2024 and 2018', 24, SOFT, 400),
      ('Built on the first aircraft. Frozen. Then tested on the second.', 20, SOFT, 460), ('The flight is real. The scenery around the treated crop is invented: no place or date is stored.', 16, (150, 165, 190), 520)], 4.5)
T24 = load_track('at502b'); a = T24['runs'][3][0]
segment('at502b', 'CHAPTER 28b · AIRCRAFT 1 (2024): WHERE THE MODEL WAS BUILT', 'five rows a second · the model follows the reported flow through start, steady spraying and shut-off', T24['t'][a] - 6, 22.0, 4.0)
card([('Model frozen', 44, BLUE, 340), ('Nothing is changed from here on.', 24, 'white', 420), ('Now a different aircraft, a different recorder, six years earlier.', 20, SOFT, 480)], 3.0)
T18 = load_track('at502b_2018'); a = T18['runs'][0][0]
segment('at502b_2018', 'CHAPTER 28b · AIRCRAFT 2 (2018): THE TEST', 'rows 0.4 s apart · the flow comes up more slowly than the model expects · the last run of the record is left out', T18['t'][a] - 5, 30.0, 5.0)
im = Image.new('RGB', (W, H), (11, 18, 32)); d = ImageDraw.Draw(im); d.text((90, 80), 'Result on the second aircraft', fill='white', font=F(38, True))
ok = lambda b: ('met', (110, 231, 160)) if b else ('not met', (255, 107, 107))
rows = [('Better than both simpler models', RES['pass']['P1_beats_baselines'], f'error {s18["frozen"]["rms_pct"]:.1f} % against {s18["chapter_27_lag"]["rms_pct"]:.1f} % and {s18["instant"]["rms_pct"]:.1f} % of the steady flow'),
        ('Error within 1.5 × the first aircraft\'s', RES['pass']['P2_transfers'], f'{s18["frozen"]["rms_pct"]:.1f} % against a limit of 12.1 % set beforehand'),
        ('Volume sprayed', RES['pass']['P3_volume'], f'{s18["frozen"]["volume_total_pct"]:+.1f} % in total; every run within 3 %'),
        ('Steady spraying', RES['pass']['P4_steady'], f'{s18["frozen"]["steady_mean_abs_pct"]:.1f} % mean error')]
for k, (a_, b_, det) in enumerate(rows):
    y = 200 + 120 * k; v, c = ok(b_); d.text((110, y), a_, fill='white', font=F(26, True)); d.text((110, y + 40), det, fill=SOFT, font=F(19)); d.text((W - 110, y + 14), v, fill=c, font=F(24, True), anchor='ra')
d.text((110, 710), 'Start-up is slower on the second aircraft than the model expects. Volume and steady flow carry over.', fill=SOFT, font=F(19))
d.text((110, 742), 'The reported flow is the recorder\'s own channel. Nothing here measures spray on the ground.', fill=SOFT, font=F(19))
for _ in range(8 * FPS): ff.stdin.write(im.tobytes())
ff.stdin.close(); ff.wait()

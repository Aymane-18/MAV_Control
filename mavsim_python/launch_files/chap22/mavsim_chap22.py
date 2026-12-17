"""
mavsim_python
    - Chapter 22: where the released water lands

    Left: the coverage pattern the chapter 22 model predicts for one drop,
    drawn like the USDA Forest Service drop-guide plots (contours at 0.5, 1,
    2, 3, 4, 6, 8, 10 gallons per 100 square feet). Move the sliders.
    Right: line length against coverage level, model against the measured
    drop tests (water_release/airtanker_drop_tests.json).

    Results: water_release/chap22_report.md. The model was fitted on large
    tankers and does NOT transfer to the small ones it was tested on; it is
    shown as the baseline transport model, not as a validated predictor.
"""
import os, sys, json
from pathlib import Path
sys.path.insert(0, os.fspath(Path(__file__).parents[2]))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
from scipy.special import ndtr
from water_release.ground_pattern import KN, Q_REF, predict_row

here = Path(__file__).parents[2] / 'water_release'
fit = json.load(open(here / 'chap22_fit.json'))['params']
data = json.load(open(here / 'airtanker_drop_tests.json'))
LEVELS = [0.5, 1, 2, 3, 4, 6, 8, 10]

fig = plt.figure(figsize=(14, 6))
axp = fig.add_axes([0.05, 0.32, 0.5, 0.6]); axl = fig.add_axes([0.62, 0.32, 0.35, 0.6])
s_q = Slider(fig.add_axes([0.1, 0.18, 0.4, 0.03]), 'flow (gal/s)', 50, 1000, valinit=300)
s_v = Slider(fig.add_axes([0.1, 0.13, 0.4, 0.03]), 'volume (gal)', 100, 2000, valinit=800)
s_u = Slider(fig.add_axes([0.1, 0.08, 0.4, 0.03]), 'airspeed (kn)', 40, 150, valinit=85)
s_h = Slider(fig.add_axes([0.1, 0.03, 0.4, 0.03]), 'drop height (ft)', 30, 300, valinit=100)
names = list(data['aircraft'])
ac_i = [0]


def pattern(q, V, U, h):
    sy = max(fit['a'] + fit['b'] * h, 1.0) * (q / Q_REF) ** fit['beta']; sx = fit['k'] * sy
    ell = U * V / q
    x = np.linspace(-4 * sx, ell + 4 * sx, 400); y = np.linspace(-4 * sy, 4 * sy, 120)
    X, Y = np.meshgrid(x, y)
    C = 100 * (q / U) * np.exp(-0.5 * (Y / sy) ** 2) / (np.sqrt(2 * np.pi) * sy) * (ndtr(X / sx) - ndtr((X - ell) / sx))
    return X, Y, C


def draw(_=None):
    axp.clear()
    X, Y, C = pattern(s_q.val, s_v.val, s_u.val * KN, s_h.val)
    if C.max() >= LEVELS[0]:
        cs = axp.contour(X, Y, C, levels=[l for l in LEVELS if l <= C.max()], colors='k', linewidths=1)
        axp.clabel(cs, fontsize=8)
    axp.set_xlabel('length (ft)'); axp.set_ylabel('width (ft)'); axp.set_aspect('auto')
    axp.set_title(f'model pattern: peak {C.max():.1f} gal/100 sq ft')
    fig.canvas.draw_idle()


def draw_lines(nm):
    axl.clear()
    ac = data['aircraft'][nm]
    cs = [dict(zip(ac['columns'], r))['coverage'] for r in ac['rows']]
    axl.plot(cs, [dict(zip(ac['columns'], r))['length_ft'] for r in ac['rows']], 'ko', label='measured')
    axl.plot(cs, [predict_row(ac, r, params=(fit['a'], fit['b'], fit['beta'], fit['k'])) for r in ac['rows']], 's-', color='tab:orange', label='model')
    axl.set_title(nm + ' (click to change)', fontsize=10); axl.set_xlabel('coverage level'); axl.set_ylabel('line length (ft)')
    axl.legend(); axl.grid(alpha=.3); fig.canvas.draw_idle()


def on_click(ev):
    if ev.inaxes is axl:
        ac_i[0] = (ac_i[0] + 1) % len(names); draw_lines(names[ac_i[0]])


for s_ in (s_q, s_v, s_u, s_h):
    s_.on_changed(draw)
fig.canvas.mpl_connect('button_press_event', on_click)
draw(); draw_lines(names[0])
print(open(here / 'chap22_report.md').read().split('## Every evaluation row')[0])
plt.show()

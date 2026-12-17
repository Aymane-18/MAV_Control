"""
mavsim_python
    - Chapter 23: predicting the cloud

    Left: the ground pattern the first-principles cloud model predicts for one
    drop, drawn like the USDA Forest Service drop-guide plots (contours at
    0.5, 1, 2, 3, 4, 6, 8, 10 gallons per 100 square feet). Move the sliders
    and press "run": each run releases the load, breaks it up, and flies every
    drop to the ground.
    Right, top: where the liquid goes, against height and wind.
    Right, bottom: line length against coverage level.

    Nothing in the model is fitted to drop-test data; its constants come from
    the papers listed in water_release/chap23_report.md. Results there too.
"""
import os, sys, json
from pathlib import Path
sys.path.insert(0, os.fspath(Path(__file__).parents[2]))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button, CheckButtons
from water_release.cloud_model import run, coverage_grid, line_lengths, Wake, GAL, FT, KNOT

LEVELS = [0.5, 1, 2, 3, 4, 6, 8, 10]
SPAN, EMPTY = 22.12, 8500.0          # CDF S-2T, as in chapter 23
N_DROPS = 40000                      # enough to see the pattern; the report used 100 000

fig = plt.figure(figsize=(15, 7.5))
axp = fig.add_axes([0.05, 0.30, 0.52, 0.62])
axw = fig.add_axes([0.66, 0.62, 0.31, 0.30])
axl = fig.add_axes([0.66, 0.30, 0.31, 0.24])
s_q = Slider(fig.add_axes([0.08, 0.20, 0.40, 0.025]), 'flow (gal/s)', 50, 700, valinit=300)
s_v = Slider(fig.add_axes([0.08, 0.16, 0.40, 0.025]), 'volume (gal)', 200, 2000, valinit=1200)
s_u = Slider(fig.add_axes([0.08, 0.12, 0.40, 0.025]), 'airspeed (kn)', 40, 160, valinit=125)
s_h = Slider(fig.add_axes([0.08, 0.08, 0.40, 0.025]), 'drop height (ft)', 30, 350, valinit=200)
s_w = Slider(fig.add_axes([0.08, 0.04, 0.40, 0.025]), 'crosswind (mph)', 0, 15, valinit=5)
chk = CheckButtons(fig.add_axes([0.60, 0.04, 0.12, 0.10]), ['wake', 'evaporation'], [True, True])
btn = Button(fig.add_axes([0.75, 0.07, 0.10, 0.05]), 'run')


def compute():
    q, V, U_kn, h_ft, w_mph = s_q.val, s_v.val, s_u.val, s_h.val, s_w.val
    use_wake, evap = chk.get_status()
    U = U_kn * KNOT
    wake = Wake(SPAN, EMPTY + V * GAL * 1000.0, U) if use_wake else None
    return run(V * GAL, q * GAL, U, h_ft * FT, wind=(0.0, -w_mph * 0.44704), n_drops=N_DROPS,
               mass='load', wake=wake, evaporate=evap, history=True)


def draw(_=None):
    res = compute()
    xs, ys, cov = coverage_grid(res, 10.0, 10.0)   # 10 ft cells: close to the cup spacing of the drop tests
    axp.clear(); axw.clear(); axl.clear()
    if cov.max() > 0:
        axp.contour(xs, ys, cov, levels=LEVELS, linewidths=0.8, cmap='turbo')
    axp.set_aspect('equal'); axp.set_xlabel('length (feet)'); axp.set_ylabel('width (feet)')
    axp.set_xlim(xs.min(), xs.max())
    hist = res['history']
    axp.set_title(f"cloud model: breaks {hist['breakup_s']:.2f} s after release, "
                  f"{hist['breakup_height_m'] / FT:.0f} ft up; {100 * res['recovered']:.0f} % of the load lands",
                  fontsize=10)
    # where the liquid goes
    lost_ev = hist.get('evaporated_fraction', 0.0)
    axw.bar(['lands', 'evaporates'], [100 * res['recovered'], 100 * lost_ev], color=('tab:blue', 'tab:orange'))
    axw.set_ylim(0, 100); axw.set_ylabel('% of the load'); axw.grid(alpha=.3, axis='y')
    axw.set_title('where the liquid goes', fontsize=9)
    ll = line_lengths(res, LEVELS)
    axl.plot(list(ll), list(ll.values()), 'o-')
    axl.set_xlabel('coverage level (gal/100 sq ft)'); axl.set_ylabel('line length (ft)')
    axl.grid(alpha=.3); axl.set_title('length at or above each level', fontsize=9)
    fig.canvas.draw_idle()


btn.on_clicked(draw)
draw()
fig.suptitle('Chapter 23: the cloud predicted from published physics (nothing fitted to drop tests)', fontsize=12)
plt.show()

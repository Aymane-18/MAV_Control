"""
mavsim_python
    - Chapter 20: water release and the load on the mount (steady state)

    A hose feeds nozzle units; each unit has four outlets. The flow of every
    outlet follows from the pressure losses along the way (Bernoulli with
    measured loss coefficients) and each jet pushes back on its mount with
    its momentum flux rho Q^2 / A. The model and its coefficients are those
    of Yamauchi et al. (2023), Front. Robot. AI 10:1273676; their published
    measurements (digitised, water_release/dff_benchmark.json) are the test.

    Move the slider to change the pressure at the root of the hose: the
    figure shows the flow of each outlet, the force on the head unit's mount,
    and the measurements. Full results: water_release/chap20_report.md
"""
import os, sys, json
from pathlib import Path
sys.path.insert(0, os.fspath(Path(__file__).parents[2]))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
from water_release.hose_nozzle import HoseNozzleSystem

CC_FITTED = None    # None: the published model; or e.g. 0.816 (jet contraction fitted to the flows)

here = Path(__file__).parents[2] / 'water_release'
data = json.load(open(here / 'dff_benchmark.json'))
model = HoseNozzleSystem(Cc=CC_FITTED or 1.0)
F = np.array(data['force_test']['points'])
LPM = 60000.0
Ps = np.linspace(0.05, 0.85, 50)

fig, ax = plt.subplots(1, 2, figsize=(12, 5))
plt.subplots_adjust(bottom=0.2)
ax[0].plot(Ps, [model.solve(P * 1e6, 'head_unit')['force']['head'] for P in Ps], color='tab:orange', label='model')
ax[0].plot(F[:, 0], F[:, 1], 'o', color='tab:blue', label='measured (Yamauchi et al. 2023, Fig. 4C)')
cur_f, = ax[0].plot([], [], 's', ms=12, mfc='none', color='k')
ax[0].set_xlabel('root pressure (MPa)'); ax[0].set_ylabel('force on the mount (N)'); ax[0].set_title('head unit alone, four jets down')
ax[0].legend(); ax[0].grid(alpha=.3)
cols = dict(Q1r='tab:blue', Q1p='tab:red', Q2r='tab:green', Q2p='tab:purple')
for k, c in cols.items():
    ax[1].plot(Ps, [model.solve(P * 1e6, 'two_units')['Q'][k] * LPM for P in Ps], color=c, label=f'{k} model')
    pts = np.array(data['flow_test']['points'][k]); ax[1].plot(pts[:, 0], pts[:, 1], 'o', mfc='none', color=c)
cur_q = ax[1].axvline(0.5, color='k', lw=1)
ax[1].set_xlabel('root pressure (MPa)'); ax[1].set_ylabel('flow per outlet (L/min)'); ax[1].set_title('4 m robot, two units (circles: measured, Fig. 4B)')
ax[1].legend(fontsize=8); ax[1].grid(alpha=.3)
txt = fig.text(0.5, 0.02, '', ha='center')
sl = Slider(plt.axes([0.2, 0.08, 0.6, 0.03]), 'pressure (MPa)', 0.05, 0.85, valinit=0.5)


def update(P):
    s = model.solve(P * 1e6, 'head_unit')
    r = model.release(P * 1e6, {'Q1r': [0, 0, 1], 'Q1p': [0, 0, 1]})
    cur_f.set_data([P], [s['force']['head']]); cur_q.set_xdata([P, P])
    txt.set_text(f"head unit at {P:.2f} MPa: {s['unit_flow']['head'] * LPM:.0f} L/min ({r['mass_flow']:.2f} kg/s of water), "
                 f"force on the mount {-r['force'][2]:.1f} N upward")
    fig.canvas.draw_idle()


sl.on_changed(update); update(0.5)
print(open(here / 'chap20_report.md').read().split('## Reproducing')[0])
plt.show()

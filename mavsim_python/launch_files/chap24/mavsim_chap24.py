"""
mavsim_python
    - Chapter 24: an agricultural spray boom

    Left: deposition across the swath (L per hectare), for one pass.
    Right, top: where the applied liquid goes - on the swath, downwind in
    bands, or never landing.
    Right, bottom: the drop-size spectrum being used.

    The drop-size spectrum here is illustrative, not a measured one. The
    model is tested against a field study with measured spectra in
    tools/test_spray_field.py; see water_release/chap24_report.md.
"""
import os, sys
from pathlib import Path
sys.path.insert(0, os.fspath(Path(__file__).parents[2]))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button, CheckButtons
from scipy.stats import gamma as gamma_dist
from water_release.cloud_model import KNOT
from water_release import physics_config as PC
from water_release.spray_boom import spray, swath_profile, swath_metrics, downwind_fraction, DEFAULT_SPECTRUM

SPAN, EMPTY = 14.0, 3000.0        # a typical ag aircraft: boom span (m), mass (kg)
N_DROPS = 50000

fig = plt.figure(figsize=(15, 7.5))
axd = fig.add_axes([0.06, 0.32, 0.50, 0.58])
axw = fig.add_axes([0.64, 0.62, 0.33, 0.28])
axs = fig.add_axes([0.64, 0.30, 0.33, 0.16])
s_u = Slider(fig.add_axes([0.08, 0.22, 0.40, 0.025]), 'airspeed (kn)', 60, 160, valinit=120)
s_h = Slider(fig.add_axes([0.08, 0.18, 0.40, 0.025]), 'boom height (m)', 1, 15, valinit=3)
s_p = Slider(fig.add_axes([0.08, 0.14, 0.40, 0.025]), 'pressure (bar)', 0.5, 6, valinit=2)
s_w = Slider(fig.add_axes([0.08, 0.10, 0.40, 0.025]), 'crosswind (m/s)', 0, 8, valinit=2)
s_v = Slider(fig.add_axes([0.08, 0.06, 0.40, 0.025]), 'drop size, volume median (um)', 50, 600, valinit=200)
s_r = Slider(fig.add_axes([0.08, 0.02, 0.40, 0.025]), 'humidity (%)', 10, 95, valinit=50)
chk = CheckButtons(fig.add_axes([0.60, 0.04, 0.11, 0.08]), ['wake'], [True])
btn = Button(fig.add_axes([0.74, 0.06, 0.09, 0.05]), 'run')


def draw(_=None):
    U = s_u.val * KNOT
    vmd_um = s_v.val
    spec = dict(kind='gamma', k=4.0, r_mean=vmd_um * 1e-6 / 2 * 0.74, placeholder=True)
    wind = (0.0, -s_w.val)
    wake = PC.make_wake(SPAN, EMPTY, U, wind=wind) if chk.get_status()[0] else None
    res = spray(U=U, height_m=s_h.val, span_m=SPAN, P_pa=s_p.val * 1e5, wind=wind,
                RH=s_r.val / 100.0, spectrum=spec, n_drops=N_DROPS, wake=wake, **PC.flight_kwargs())
    y, dep = swath_profile(res)
    m = swath_metrics(res)
    axd.clear(); axw.clear(); axs.clear()
    axd.fill_between(y, 0, dep, alpha=.5); axd.plot(y, dep, lw=1.2)
    axd.axvspan(-SPAN / 2, SPAN / 2, color='tab:green', alpha=.12, label='boom span')
    axd.set_xlabel('across track (m), downwind is negative'); axd.set_ylabel('deposition (L/ha)')
    axd.legend(fontsize=8); axd.grid(alpha=.3)
    axd.set_title(f"applied {res['rate_l_per_ha']:.1f} L/ha; effective swath {m['effective_swath_m']:.0f} m, "
                  f"CV {m['cv']:.2f}, centre moved {m['centre_m']:+.1f} m", fontsize=10)
    dw = downwind_fraction(res, span_m=SPAN)
    keys = [k for k in dw if k != 'never landed']
    on_swath = max(0.0, res['on_ground'] - sum(dw[k] for k in keys))
    axw.bar(['on swath'] + keys + ['never\nlanded'],
            [100 * on_swath] + [100 * dw[k] for k in keys] + [100 * dw['never landed']],
            color=['tab:green'] + ['tab:orange'] * len(keys) + ['tab:red'])
    axw.set_ylabel('% of applied'); axw.tick_params(axis='x', labelrotation=60, labelsize=7)
    axw.grid(alpha=.3, axis='y'); axw.set_title('where the liquid goes', fontsize=9)
    rr = np.linspace(0, 4 * spec['r_mean'], 300)
    axs.plot(2e6 * rr, gamma_dist.pdf(rr / spec['r_mean'], spec['k'], scale=1 / spec['k']))
    axs.set_xlabel('drop diameter (um)'); axs.set_yticks([])
    axs.text(0.02, 0.86, 'drop sizes: illustrative, not a measured spectrum', transform=axs.transAxes,
             fontsize=8.5, color='tab:red')
    fig.canvas.draw_idle()


btn.on_clicked(draw)
draw()
fig.suptitle('Chapter 24: agricultural spray boom - demonstration (illustrative drop sizes)', fontsize=12)
plt.show()

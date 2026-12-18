"""
mavsim_python
    - Chapter 26: a pattern test on the simulated aircraft

    What an applicator does at a calibration clinic, on the model: one pass
    over a line of collectors, then the pattern is overlapped with itself to
    find the widest lane spacing that still gives an even deposit.

    Top left: the single-pass pattern across the track.
    Bottom left: several passes at the chosen lane spacing and their sum.
    Right: unevenness (CV) against lane spacing, with the effective swath at
    CV 15 % and 20 %.

    Choose the aircraft and set boom, height and crosswind, then press "run"
    (a new pass is simulated). The lane-spacing slider and the flying pattern
    only re-overlap the pass already flown, so they respond at once.
    The model's limits are in water_release/chap26_report.md.
"""
import os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, os.fspath(ROOT))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button, RadioButtons
from water_release import physics_config as PC
from water_release import swath as SW
from water_release.spray_boom import spray, rosin_rammler

AIRCRAFT = {'Cessna AG-188': (12.7, 1500.0, 50.0), 'Ipanema 203': (13.3, 1700.0, 52.0), 'Air Tractor AT-402': (15.57, 3000.0, 62.0),
            'Air Tractor AT-502B': (15.85, 3600.0, 65.0), 'Air Tractor AT-802A': (18.06, 5100.0, 64.7)}
SPECTRA = {'fine': (62.0, 237.0), 'medium': (134.0, 499.0), 'coarse': (148.0, 656.0)}
SPACINGS = np.arange(4.0, 50.01, 0.5)
N_DROPS = 60000
state = {}

fig = plt.figure(figsize=(15, 8))
axp = fig.add_axes([0.06, 0.66, 0.50, 0.26])
axo = fig.add_axes([0.06, 0.34, 0.50, 0.24])
axc = fig.add_axes([0.63, 0.34, 0.34, 0.58])
s_b = Slider(fig.add_axes([0.10, 0.23, 0.34, 0.025]), 'boom, % of span', 40, 90, valinit=75)
s_h = Slider(fig.add_axes([0.10, 0.19, 0.34, 0.025]), 'boom height (m)', 1.5, 8, valinit=3)
s_w = Slider(fig.add_axes([0.10, 0.15, 0.34, 0.025]), 'crosswind (m/s)', 0, 5, valinit=0)
s_l = Slider(fig.add_axes([0.10, 0.07, 0.34, 0.025]), 'lane spacing (m)', 6, 45, valinit=20)
r_a = RadioButtons(fig.add_axes([0.50, 0.04, 0.16, 0.22]), list(AIRCRAFT), active=4)
r_s = RadioButtons(fig.add_axes([0.68, 0.14, 0.08, 0.12]), list(SPECTRA), active=1)
r_m = RadioButtons(fig.add_axes([0.78, 0.14, 0.12, 0.12]), ['racetrack', 'back and forth'])
btn = Button(fig.add_axes([0.92, 0.17, 0.06, 0.06]), 'run')


def fly(_=None):
    span, mass, U = AIRCRAFT[r_a.value_selected]
    wind = (-2.0, -s_w.val)
    d10, d90 = SPECTRA[r_s.value_selected]
    r = spray(U=U, height_m=s_h.val, n_nozzles=50, span_m=s_b.val / 100 * span, P_pa=276e3, deflection_deg=0.0, pass_length_m=100.0,
              spectrum=rosin_rammler(d10 * 1e-6, d90 * 1e-6), wind=wind, T_a=298.15, RH=0.6, n_drops=N_DROPS, flow_m3s=3e-3,
              wake=PC.make_wake(span, mass, U, wind=wind), solids=0.01, y_stop=-150.0, **PC.flight_kwargs())
    y, dep = SW.pattern(r, 0.5, (30.0, 70.0))
    dep = dep / dep.sum() / 0.5
    state.update(y=y, dep=dep, span=span, boom=s_b.val / 100 * span,
                 cv={m: SW.cv_curve(y, dep, SPACINGS, m, dep) for m in ('racetrack', 'back_and_forth')})   # symmetric aircraft: the reversed pass lays the same pattern on the ground
    draw()


def draw(_=None):
    if not state:
        return
    y, dep = state['y'], state['dep']
    mode = r_m.value_selected.replace(' ', '_')
    L = s_l.val
    axp.clear(); axo.clear(); axc.clear()
    axp.fill_between(y, 0, dep, alpha=.5); axp.plot(y, dep, lw=1)
    axp.axvspan(-state['boom'] / 2, state['boom'] / 2, color='tab:green', alpha=.12, label='boom')
    axp.axvspan(-state['span'] / 2, state['span'] / 2, color='0.5', alpha=.08, label='wing span')
    st = SW.pattern_stats(y, dep)
    axp.set_xlim(-40, 40); axp.set_ylabel('share per metre'); axp.legend(fontsize=8); axp.grid(alpha=.3)
    axp.set_title(f"single pass (downwind is negative): centre {st['centre_m']:+.1f} m, 90 % of the deposit within {st['width90_m']:.1f} m", fontsize=10)
    for k in range(-4, 5):
        d = np.interp(-(y - k * L) if (mode == 'back_and_forth' and k % 2) else (y - k * L), y, dep, left=0, right=0)
        axo.plot(y, d * L, lw=0.8, color='tab:blue', alpha=.5)
    yy, tot = SW.overlap(y, dep, L, mode, dep)
    per = yy[-1] - yy[0] + (yy[1] - yy[0])
    for k in range(-3, 4):
        axo.plot(yy + k * per - per / 2, tot * L, 'k', lw=1.4)
    axo.axhline(1.0, color='tab:green', ls='--', lw=0.8)
    axo.set_xlim(-40, 40); axo.set_ylim(0, 2.2); axo.set_xlabel('across the track (m)'); axo.set_ylabel('deposit / intended rate'); axo.grid(alpha=.3)
    axo.set_title(f'passes every {L:.1f} m, {mode.replace("_", " ")}: CV {100 * SW.cv(y, dep, L, mode, dep):.0f} %', fontsize=10)
    for m, colr in (('racetrack', 'tab:blue'), ('back_and_forth', 'tab:orange')):
        c = state['cv'][m]
        axc.plot(SPACINGS, 100 * c, color=colr, lw=2 if m == mode else 1, label=m.replace('_', ' '))
    c = state['cv'][mode]
    txt = []
    for lim in (15, 20):
        ok = np.where(100 * c <= lim)[0]
        sw = SPACINGS[ok[-1]] if len(ok) else 0.0
        axc.axhline(lim, color='k', ls='--' if lim == 15 else ':', lw=0.8)
        txt.append(f'CV {lim} %: {sw:.1f} m ({sw / state["span"]:.2f} x span)')
    axc.axvline(L, color='0.4', lw=0.8)
    axc.set_ylim(0, 80); axc.set_xlabel('lane spacing (m)'); axc.set_ylabel('CV of the overlapped deposit (%)')
    axc.set_title('effective swath, ' + mode.replace('_', ' ') + '\n' + '   '.join(txt), fontsize=10); axc.legend(fontsize=8); axc.grid(alpha=.3)
    fig.canvas.draw_idle()


btn.on_clicked(fly); s_l.on_changed(draw); r_m.on_clicked(draw)
fly()
fig.suptitle('Chapter 26: pattern test on the simulated aircraft (2 m/s headwind)', fontsize=12)
if '--snapshot' in sys.argv:
    fig.savefig(sys.argv[sys.argv.index('--snapshot') + 1], dpi=90)
else:
    plt.show()

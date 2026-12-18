"""
mavsim_python
    - Chapter 27: a variable-rate pass, from the flight to the deposit

    One pass over four management zones. The receiver gives a position fix a
    few times a second; at each fix the controller looks ahead by the lead
    time, reads the prescription and commands flow = rate x swath x ground
    speed; the boom flow follows; the spray lands a little further on.

    Top: ground speed and height of the aircraft along the track (the flight
    model, with the wind change chosen below).
    Middle: commanded and actual boom flow against position.
    Bottom: the prescription and what reaches the ground, with the share of
    the prescribed length that is within 10 % of its rate.

    All sliders respond at once: the throw of the spray along the track is
    read from water_release/chap27_results.json (run tools/test_variable_rate.py
    first). The flight model and the amounts on the ground have not been
    compared with measurements; see water_release/chap27_report.md.
"""
import os, sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, os.fspath(ROOT))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, RadioButtons, CheckButtons
from water_release import variable_rate as VR

RES = json.load(open(ROOT / 'water_release' / 'chap27_results.json'))
TAU, DELAY = RES['A_flow_response']['tau_s'], RES['A_flow_response']['delay_s']
SYS = RES['C2_onset_after_one_calibration']['system_delay_s']
KERNEL = {name: (np.array(RES['throw'][key]['off']), np.array(RES['throw'][key]['share']))
          for name, key in (('none', 'rate|47'), ('headwind 3 m/s', 'head3|47'), ('tailwind 3 m/s', 'tail3|47'))}
SWATH, RATES, S0, DT = 18.3, [28, 47, 56, 37], 200.0, 0.01

fig = plt.figure(figsize=(15, 8.5))
axf = fig.add_axes([0.06, 0.80, 0.60, 0.13]); axh = axf.twinx()
axq = fig.add_axes([0.06, 0.58, 0.60, 0.17])
axd = fig.add_axes([0.06, 0.30, 0.60, 0.23])
axt = fig.add_axes([0.70, 0.30, 0.28, 0.63]); axt.axis('off')
s_v = Slider(fig.add_axes([0.12, 0.21, 0.30, 0.022]), 'airspeed (m/s)', 50, 75, valinit=65)
s_z = Slider(fig.add_axes([0.12, 0.17, 0.30, 0.022]), 'zone length (m)', 30, 200, valinit=81)
s_l = Slider(fig.add_axes([0.12, 0.13, 0.30, 0.022]), 'lead time (s)', 0.0, 1.0, valinit=0.5)
s_g = Slider(fig.add_axes([0.12, 0.09, 0.30, 0.022]), 'fixes per second', 1, 20, valinit=5, valstep=1)
s_p = Slider(fig.add_axes([0.12, 0.05, 0.30, 0.022]), 'timing of the fixes', 0, 1, valinit=0.35)
s_w = Slider(fig.add_axes([0.56, 0.21, 0.20, 0.022]), 'wind change (m/s)', -10, 10, valinit=0)
r_k = RadioButtons(fig.add_axes([0.50, 0.04, 0.14, 0.13]), list(KERNEL))
c_o = CheckButtons(fig.add_axes([0.66, 0.04, 0.20, 0.13]), ['dead reckoning between fixes', 'flow follows ground speed'], [False, True])
fig.text(0.50, 0.175, 'steady wind along the track (throw of the spray)', fontsize=8)
fig.text(0.78, 0.214, 'tailwind +, met at the first boundary', fontsize=8)


def draw(_=None):
    U, L, lead, hz = s_v.val, s_z.val, s_l.val, s_g.val
    dead, follow = c_o.get_status()
    dw = s_w.val
    presc = VR.Prescription(S0 + L * np.arange(5), RATES)
    wind = (lambda s, t: dw * float(np.clip((s - S0) / 60.0, 0.0, 1.0))) if abs(dw) > 0.05 else None
    fl = VR.fly_pass(U, 3.0, (2 * S0 + 4 * L) / max(U - 10, 30), wind_along=wind, dt=DT)
    cmd = VR.command(fl, presc, SWATH, lead, hz, SYS, s_p.val / hz, dead)
    if not follow:
        seen = fl['Vg'][np.clip(np.arange(len(cmd)) - int(round(SYS / DT)), 0, None)]
        cmd = cmd / np.maximum(seen, 1.0) * U
    q = VR.boom_flow(cmd, DT, TAU, DELAY)
    ker = KERNEL[r_k.value_selected]
    g, dep = VR.deposit(fl, q, ker, SWATH)
    dep = dep / KERNEL['none'][1].sum()
    acc = VR.zone_accuracy(g, dep, presc)
    lim = (S0 - 60, S0 + 4 * L + 60)
    for a in (axf, axh, axq, axd):
        a.clear()
    axf.plot(fl['s'], fl['Vg'], 'C0'); axf.set_ylabel('ground speed (m/s)', color='C0'); axf.set_xlim(lim)
    axf.set_ylim(min(fl['Vg'].min(), U) - 3, max(fl['Vg'].max(), U) + 3)
    axh.plot(fl['s'], fl['h'], 'C1'); axh.set_ylabel('height (m)', color='C1'); axh.set_ylim(0, 6); axh.yaxis.set_label_position('right')
    axf.set_title('Chapter 27: one variable-rate pass over four zones (Air Tractor 402B)')
    axq.plot(fl['s'], cmd, color='0.5', label='commanded flow'); axq.plot(fl['s'], q, 'C0', label='boom flow')
    axq.set_ylabel('L/min'); axq.set_xlim(lim); axq.legend(fontsize=8, loc='upper right')
    axd.step(presc.edges, RATES + [RATES[-1]], where='post', color='k', label='prescription')
    axd.plot(g, dep, 'C2', label='on the ground')
    r = presc.rate(g); ok = (r > 0) & (np.abs(dep / np.maximum(r, 1e-9) - 1) > 0.10)
    axd.fill_between(g, 0, 70, where=ok, color='C3', alpha=0.15, lw=0, label='more than 10 % off')
    for e in presc.edges:
        for a in (axq, axd):
            a.axvline(e, color='0.8', lw=0.6)
    axd.set_xlim(lim); axd.set_ylim(0, 70); axd.set_xlabel('along the track (m)'); axd.set_ylabel('L/ha'); axd.legend(fontsize=8, loc='upper right')
    axt.clear(); axt.axis('off')
    need = sum(rt * 1e-4 * SWATH * L for rt in RATES)
    lines = [f'within 10 % of the prescription:', f'    {100 * acc:.0f} % of the prescribed length', '',
             f'sprayed {np.sum(q) * DT / 60:.1f} L, prescription {need:.1f} L', '',
             f'distance between fixes: {U / hz:.1f} m', f'lead {lead:.2f} s = {U * lead:.0f} m',
             f'delay from position to command: {SYS:.2f} s', '    (fitted to the 2005 boundary passes)',
             f'flow: delay {DELAY:.2f} s, time constant {TAU:.3f} s', '    (fitted to one 2005 flow trace)',
             f'throw of the spray: median {np.interp(0.5, np.cumsum(ker[1]) / ker[1].sum(), ker[0]):.1f} m', '',
             'not compared with measurements:', '    the flight, and the amount on the ground']
    axt.text(0.0, 1.0, '\n'.join(lines), va='top', fontsize=10, family='monospace')
    fig.canvas.draw_idle()


for w in (s_v, s_z, s_l, s_g, s_p, s_w):
    w.on_changed(draw)
r_k.on_clicked(draw); c_o.on_clicked(draw)
draw()
if '--snapshot' in sys.argv:
    fig.savefig(sys.argv[sys.argv.index('--snapshot') + 1], dpi=90)
else:
    plt.show()

"""
mavsim_python
    - Chapter 25: a mixed-nozzle spray boom on an Air Tractor 802A

    Left: deposit across the track for one pass, split by nozzle size, with
    the field means of Butts et al. (2022) at their nine stations.
    Right, top: where the spray of each nozzle size goes.
    Right, bottom: the two drop-size spectra and their flow-weighted mixture.

    Choose the nozzle pattern along the boom, then press "run". "as flown" is
    the trial's own pattern (two 0.078 orifices, then one 0.125, repeating).
    The spectra are Rosin-Rammler curves through the published percentiles.
    The model's limits are in water_release/chap25_report.md.
"""
import os, sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, os.fspath(ROOT))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button, RadioButtons, CheckButtons
from water_release import physics_config as PC
from water_release.spray_boom import rosin_rammler, rr_volume_below
from water_release.mixed_boom import layout, area_flow_shares, composite, spray_mixed

D = json.load(open(ROOT / 'water_release' / 'agri' / 'butts2022_at802a.json'))
I = D['inputs']
SPAN, MASS, NNOZ, N_DROPS = 18.06, 5100.0, 60, 60000
SWATH, RATE = I['swath_width_m'], I['spray_volume_L_ha'] * 1e-7
G = {g['orifice']: g for g in D['nozzle_groups']}
SPEC = {o: rosin_rammler(g['Dv10_um'] * 1e-6, g['Dv90_um'] * 1e-6) for o, g in G.items()}
PATTERNS = {'as flown (2 small : 1 large)': [0.078, 0.078, 0.125], 'all small (0.078)': [0.078], 'all large (0.125)': [0.125],
            'alternating': [0.078, 0.125], 'large at the tips': None}
COL = {0.078: 'tab:red', 0.125: 'tab:blue'}
FIG5 = np.array([[np.nan if v is None else v for v in row] for row in D['figure5']], float)

fig = plt.figure(figsize=(15, 7.8))
axd = fig.add_axes([0.06, 0.36, 0.52, 0.55])
axw = fig.add_axes([0.66, 0.64, 0.31, 0.27])
axs = fig.add_axes([0.66, 0.36, 0.31, 0.17])
s_w = Slider(fig.add_axes([0.10, 0.25, 0.36, 0.025]), 'crosswind (m/s)', 0, 8, valinit=I['wind_km_h'] / 3.6)
s_h = Slider(fig.add_axes([0.10, 0.21, 0.36, 0.025]), 'boom height (m)', 2, 10, valinit=I['flight_height_m'])
s_b = Slider(fig.add_axes([0.10, 0.17, 0.36, 0.025]), 'boom, % of span', 50, 90, valinit=75)
s_u = Slider(fig.add_axes([0.10, 0.13, 0.36, 0.025]), 'airspeed (m/s)', 50, 80, valinit=I['airspeed_km_h'] / 3.6)
rad = RadioButtons(fig.add_axes([0.52, 0.06, 0.20, 0.22]), list(PATTERNS))
chk = CheckButtons(fig.add_axes([0.76, 0.16, 0.09, 0.07]), ['wake'], [True])
btn = Button(fig.add_axes([0.76, 0.07, 0.09, 0.06]), 'run')


def draw(_=None):
    U, wind = s_u.val, (0.0, -s_w.val)
    pat = PATTERNS[rad.value_selected]
    y, orifice = layout(NNOZ, s_b.val / 100 * SPAN, pat or [0.078])
    if pat is None:                                   # large orifices on the outer fifth of each side
        orifice = np.where(np.abs(y) > 0.3 * s_b.val / 100 * SPAN, 0.125, 0.078)
    shares = area_flow_shares(orifice)
    flow = RATE * SWATH * U
    wake = PC.make_wake(SPAN, MASS, U, wind=wind) if chk.get_status()[0] else None
    r = spray_mixed(y, orifice, SPEC, flow, n_drops=N_DROPS, U=U, height_m=s_h.val, P_pa=I['pressure_kPa'] * 1e3, deflection_deg=0.0,
                    pass_length_m=100.0, wind=wind, T_a=273.15 + I['temp_C'], RH=I['RH_pct'] / 100.0, wake=wake, solids=0.01,
                    y_stop=-(SWATH + 130.0), **PC.flight_kwargs())
    band = (r['x'] >= 30) & (r['x'] < 70)
    s, w, g = -r['y'][band], r['w_tracer'][band], r['group'][band]       # metres downwind of the flight line
    edges = np.arange(-20.0, 90.0, 2.0); c = (edges[:-1] + edges[1:]) / 2
    axd.clear(); axw.clear(); axs.clear()
    tot = np.zeros(len(c))
    for o in sorted(shares):
        h = np.histogram(s[g == o], edges, weights=w[g == o])[0] / (2 * 40.0) / RATE * 100
        axd.fill_between(c, tot, tot + h, color=COL[o], alpha=.45, label=f'orifice {o}: {100 * shares[o]:.0f} % of the flow')
        tot += h
    axd.plot(c, tot, 'k', lw=1)
    axd.errorbar(SWATH + FIG5[:, 0], FIG5[:, 1], yerr=np.nan_to_num(FIG5[:, 2]), fmt='ko', ms=4, capsize=2, label='field means (Butts 2022), trial conditions only')
    axd.axvspan(-SWATH / 2, SWATH / 2, color='tab:green', alpha=.10, label='intended swath')
    axd.set_yscale('log'); axd.set_ylim(0.05, 400)
    axd.set_xlabel('metres downwind of the flight line'); axd.set_ylabel('deposit, % of the application rate')
    axd.legend(fontsize=8, loc='upper right'); axd.grid(alpha=.3, which='both')
    sprayed = w.sum() / max(r['fate']['landed'], 1e-9)
    lab, vals = ['in the swath', '0-30 m beyond', 'further, or aloft'], {}
    for o in sorted(shares):
        m = g == o; tot_o = sprayed * shares[o]
        a = w[m & (np.abs(s) <= SWATH / 2)].sum() / tot_o; b = w[m & (s > SWATH / 2) & (s <= SWATH / 2 + 30)].sum() / tot_o
        vals[o] = [100 * a, 100 * b, max(0.0, 100 * (1 - a - b - w[m & (s < -SWATH / 2)].sum() / tot_o))]
    x = np.arange(3); k = len(vals)
    for j, o in enumerate(sorted(vals)):
        axw.bar(x + (j - (k - 1) / 2) * 0.38, vals[o], 0.36, color=COL[o], label=f'orifice {o}')
    axw.set_xticks(x); axw.set_xticklabels(lab, fontsize=8); axw.set_ylabel('% of that nozzle size\'s spray'); axw.set_yscale('log'); axw.set_ylim(0.05, 150)
    axw.legend(fontsize=8); axw.grid(alpha=.3, axis='y', which='both'); axw.set_title('where each nozzle size\'s spray goes', fontsize=9)
    d = np.geomspace(30e-6, 1.5e-3, 200)
    for o in sorted(shares):
        axs.plot(1e6 * d, [rr_volume_below(SPEC[o], v) for v in d], color=COL[o])
    cm = composite({o: SPEC[o] for o in shares}, shares)
    axs.axvline(1e6 * cm['Dv50'], color='k', ls=':')
    axs.set_xscale('log'); axs.set_xlabel('drop diameter (um)'); axs.set_ylabel('volume below')
    axs.set_title(f"boom as a whole: Dv10 {1e6 * cm['Dv10']:.0f}, Dv50 {1e6 * cm['Dv50']:.0f}, Dv90 {1e6 * cm['Dv90']:.0f} um; "
                  f"{100 * cm['below_100um']:.1f} % under 100 um", fontsize=8.5)
    axs.grid(alpha=.3, which='both')
    fig.canvas.draw_idle()


btn.on_clicked(draw)
draw()
fig.suptitle('Chapter 25: mixed-nozzle boom on an Air Tractor 802A (70 L/ha, 21.9 m swath)', fontsize=12)
if '--snapshot' in sys.argv:
    fig.savefig(sys.argv[sys.argv.index('--snapshot') + 1], dpi=90)
else:
    plt.show()

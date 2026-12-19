"""
mavsim_python
    - Chapter 28c: eight field passes with rotary atomizers

    Card coverage across the flight line for the eight passes of Zhang et
    al. (2015): four of a PZL M-18B and four of a Thrush 510G, flown into the
    wind with Micronair AU-5000 rotary atomizers. Grey bars: the cards. Blue:
    the fixed spray model, moved sideways to the cards' centre (the crosswind
    is not known). Dashed: the model where it was simulated.

    Choose the pass and one of the cases run for the test (drop size, angle
    between flight and wind, number of atomizers): these appear at once from
    water_release/chap28c_results.json (run tools/test_rotary_patterns.py
    first). "run" simulates the pass afresh with the sliders' wind angle and
    median drop size; fine drops stay up for minutes, so it takes a minute
    or two.

    The paper gives no drop sizes and no atomizer positions; both are
    assumed. See water_release/chap28c_report.md for what passed and what
    did not.
"""
import os, sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, os.fspath(ROOT)); sys.path.insert(0, os.fspath(ROOT / 'tools'))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button, RadioButtons
import test_rotary_patterns as TR

RES = json.load(open(ROOT / 'water_release' / 'chap28c_results.json'))
P, S = TR.load()
IDS = list(RES['passes'])
CASES = {'median 200 um, 7.5 deg, ten units': 'primary|7.5|10', 'median 130 um': 'fine|7.5|10', 'median 300 um': 'coarse|7.5|10', 'flown straight into the wind': 'primary|0|10',
         '15 deg off the wind': 'primary|15|10', 'eight units': 'primary|7.5|8'}
TR.N = 20000

fig = plt.figure(figsize=(15, 8.5))
ax = fig.add_axes([0.24, 0.30, 0.72, 0.60])
r_pass = RadioButtons(fig.add_axes([0.02, 0.52, 0.17, 0.38]), [i.replace('_', ' pass ') for i in IDS])
r_case = RadioButtons(fig.add_axes([0.02, 0.18, 0.19, 0.30]), list(CASES))
s_ang = Slider(fig.add_axes([0.32, 0.17, 0.5, 0.025]), 'angle to the wind (deg)', 0, 30, valinit=7.5)
s_vmd = Slider(fig.add_axes([0.32, 0.12, 0.5, 0.025]), 'median drop size (um)', 100, 400, valinit=200)
b_run = Button(fig.add_axes([0.86, 0.12, 0.08, 0.075]), 'run')
note = fig.text(0.24, 0.04, '', fontsize=10)
custom = {}


def draw(_=None):
    pid = IDS[[i.replace('_', ' pass ') for i in IDS].index(r_pass.value_selected)]; R = RES['passes'][pid]
    y = np.array(R['stations']); cov = np.array(R['coverage'])
    ax.clear(); ax.bar(y, cov, width=2.2, color='0.75', label='cards: coverage (% of card area)')
    if pid in custom:
        M, run, lab = custom[pid]
    else:
        key = CASES[r_case.value_selected]; M = R['model'][key]; run = RES['runs'][f'{pid}|{key}']; lab = r_case.value_selected
    ax.plot(y, M['coverage_at_stations'], 'o-', color='tab:blue', label=f'model, moved to the cards\' centre ({lab})')
    raw = TR.at_stations(run, 'coverage', y); raw = raw / max(raw.sum(), 1e-12) * cov.sum()
    ax.plot(y, raw, ':', color='tab:blue', label='model where it was simulated (crosswind towards +)')
    ax.axvline(R['measured']['centroid_m'], color='k', ls='--', lw=0.8)
    ax.set_xlabel('across the flight line (m); the paper counts positive to the right of the aircraft'); ax.set_ylabel('coverage (%); model scaled to the same total'); ax.grid(alpha=.3); ax.legend(fontsize=9)
    ax.set_title(f"{R['aircraft']}, wind {R['wind_m_s']} m/s: width holding the middle 80 % of the coverage {R['measured']['w80_m']:.0f} m on the cards, {M['w80_m']:.0f} m in the model; "
                 f"correlation {M['shape_r']:.2f}", fontsize=10)
    note.set_text(f"cards' centre {R['measured']['centroid_m']:+.1f} m; model's centre as simulated {M['centroid_m']:+.1f} m. "
                  f"Variation of the deposit inside the paper's swath: {R['measured']['deposition_cv_pct']:.0f} % on the cards, {M['cv_volume_in_swath_pct']:.0f} % in the model.")
    fig.canvas.draw_idle()


def run(_):
    pid = IDS[[i.replace('_', ' pass ') for i in IDS].index(r_pass.value_selected)]; p = P[pid]; R = RES['passes'][pid]
    note.set_text('simulating...'); fig.canvas.draw(); fig.canvas.flush_events()
    v = s_vmd.val
    r = TR.one(float(p['wingspan_m']), TR.MASS[p['aircraft']], float(p['speed_km_h']) / 3.6, float(p['flight_height_m']) - 0.6, float(p['weather_wind_m_s']), s_ang.val,
               (0.5 * v, 1.6 * v), 10, float(p['weather_temp_C']), float(p['weather_rh_pct']), float(p['flow_L_min']))
    y = np.array(R['stations']); cov = np.array(R['coverage']); yy = np.array(r['y']); cc = np.array(r['coverage'])
    free = TR.at_stations(r, 'coverage', y); shift = R['measured']['centroid_m'] - TR.centroid(y, free)
    al = TR.at_stations(r, 'coverage', y, shift); alv = TR.at_stations(r, 'volume', y, shift)
    a, b = R['measured']['swath_interval_m']; ins = (y >= a) & (y <= b)
    custom[pid] = (dict(centroid_m=TR.centroid(yy, cc), w80_m=TR.w80(yy, cc, 0.5), shape_r=float(np.corrcoef(al, cov)[0, 1]), coverage_at_stations=(al / al.sum() * cov.sum()).tolist(),
                        cv_volume_in_swath_pct=float(100 * alv[ins].std(ddof=1) / alv[ins].mean())), r, f'your run: {v:.0f} um, {s_ang.val:.1f} deg')
    draw()


def pick(_):
    custom.clear(); draw()


r_pass.on_clicked(pick); r_case.on_clicked(pick); b_run.on_clicked(run)
if __name__ == '__main__':
    draw(); plt.show()

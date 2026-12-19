"""Chapter 28b, flow explorer: boom flow on two real aircraft, measured against predicted, with sliders on the model.

    python launch_files/chap28b/mavsim_chap28b_sliders.py

Pick the aircraft (2024: the one the model was built on; 2018: the test) and
a spray window. Black dots: the flow the recorder reports. Grey: the flow it
asks for. Blue: the model. The sliders start at the frozen values; move them
to see what each one does. "frozen" puts them back. The numbers at the top
are the errors over the whole record with the sliders as they stand.
"""
import json, os, sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, RadioButtons, Button
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, '..', '..'); sys.path.insert(0, ROOT)
from water_release import flight_log as FL, flow_model as FM
A = os.path.join(ROOT, 'water_release', 'agri', 'chap28')
P0 = json.load(open(os.path.join(ROOT, 'water_release', 'chap28b_plan.json')))['frozen_parameters']
RECS = {'2024 (built on)': 'WPR24FA201_AT502B', '2018 (test)': 'CEN18FA339_AT502B'}
LOGS = {k: FL.read(os.path.join(A, f'flow_inputs_{v}.csv'), os.path.join(A, f'flow_responses_{v}.csv')) for k, v in RECS.items()}
WS = {k: [w for w in FM.windows(L) if not FM.zero_interval(L, w)] for k, L in LOGS.items()}

fig = plt.figure(figsize=(13, 7.5)); ax = fig.add_axes([0.07, 0.42, 0.66, 0.48])
radio = RadioButtons(fig.add_axes([0.77, 0.70, 0.2, 0.2]), list(RECS))
s_w = Slider(fig.add_axes([0.10, 0.30, 0.6, 0.025]), 'window', 1, 53, valinit=1, valstep=1)
spec = [('gain', 0.9, 1.1), ('d_on', -0.1, 0.5), ('d_off', -0.1, 0.5), ('tau', 0.0, 0.5), ('A', 0.0, 1.5)]
sl = {k: Slider(fig.add_axes([0.10, 0.23 - 0.04 * i, 0.6, 0.025]), k, lo, hi, valinit=P0[k]) for i, (k, lo, hi) in enumerate(spec)}
b_reset = Button(fig.add_axes([0.77, 0.07, 0.1, 0.05]), 'frozen')
txt = fig.text(0.77, 0.62, '', va='top', fontsize=9, family='monospace')


def draw(_=None):
    name = radio.value_selected; L = LOGS[name]; ws = WS[name]
    k = int(min(s_w.val, len(ws))) - 1; w = ws[k]
    p = dict(P0, **{key: s.val for key, s in sl.items()})
    r = w['rows']; t = L['t'][r] - w['events'][0][0]
    ax.clear()
    ax.plot(t, L['required_L_min'][r], color='0.6', label='required')
    ax.plot(t, L['applied_L_min'][r], 'ko', ms=4, label='reported applied')
    ax.plot(t, FM.predict_window(L, w, FM.CH27), color='tab:green', lw=1, ls='--', label='chapter 27 lag')
    ax.plot(t, FM.predict_window(L, w, p), color='tab:blue', lw=1.6, label='model')
    ax.set_xlabel('s after the spray flag goes on'); ax.set_ylabel('L/min'); ax.grid(alpha=.3); ax.legend(loc='lower center', ncol=4, fontsize=8)
    ax.set_title(f'{name}: window {k + 1} of {len(ws)}')
    s = FM.score(L, p, ws=ws); c = FM.score(L, FM.CH27, ws=ws)
    txt.set_text(f"whole record, these sliders\n RMS      {s['rms_pct']:5.1f} %\n start-up {s['rms_startup_pct']:5.1f} %\n shut-off {s['rms_shutoff_pct']:5.1f} %\n steady   {s['steady_mean_abs_pct']:5.1f} %\n volume  {s['volume_total_pct']:+5.1f} %\n\nchapter 27 lag\n RMS      {c['rms_pct']:5.1f} %\n\nRMS is a share of the\nsteady flow ({s['steady_flow_L_min']:.0f} L/min)")
    fig.canvas.draw_idle()


def reset(_):
    for key, s in sl.items():
        s.set_val(P0[key])


radio.on_clicked(draw); s_w.on_changed(draw); b_reset.on_clicked(reset)
for s in sl.values():
    s.on_changed(draw)
draw()
if __name__ == '__main__':
    plt.show()

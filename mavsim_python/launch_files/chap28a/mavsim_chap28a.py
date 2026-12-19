"""Chapter 28a demo: replay of three real spray flights from their recorders.

    python3 launch_files/chap28a/mavsim_chap28a.py

Choose the aircraft, drag the time slider or press play. Green on the ground:
where the recorder says the spray was on, one lane wide. The aircraft marker is
yellow while spraying. Drag the 3D view to turn it. Right: ground speed, altitude
relative to the middle of the spraying, and the spray flag (for the 502B also
the flow asked for and reported).

Positions are metres from the middle of the track; no place, date or time is
stored. Heights are drawn 6 times larger than distances, and the ground is
placed 3 m under the lowest spraying because height above ground was not recorded.
"""
import os, sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, RadioButtons, Button
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import replay_common as RC

T = {k: RC.load(k) for k in RC.NAMES}
fig = plt.figure(figsize=(14, 8))
ax = fig.add_axes([0.0, 0.12, 0.62, 0.86], projection='3d')
a_v = fig.add_axes([0.68, 0.70, 0.29, 0.22]); a_z = fig.add_axes([0.68, 0.42, 0.29, 0.22]); a_s = fig.add_axes([0.68, 0.14, 0.29, 0.22])
radio = RadioButtons(fig.add_axes([0.01, 0.80, 0.14, 0.16]), list(RC.NAMES.values()))
s_t = Slider(fig.add_axes([0.10, 0.05, 0.48, 0.03]), 'time (s)', 0, 1, valinit=0)
b_play = Button(fig.add_axes([0.62, 0.045, 0.05, 0.04]), 'play')
state = dict(name='at802', playing=False, lim=None)
head = fig.text(0.17, 0.95, '', fontsize=11)


def draw(_=None):
    R = T[state['name']]; i = int(np.searchsorted(R['t'], s_t.val).clip(0, len(R['t']) - 1))
    az, el = ax.azim, ax.elev
    RC.draw(ax, R, i, RC.field_lim(R, i), dark=False); ax.view_init(elev=el, azim=az)
    w = (R['t'] > R['t'][i] - 120) & (R['t'] <= R['t'][i] + 5)
    for a, y, lab in ((a_v, R['v'], 'ground speed (m/s)'), (a_z, R['z'], 'altitude, relative (m)')):
        a.clear(); a.plot(R['t'][w], y[w], color='tab:blue', lw=1); a.axvline(R['t'][i], color='k', lw=.6); a.set_ylabel(lab, fontsize=8); a.grid(alpha=.3)
        a.fill_between(R['t'][w], *a.get_ylim(), where=R['on'][w] == 1, color='tab:green', alpha=.15, step='mid')
    a_s.clear()
    if 'applied' in R:
        a_s.plot(R['t'][w], R['required'][w], color='0.5', lw=1, label='asked for'); a_s.plot(R['t'][w], R['applied'][w], color='tab:orange', lw=1, label='reported'); a_s.legend(fontsize=7); a_s.set_ylabel('flow (L/min)', fontsize=8)
    else:
        a_s.step(R['t'][w], R['on'][w], color='tab:green', where='post'); a_s.set_ylabel('spray flag', fontsize=8); a_s.set_ylim(-0.1, 1.1)
    a_s.axvline(R['t'][i], color='k', lw=.6); a_s.set_xlabel('s'); a_s.grid(alpha=.3)
    done = sum(1 for a, c in R['runs'] if c <= i)
    head.set_text(f"{RC.NAMES[state['name']]}   {R['v'][i]:.0f} m/s   spray {'ON' if R['on'][i] else 'off'}   runs finished {done}   covered {R['area_ha'][i]:.0f} ha")
    fig.canvas.draw_idle()


def pick(label):
    state['name'] = [k for k, v in RC.NAMES.items() if v == label][0]; state['lim'] = None
    R = T[state['name']]; s_t.valmax = R['t'][-1]; s_t.ax.set_xlim(0, R['t'][-1]); s_t.set_val(0)


def tick():
    if state['playing']:
        R = T[state['name']]; s_t.set_val((s_t.val + 4.0) % R['t'][-1])


def toggle(_):
    state['playing'] = not state['playing']; b_play.label.set_text('pause' if state['playing'] else 'play')


radio.on_clicked(pick); s_t.on_changed(draw); b_play.on_clicked(toggle)
timer = fig.canvas.new_timer(interval=80); timer.add_callback(tick); timer.start()
ax.view_init(elev=32, azim=-60); pick('Air Tractor 802'); s_t.set_val(900)
if __name__ == '__main__':
    plt.show()

"""Chapter 28a video: three real spray flights replayed from their recorders.

    python3 launch_files/chap28a/record_chap28a_video.py out.mp4
"""
import os, subprocess, sys
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import replay_common as RC

FPS = 24; SPEED = 30.0; SEG_S = 22.0; BG = '#0b1220'; FG = '#e8eef7'; DIM = '#aab7cf'
plt.rcParams.update({'figure.facecolor': BG, 'axes.facecolor': '#111a2c', 'axes.edgecolor': '#5b6b85', 'text.color': FG, 'axes.labelcolor': DIM,
                     'xtick.color': DIM, 'ytick.color': DIM, 'font.size': 11, 'grid.color': '#2a3650'})
fig = plt.figure(figsize=(12.8, 7.2), dpi=100)
out = sys.argv[1] if len(sys.argv) > 1 else 'chap28a_replay.mp4'
ff = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgba', '-s', '1280x720', '-r', str(FPS), '-i', '-', '-pix_fmt', 'yuv420p', '-crf', '21', out], stdin=subprocess.PIPE)


def emit(n=1):
    fig.canvas.draw(); buf = bytes(fig.canvas.buffer_rgba())
    for _ in range(n):
        ff.stdin.write(buf)


def card(lines, secs):
    fig.clear()
    for i, (txt, size, col) in enumerate(lines):
        fig.text(0.5, 0.70 - 0.1 * i, txt, ha='center', fontsize=size, color=col)
    emit(int(secs * FPS))


def best_start(T, span):
    """the stretch of this length, inside one block, with the most spraying"""
    best = (-1, 0.0)
    for t0 in np.arange(T['t'][0], T['t'][-1] - span, 30.0):
        m = (T['t'] >= t0) & (T['t'] <= t0 + span)
        if m.sum() < 10 or T['block'][m][0] != T['block'][m][-1]: continue
        score = np.sum(np.diff(T['t'][m]) * (T['on'][m][1:] == 1))
        if score > best[0]: best = (score, t0)
    return best[1]


def segment(name, note):
    T = RC.load(name); span = SEG_S * SPEED; t0 = best_start(T, span)
    mid = int(np.searchsorted(T['t'], t0 + span / 2)); lim = RC.field_lim(T, mid, window_s=span / 2)
    n = int(SEG_S * FPS)
    for f in range(n):
        now = t0 + span * f / (n - 1); i = int(np.searchsorted(T['t'], now).clip(0, len(T['t']) - 1))
        fig.clear()
        ax = fig.add_axes([-0.06, -0.02, 0.76, 0.92], projection='3d'); ax.set_facecolor(BG)
        for a in (ax.xaxis, ax.yaxis, ax.zaxis):
            a.set_pane_color((0.07, 0.10, 0.17, 1.0)); a.line.set_color('#5b6b85')
        ax.grid(False)
        RC.draw(ax, T, i, lim, trail_s=75.0, azim=-60 + 50 * f / n)
        ax.tick_params(labelsize=7, colors=DIM)
        w = (T['t'] > now - 150) & (T['t'] <= now)
        panels = [('ground speed (m/s)', T['v'], '#4aa3ff'), ('altitude relative to spraying height (m)', T['z'], '#c792ea')]
        for k, (lab, y, col) in enumerate(panels):
            a = fig.add_axes([0.72, 0.60 - 0.25 * k, 0.25, 0.17]); a.plot(T['t'][w] - now, y[w], color=col, lw=1.4)
            lo, hi = np.nanmin(y[w]), np.nanmax(y[w]); a.fill_between(T['t'][w] - now, lo, hi, where=T['on'][w] == 1, color='#35c46a', alpha=.22, step='mid')
            a.set_xlim(-150, 0); a.set_title(lab, fontsize=10, color=DIM, loc='left'); a.grid(alpha=.6); a.tick_params(labelsize=8)
        a = fig.add_axes([0.72, 0.10, 0.25, 0.17])
        if 'applied' in T:
            a.plot(T['t'][w] - now, T['required'][w], color='#7d8aa3', lw=1.2); a.plot(T['t'][w] - now, T['applied'][w], color='#ffd166', lw=1.2)
            a.set_title('boom flow: asked for (grey), reported (yellow), L/min', fontsize=10, color=DIM, loc='left')
        else:
            a.fill_between(T['t'][w] - now, 0, T['on'][w], color='#35c46a', step='post', alpha=.8); a.set_ylim(0, 1.3); a.set_yticks([])
            a.set_title('spray on', fontsize=10, color=DIM, loc='left')
        a.set_xlim(-150, 0); a.grid(alpha=.6); a.tick_params(labelsize=8); a.set_xlabel('seconds before now', fontsize=9)
        done = sum(1 for s, c in T['runs'] if T['t'][s] >= t0 and c <= i)
        fig.text(0.04, 0.93, RC.NAMES[name], fontsize=22, weight='bold'); fig.text(0.04, 0.885, note, fontsize=12, color=DIM)
        fig.text(0.72, 0.93, f"{T['v'][i]:.0f} m/s", fontsize=20, weight='bold'); fig.text(0.72, 0.885, f"{T['v'][i] * 3.6:.0f} km/h", fontsize=11, color=DIM)
        fig.text(0.83, 0.93, 'SPRAY ON' if T['on'][i] else 'spray off', fontsize=16, weight='bold', color='#35c46a' if T['on'][i] else '#5b6b85')
        fig.text(0.83, 0.885, f"runs {done}  ·  {T['area_ha'][i] - T['area_ha'][int(np.searchsorted(T['t'], t0))]:.0f} ha", fontsize=11, color=DIM)
        fig.text(0.04, 0.03, f"replayed {SPEED:.0f} x faster than flown  ·  heights drawn {RC.ZX:.0f} x larger  ·  height above ground was not recorded", fontsize=9, color='#7d8aa3')
        emit()


C = RC.CHECKS
card([('Real spray flights, replayed from their recorders', 28, FG), ('Three Air Tractor aircraft · public recorder logs · spraying work only', 16, DIM),
      ('Green: where the recorder says the spray was on, one lane wide', 14, DIM)], 3.5)
segment('at802', 'one fix a second · gold outlines: the aircraft\'s own application map')
segment('at402b', 'the aircraft type of chapter 27 · spray flag and track only')
segment('at502b', 'five fixes a second while spraying · with the flow the controller asked for and reported')
fig.clear(); fig.text(0.05, 0.90, 'What the recorders agree on', fontsize=24, weight='bold')
rows = [('All seven recorder tables read', '83,849 rows, every published count reproduced', True),
        ('Speed and direction rebuild the track', f"error {C['at402b']['R1_median_error_pct']:.1f} % and {C['at502b']['R1_median_error_pct']:.1f} % of a run; {C['at802']['R1_median_error_pct']:.1f} % on the one-fix-a-second log (limit 2 %)", False),
        ('Lane spacing against the application map', f"{C['at802']['R2_lane_spacing_median_m']:.1f} m flown, {24.4} m on the map", C['pass']['R2_lane_spacing_at802']),
        ('Ground covered against the application map', f"{C['at802']['R3_footprint']['swept_area_ha']:.0f} ha rebuilt, {C['at802']['R3_footprint']['map_area_ha']:.0f} ha on the map", None)]
for i, (a, b, ok) in enumerate(rows):
    fig.text(0.07, 0.74 - 0.13 * i, a, fontsize=17); fig.text(0.07, 0.69 - 0.13 * i, b, fontsize=12, color=DIM)
    fig.text(0.93, 0.74 - 0.13 * i, {True: 'met', False: 'met for 2 of 3', None: 'reported'}[ok], fontsize=15, ha='right', weight='bold', color={True: '#6ee7a0', False: '#ffd166', None: DIM}[ok])
fig.text(0.07, 0.14, 'This checks the importer and the timing. It does not test the aircraft model,\nthe height above the crop, or what reached the ground.', fontsize=13, color=DIM)
emit(int(8 * FPS))
ff.stdin.close(); ff.wait()

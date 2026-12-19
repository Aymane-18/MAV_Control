"""Chapter 28b video: the flow model built on one aircraft, tested on another.

    python3 launch_files/chap28b/record_chap28b_video.py out.mp4

Needs water_release/chap28b_results.json (tools/test_flow_transfer.py).
"""
import json, os, subprocess, sys
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, '..', '..'); sys.path.insert(0, ROOT)
from water_release import flight_log as FL, flow_model as FM
A = os.path.join(ROOT, 'water_release', 'agri', 'chap28')
RES = json.load(open(os.path.join(ROOT, 'water_release', 'chap28b_results.json')))
P = RES['plan']['frozen_parameters']
load = lambda rec: FL.read(os.path.join(A, f'flow_inputs_{rec}.csv'), os.path.join(A, f'flow_responses_{rec}.csv'))
L24, L18 = load('WPR24FA201_AT502B'), load('CEN18FA339_AT502B')
W24 = [w for w in FM.windows(L24) if not FM.zero_interval(L24, w)]; W18 = FM.windows(L18)
FPS = 24; BG = '#0b1220'; FG = '#e8eef7'
plt.rcParams.update({'figure.facecolor': BG, 'axes.facecolor': '#111a2c', 'axes.edgecolor': '#5b6b85', 'text.color': FG, 'axes.labelcolor': FG,
                     'xtick.color': FG, 'ytick.color': FG, 'font.size': 13, 'grid.color': '#2a3650'})
fig = plt.figure(figsize=(12.8, 7.2), dpi=100)
out = sys.argv[1] if len(sys.argv) > 1 else 'chap28b_flow.mp4'
ff = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgba', '-s', '1280x720', '-r', str(FPS), '-i', '-',
                       '-pix_fmt', 'yuv420p', '-crf', '20', out], stdin=subprocess.PIPE)


def emit(n=1):
    fig.canvas.draw(); buf = bytes(fig.canvas.buffer_rgba())
    for _ in range(n):
        ff.stdin.write(buf)


def card(lines, secs):
    fig.clear()
    for i, (txt, size, col) in enumerate(lines):
        fig.text(0.5, 0.68 - 0.11 * i, txt, ha='center', fontsize=size, color=col)
    emit(int(secs * FPS))


def window(L, w, title, sub, secs, show_zoom=True):
    r = w['rows']; t0 = w['events'][0][0]; t = L['t'][r] - t0
    req, app, pr = L['required_L_min'][r], L['applied_L_min'][r], FM.predict_window(L, w, P)
    n = int(secs * FPS); hold = int(0.8 * FPS)
    for f in range(n + hold):
        now = t[0] + (t[-1] - t[0]) * min(1.0, f / (n - 1))
        m = t <= now
        fig.clear()
        ax = fig.add_axes([0.08, 0.14, 0.56, 0.66]); az = fig.add_axes([0.71, 0.14, 0.26, 0.66])
        for a_, lim in ((ax, (t[0], t[-1])), (az, (-0.6, 2.2))):
            a_.plot(t, req, color='#7d8aa3', lw=1.2, label='flow asked for')
            a_.plot(t[m], pr[m], color='#4aa3ff', lw=2.2, label='model')
            a_.plot(t[m], app[m], 'o', color='#ffd166', ms=5 if a_ is ax else 7, label='flow reported by the recorder')
            a_.set_xlim(*lim); a_.set_ylim(-20, max(req.max(), app.max()) * 1.12); a_.grid(alpha=.6)
        ax.axvline(min(now, t[-1]), color='#ffffff', lw=0.6, alpha=.5)
        ax.set_xlabel('seconds after the spray is switched on'); ax.set_ylabel('boom flow (L/min)'); ax.legend(loc='lower center', ncol=3, fontsize=10, frameon=False)
        az.set_title('the first two seconds', fontsize=12); az.set_xlabel('seconds')
        fig.text(0.05, 0.93, title, fontsize=20, weight='bold'); fig.text(0.05, 0.87, sub, fontsize=13, color='#aab7cf')
        emit()


s18, s24 = RES['test_2018'], RES['development_2024']
card([('One flow model, two aircraft', 30, FG), ('Air Tractor 502B spray recorders, 2024 and 2018', 18, '#aab7cf'),
      ('Built on the first aircraft. Frozen. Then tested on the second.', 16, '#aab7cf')], 3.5)
for k in (3, 6, 21):
    window(L24, W24[k], 'Aircraft 1 (2024): where the model was built', f'spray run {k + 1} of {len(W24)}  ·  the model follows the flow through start, steady spraying and shut-off', 3.5)
card([('Model frozen', 30, '#4aa3ff'), ('Nothing is changed from here on.', 18, FG), ('Now a different aircraft, a different recorder, six years earlier.', 16, '#aab7cf')], 3.0)
for k in range(len(W18)):
    window(L18, W18[k], 'Aircraft 2 (2018): the test', f'spray run {k + 1} of {len(W18)}  ·  volume error {s18["frozen"]["volume_window_pct"][k]:+.1f} %', 2.6)

fig.clear(); ax = fig.add_axes([0.08, 0.16, 0.50, 0.62])
names = ['frozen', 'chapter_27_lag', 'instant']; x = np.arange(3)
ax.bar(x - 0.2, [s24[m]['rms_pct'] for m in names], 0.4, color='#5b6b85', label='aircraft 1 (built on)')
ax.bar(x + 0.2, [s18[m]['rms_pct'] for m in names], 0.4, color='#4aa3ff', label='aircraft 2 (test)')
ax.axhline(12.1, color='#ff6b6b', ls='--', lw=1.2); ax.text(-0.45, 12.5, 'limit set beforehand', color='#ff6b6b', fontsize=10, ha='left'); ax.set_xlim(-0.5, 2.5)
ax.set_xticks(x); ax.set_xticklabels(['this model', 'chapter 27 lag', 'flow asked for,\nswitched on and off']); ax.set_ylabel('error, % of steady flow'); ax.legend(frameon=False, fontsize=11); ax.grid(alpha=.6, axis='y')
fig.text(0.05, 0.93, 'Result on the second aircraft', fontsize=20, weight='bold')
ok = lambda b: ('met', '#6ee7a0') if b else ('not met', '#ff6b6b')
rows = [('Better than both simpler models', RES['pass']['P1_beats_baselines'], f'{s18["frozen"]["rms_pct"]:.1f} % against {s18["chapter_27_lag"]["rms_pct"]:.1f} and {s18["instant"]["rms_pct"]:.1f} %'),
        ('Error within 1.5 x the first aircraft', RES['pass']['P2_transfers'], f'{s18["frozen"]["rms_pct"]:.1f} % against a limit of 12.1 %'),
        ('Volume sprayed', RES['pass']['P3_volume'], f'{s18["frozen"]["volume_total_pct"]:+.1f} % in total'),
        ('Steady spraying', RES['pass']['P4_steady'], f'{s18["frozen"]["steady_mean_abs_pct"]:.1f} % mean error')]
for i, (name, b, det) in enumerate(rows):
    v, c = ok(b)
    fig.text(0.63, 0.72 - 0.13 * i, name, fontsize=14); fig.text(0.63, 0.675 - 0.13 * i, det, fontsize=11, color='#aab7cf'); fig.text(0.955, 0.72 - 0.13 * i, v, fontsize=14, color=c, ha='right', weight='bold')
fig.text(0.63, 0.17, 'Start-up is slower on the second aircraft than the\nmodel expects. Volume and steady flow carry over.\nNothing here measures spray on the ground.', fontsize=11, color='#aab7cf')
emit(int(8 * FPS))
ff.stdin.close(); ff.wait()

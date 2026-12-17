"""
patchiness_tables_chap22
    - chapter 22c, secondary parts of water_release/chap22c_patchiness_plan.json
      (run after tools/patchiness_chap22.py):
        1. what the tables' "line length" is: maps whose conditions match a
           table row, total length T against longest run R
        2. second look at the table rows (already used, so not a clean test):
           the frozen chap22b smooth model, with and without the patchiness
           fitted on the maps
      Appends the chapter 22c section to water_release/chap22_report.md and
      writes water_release/chap22_patchiness.png.

    usage: python tools/patchiness_tables_chap22.py
"""
import sys, json
from pathlib import Path
import numpy as np
from scipy.special import ndtr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from water_release.ground_pattern import predict_row_fast, rows_of, _grid, KN, Q_REF, U_REF
from patchiness_chap22 import load_maps, envelope, unit_field, quantise, profile_stats, LEVELS, SCORED

WR = Path(__file__).resolve().parents[1] / 'water_release'
res = json.load(open(WR / 'chap22c_patchiness.json'))
fit = res['fitted']
model = json.load(open(WR / 'chap22b_model.json'))
P22 = model['params']
logerr = lambda p, m: np.log((p + 10.0) / (m + 10.0))


def runs(depth_row_profile, n_c, dx=5.0):
    on = depth_row_profile >= n_c
    if not on.any():
        return 0.0, 0.0
    d = np.diff(np.concatenate(([0], on.astype(int), [0])))
    r = (np.flatnonzero(d == -1) - np.flatnonzero(d == 1)) * dx
    return float(on.sum() * dx), float(r.max())


# ------------------------------------------------ 1. what the tables measure
maps, dup = load_maps()
MATCH = [  # (report, page, table rows {coverage: length}, why the map matches the row)
    ('0057-2850-MTDC', 4, {0.5: 2455, 1.0: 2112}, 'Air Crane water map at 75 gal/s; the 0.5 and 1.0 rows are at 75 gal/s'),
    ('0057-2834-MTDC', 4, {0.5: 366, 2.0: 266, 4.0: 223}, 'Dromader Melex map at 80 ft; these rows are at 80 ft'),
    ('0057-2852-MTDC', 3, {0.5: 1604, 1.0: 1075}, 'Snow map at setting 0.5; these rows are at the lowest flow (77 gal/s), assumed to be setting 0.5'),
]
defn = []
for rep, pg, rows, why in MATCH:
    m = [m for m in maps if m['report'] == rep and m['page'] == pg][0]
    prof = m['depth'].max(axis=0)
    for c, L in rows.items():
        T, R = runs(prof, int(np.searchsorted(LEVELS, c)) + 1)
        defn.append(dict(report=rep, page=pg, coverage=c, table=L, T=T, R=R, why=why))
eT = [abs(np.log((d['T'] + 10) / (d['table'] + 10))) for d in defn]
eR = [abs(np.log((d['R'] + 10) / (d['table'] + 10))) for d in defn]
use = 'T' if np.median(eT) <= np.median(eR) else 'R'
print(f'table definition: median |ln ratio| T {np.median(eT):.2f}, R {np.median(eR):.2f} -> use {use}')


# ------------------------------------------------ 2. table rows, smooth vs patchy
def field(U, V, q, h, dx=5.0, dy=2.0):
    sw = max(P22['a'] + P22['b'] * h, 1.0) * (q / Q_REF) ** P22['beta'] * (U / U_REF) ** P22['gamma']
    sx = P22['k'] * sw
    ell = U * V / q
    x = np.arange(-4 * sx, ell + 4 * sx, dx)
    y = np.arange(-4 * sw, 4 * sw + dy, dy)
    lam = q / U
    return (100.0 * lam / (np.sqrt(2 * np.pi) * sw) * np.exp(-0.5 * (y[:, None] / sw) ** 2)
            * (ndtr(x / sx) - ndtr((x - ell) / sx))[None, :])


def patchy_length(c, cov, n_real, seed):
    n_c = int(np.searchsorted(LEVELS, c)) + 1
    out = []
    for r in range(n_real):
        rng = np.random.default_rng(seed + r)
        xi = unit_field(cov.shape, fit['Lx_ft'], fit['Ly_ft'], rng)
        d = quantise(cov * np.exp(fit['sigma'] * xi - 0.5 * fit['sigma'] ** 2))
        T, R = runs(d.max(axis=0), n_c)
        out.append(T if use == 'T' else R)
    return float(np.mean(out))


def predict_patchy(ac, row, n=3, n_real=4, seed=11):
    r = dict(zip(ac['columns'], row))
    c = r['coverage']
    q = r.get('flow_gps', ac.get('flow_gps'))
    if r.get('height_ft') is not None:
        hs = _grid(r['height_ft'])
    elif isinstance(ac['height_ft'], list):
        hs = _grid(ac['height_ft'], n)
    else:
        hs = _grid(ac['height_range_ft'], n)
    Us = _grid(r['airspeed_kn'] if r.get('airspeed_kn') is not None else ac['airspeed_kn'], n) * KN
    Vs = _grid(ac['volume_gal'], 3); qs = _grid(q, 3)
    best = 0.0
    for U in Us:
        for V in Vs:
            for qq in qs:
                for h in hs:
                    best = max(best, patchy_length(c, field(U, V, qq, h), n_real, seed))
    return best


sets = {}
for name, fn in (('chapter 22 rows (44)', 'airtanker_drop_tests.json'), ('unseen rows (31)', 'airtanker_drop_tests_unseen.json')):
    data = json.load(open(WR / fn))
    rows = rows_of(data, list(data['aircraft']))
    meas = np.array([L for *_, L in rows], float)
    smooth = np.array([predict_row_fast(ac, row, P22, n=3) for _, ac, row, _, _ in rows])
    patchy = np.array([predict_patchy(ac, row) for _, ac, row, _, _ in rows])
    sets[name] = dict(rows=rows, meas=meas, smooth=smooth, patchy=patchy)
    print(name, 'done', flush=True)


def score(p, m):
    nz = m > 0
    e = np.abs(logerr(p[nz], m[nz]))
    return dict(median_rel=float(np.median(np.abs(p[nz] - m[nz]) / m[nz])), within2=float(np.mean(e < np.log(2))),
                rms_log=float(np.sqrt(np.mean(e ** 2))))


# ------------------------------------------------ figure
fig = plt.figure(figsize=(16, 11))
gs = fig.add_gridspec(3, 3, height_ratios=[1, 1, 1.15])
ex = [m for m in maps if m['report'] == '0057-2852-MTDC' and m['page'] == 3][0]
env = envelope(ex['depth'])
rng = np.random.default_rng(5)
sim = quantise(env * np.exp(fit['sigma'] * unit_field(env.shape, fit['Lx_ft'], fit['Ly_ft'], rng) - 0.5 * fit['sigma'] ** 2))
cols = np.flatnonzero(ex['depth'].max(axis=0) > 0)
rows_ = np.flatnonzero(ex['depth'].max(axis=1) > 0)
cs, rs = slice(max(cols.min() - 20, 0), cols.max() + 20), slice(max(rows_.min() - 8, 0), rows_.max() + 8)
ext = [cs.start * 5, cs.stop * 5, rs.start * 2, rs.stop * 2]
for k, (img, ttl) in enumerate(((ex['depth'], 'measured (report map, digitised)'), (quantise(env), 'smooth cloud of the same size and volume'),
                                (sim, f"one patchy realisation (sigma {fit['sigma']}, Lx {fit['Lx_ft']} ft, Ly {fit['Ly_ft']} ft)"))):
    ax = fig.add_subplot(gs[0, :]) if False else fig.add_axes([0.05, 0.86 - 0.075 * k, 0.9, 0.065])
    ax.imshow(img[rs, cs], origin='lower', aspect='auto', cmap='turbo', vmin=0, vmax=8, extent=ext, interpolation='nearest')
    ax.set_yticks([]); ax.text(0.005, 0.8, ttl, transform=ax.transAxes, fontsize=8, color='w')
    if k < 2:
        ax.set_xticks([])
    else:
        ax.set_xlabel('along track (ft)')
fig.text(0.05, 0.935, 'Snow Air Tractor, setting 0.5, 85 kn, 46 ft (report 0057-2852, Figure 2): colour = contour level reached', fontsize=9)
obs = res['observed']
ax = fig.add_axes([0.06, 0.38, 0.26, 0.24])
for mat, mk in (('water', 'o'), ('unspecified', 's'), ('gum-thickened retardant', '^'), ('foam', 'D')):
    x = [d['level'] for d in obs if d['material'] == mat]; yv = [d['N'] for d in obs if d['material'] == mat]
    ax.plot(np.array(x) * np.exp(np.random.default_rng(1).normal(0, .06, len(x))), yv, mk, alpha=.6, label=mat)
ax.set_xscale('log'); ax.set_xlabel('coverage level'); ax.set_ylabel('pieces along the track (N)'); ax.legend(fontsize=7); ax.grid(alpha=.3)
ax.set_title('measured maps: how many pieces', fontsize=9)
ax = fig.add_axes([0.38, 0.38, 0.26, 0.24])
cases = res['test']['cases']
lv = sorted(set(c['level'] for c in cases))
for j, c in enumerate(cases):
    x = lv.index(c['level']) + (j % 9 - 4) * 0.05
    ax.plot([x, x], [c['N_lo'], c['N_hi']], '-', color='tab:blue', alpha=.5)
    ax.plot(x, c['N_obs'], 'k.', ms=6)
    ax.plot(x, c['N_smooth'], 'x', color='tab:red', ms=4)
ax.set_xticks(range(len(lv))); ax.set_xticklabels([str(v) for v in lv]); ax.set_xlabel('coverage level')
ax.set_ylabel('N'); ax.grid(alpha=.3)
ax.set_title(f"test maps: measured (dots), patchy 80% range (bars), smooth (x)\ncoverage {100 * res['test']['N_interval_coverage']:.0f} %", fontsize=9)
ax = fig.add_axes([0.70, 0.38, 0.27, 0.24])
ax.plot([d['table'] for d in defn], [d['T'] for d in defn], 'o', label='total length T')
ax.plot([d['table'] for d in defn], [d['R'] for d in defn], 's', label='longest piece R')
mx = max(d['table'] for d in defn) * 1.1
ax.plot([0, mx], [0, mx], 'k:', lw=1); ax.set_xlabel('table line length (ft)'); ax.set_ylabel('from the matching map (ft)')
ax.legend(fontsize=7); ax.grid(alpha=.3); ax.set_title('what the tables measure', fontsize=9)
for k, (name, s) in enumerate(sets.items()):
    ax = fig.add_axes([0.06 + 0.47 * k, 0.05, 0.42, 0.25])
    m = s['meas']
    ax.loglog(m + 10, s['smooth'] + 10, 'o', alpha=.6, label='smooth (chap22b)')
    ax.loglog(m + 10, s['patchy'] + 10, '^', alpha=.6, label='smooth + patchiness')
    lim = [10, 5000]
    ax.plot(lim, lim, 'k:'); ax.plot(lim, [2 * v for v in lim], 'k:', lw=.5); ax.plot(lim, [v / 2 for v in lim], 'k:', lw=.5)
    ax.set_xlabel('measured line length + 10 ft'); ax.set_ylabel('predicted + 10 ft'); ax.set_title(name + ' (second look)', fontsize=9)
    ax.legend(fontsize=7); ax.grid(alpha=.3)
fig.savefig(WR / 'chap22_patchiness.png', dpi=110)

# ------------------------------------------------ report
t = res['test']
L = ['', '## Chapter 22c: patchiness, measured on the per-drop maps', '',
     'The tables give one number per coverage level, so they cannot show whether a drop lands as one cloud or as patches. '
     'Every report also prints per-drop contour maps. Those were read out of the PDFs (tools/extract_drop_patterns.py: '
     'axes calibrated from their tick labels, contour lines drawn from their vector paths, label gaps closed, nesting depth '
     'counted), giving 63 maps from 17 reports. The plan (water_release/chap22c_patchiness_plan.json, frozen in commit 98c50d3 '
     'before any statistic was computed) keeps measured maps whose contours read as closed (36 of 56; 20 failed the '
     'enclosure check, mostly coarse helicopter-bucket maps with open contours) and holds out the four chap22b test reports.', '',
     '### What the maps show', '',
     '| coverage level | maps reaching it | median pieces N | share broken into pieces | median longest piece / total (F) |', '|---|---|---|---|---|']
for c in SCORED:
    x = [d for d in obs if d['level'] == c]
    if x:
        L.append(f"| {c:g} | {len(x)} | {np.median([d['N'] for d in x]):.0f} | {100 * np.mean([d['N'] > 1 for d in x]):.0f} % | {np.median([d['F'] for d in x]):.2f} |")
L += ['', 'The outer 0.5 contour is nearly always one piece; from 1 gal/100 sq ft up most drops are broken along the track, '
      'and at 2-3 gal/100 sq ft the longest unbroken piece is typically about half the total. This is the physics the smooth '
      'cloud lacks: the liquid lands in clumps, so the higher levels are reached in patches well beyond what a smooth cloud of '
      'the same volume reaches, and the line length falls off gradually with level instead of hitting a ceiling.', '',
     'Extraction repeatability: the Snow report prints one image twice (Figures 5 and 6); the two readings give the same N, T '
     'at 0.5 and 1, but differ by up to 2 pieces and 40 ft at 2-4 gal/100 sq ft, where contours crowd together. Counts at the '
     'high levels carry that uncertainty.', '',
     '### Patchiness model, fitted on 25 maps and tested on 10', '',
     'Coverage = smooth envelope x exp(sigma xi - sigma^2/2), xi a Gaussian random field (volume kept). Fitted by grid search on '
     f"the fit maps: sigma = {fit['sigma']}, along-track correlation Lx = {fit['Lx_ft']} ft, across Ly = {fit['Ly_ft']} ft "
     f"(fit loss {fit['fit_loss']:.2f}; smooth cloud {fit['smooth_fit_loss']:.2f}).", '',
     '| on the 10 test maps | loss (lower is better) |', '|---|---|',
     f"| smooth cloud | {t['smooth_loss']:.2f} |", f"| smooth + patchiness | {t['patchy_loss']:.2f} |", '',
     f"Pre-registered success needed both a lower loss and the measured piece count N inside the model's 80% range in at least "
     f"70% of cases. The loss drops tenfold, but N falls inside the range in only {100 * t['N_interval_coverage']:.0f} % of the "
     f"{t['n_cases']} cases: **the test fails on its second criterion.** The misses are mostly on the high side: the test maps "
     'are about three times as broken up as the fit maps (median N at 1 gal/100 sq ft: 7.5 against 2), even against the fit '
     'set\'s own helicopter and retardant maps. Three of the four test reports are Griffith helibucket reports; whether the extra '
     'break-up is the bucket or the way those reports drew their maps cannot be told apart here. Either way, one patchiness '
     'setting for all drops is not enough. Patchiness is real and large; its strength depends on the delivery '
     'system, which this model does not yet predict.', '',
     '### What the tables measure', '',
     'For maps whose conditions match a table row, the table length against the map\'s total length T and its longest piece R:', '',
     '| report | coverage | table (ft) | T (ft) | R (ft) | match |', '|---|---|---|---|---|---|']
for d in defn:
    L.append(f"| {d['report']} | {d['coverage']:g} | {d['table']} | {d['T']:.0f} | {d['R']:.0f} | {d['why']} |")
L += ['', f'Median |ln ratio|: T {np.median(eT):.2f}, R {np.median(eR):.2f}. The tables are closer to the total length covered '
      '(the sum of the pieces) than to the longest piece' + ('' if use == 'T' else ' -- no: R is closer') + '. Where a map falls far '
      'short of its row (Air Crane and Snow at 1 gal/100 sq ft), the row presumably came from another drop: the tables keep the longest line among several drops.', '',
     '### Second look at the table rows (already used before, so not a clean test)', '',
     '| rows | predictor | median relative error | within a factor of 2 | RMS log error |', '|---|---|---|---|---|']
summary = {}
for name, s in sets.items():
    for k in ('smooth', 'patchy'):
        sc = score(s[k], s['meas']); summary[f'{name} {k}'] = sc
        L.append(f"| {name} | {'smooth (chap22b)' if k == 'smooth' else 'smooth + patchiness'} | {100 * sc['median_rel']:.0f} % | {100 * sc['within2']:.0f} % | {sc['rms_log']:.2f} |")
L += ['', 'Both row sets were seen before (the 44 to build chap22/22b, the 31 for its one test); this only shows the direction '
      'patchiness moves the table predictions, with sigma, Lx and Ly taken from the maps, not from the tables. Patchiness removes the smooth model\'s zero predictions on the unseen rows (the smooth cloud never reaches their higher levels), but on the 44 rows it over-predicts the short lines at high coverage: the chap22b cloud widths were fitted without patchiness, so adding it on top double-counts. Fitting the cloud and the patchiness together is the next step.', '',
     '![patchiness](chap22_patchiness.png)', '']
open(WR / 'chap22_report.md', 'a').write('\n'.join(L) + '\n')
json.dump(dict(table_definition=dict(cases=defn, median_abs_ln_T=float(np.median(eT)), median_abs_ln_R=float(np.median(eR)), use=use),
               table_rows=summary), open(WR / 'chap22c_tables.json', 'w'), indent=1)
for k, v in summary.items():
    print(k, {a: round(b, 3) for a, b in v.items()})

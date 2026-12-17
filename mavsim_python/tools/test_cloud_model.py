"""
test_cloud_model
    - chapter 22g: run the first-principles cloud model (water_release/cloud_model.py,
      constants frozen in commit 99d5196) on the 24 low-viscosity drops of the
      2017 Gum-Thickener Study and compare it with the fitted chapter 22d model.
      Nothing in the cloud model is fitted to any of these data.
      Writes water_release/chap22g_results.json and chap22_cloud.png.

    usage: python tools/test_cloud_model.py [--quick]
"""
import sys, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'tools'))
from water_release.cloud_model import run, line_lengths, coverage_grid, GAL, FT, KNOT, MODES
import drift_ground_pattern as D
import joint_ground_pattern as J

WR = ROOT / 'water_release'
logerr = D.logerr
NDROPS = 3000 if '--quick' in sys.argv else 9000


def predict(d, seed=1, n=NDROPS):
    """the cloud model for one gum-study drop record"""
    w = d['wind_mph'] * 0.44704
    th = np.radians(d['wind_dir_deg'])                  # degrees clockwise off the nose, blowing from
    wind = (-w * np.cos(th), -w * np.sin(th))
    return run(d['volume_gal'] * GAL, d['flow_gps'] * GAL, d['speed_kn'] * KNOT, d['height_ft'] * FT,
               rho_l=1000.0, sigma=0.072, wind=wind, T_a=293.15, RH=0.3, n_drops=n, seed=seed, history=True)


def main():
    data = json.load(open(WR / 'gum_study_drops.json'))['drops']
    low = [d for d in data if d['chemical'].lower() == 'water' or d['chemical'].lower().startswith('unthick')]
    m22d = json.load(open(WR / 'chap22d_model.json'))['chosen']
    rows, recs, clouds = [], [], []
    for d in low:
        r = predict(d)
        ll = line_lengths(r, [0.5, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        xs, ys, cov = coverage_grid(r)
        clouds.append(dict(drop=d['drop'], width_ft=float(ys.max() - ys.min() + 5), peak=float(cov.max()), **r['history']))
        recs.append(dict(drop=d['drop'], measured=d['recovered_pct'], cloud=100 * r['recovered']))
        for c, L in d['line_length_ft'].items():
            if c == 'source':
                continue
            c = float(c)
            rows.append(dict(drop=d['drop'], chemical=d['chemical'], level=c, measured=float(L),
                             cloud=ll.get(c, 0.0), fitted_22d=D.length(c, d)))
        print(f"drop {d['drop']} {d['chemical'][:6]:6s} h {d['height_ft']:3.0f} ft: recovered {d['recovered_pct']:.0f} % "
              f"model {100 * r['recovered']:.0f} %, width {clouds[-1]['width_ft']:.0f} ft, "
              f"breakup {r['history']['breakup_s']:.2f} s at {r['history']['breakup_height_m'] / FT:.0f} ft", flush=True)
    meas = np.array([r['measured'] for r in rows]); lv = np.array([r['level'] for r in rows])
    sc = {}
    for k in ('cloud', 'fitted_22d'):
        p = np.array([r[k] for r in rows]); e = logerr(p, meas)
        sc[k] = dict(rms_log=float(np.sqrt(np.mean(e ** 2))), within2=float(np.mean(np.abs(e) < np.log(2))),
                     bias_le1=float(np.mean(e[lv <= 1])), bias_2_4=float(np.mean(e[(lv >= 2) & (lv <= 4)])),
                     rms_le1=float(np.sqrt(np.mean(e[lv <= 1] ** 2))), rms_2_4=float(np.sqrt(np.mean(e[(lv >= 2) & (lv <= 4)] ** 2))))
    rec_err = float(np.sqrt(np.mean([(r['measured'] - r['cloud']) ** 2 for r in recs])))
    ok = sc['cloud']['rms_log'] <= 1.2 * sc['fitted_22d']['rms_log']
    out = dict(plan='water_release/chap22g_cloud_plan.json', n_drops=len(low), n_rows=len(rows),
               scores=sc, recovery_rms_points=rec_err, success=bool(ok), rows=rows, recovery=recs, clouds=clouds)
    json.dump(out, open(WR / 'chap22g_results.json', 'w'), indent=1)
    print('\ncloud   ', {k: round(v, 3) for k, v in sc['cloud'].items()})
    print('fitted  ', {k: round(v, 3) for k, v in sc['fitted_22d'].items()})
    print('recovery RMS %.1f points; success %s' % (rec_err, ok))

    # ---- figure
    fig = plt.figure(figsize=(15, 9))
    d0 = [d for d in low if d['drop'] == 102][0]
    r0 = predict(d0, n=12000)
    xs, ys, cov = coverage_grid(r0)
    ax = fig.add_subplot(3, 1, 1)
    im = ax.pcolormesh(xs, ys, cov, cmap='turbo', vmin=0, vmax=6, shading='auto')
    ax.set_aspect('equal'); ax.set_xlabel('along track (ft)'); ax.set_ylabel('across (ft)')
    ax.set_title(f"cloud model, gum-study drop 102 (water, {d0['volume_gal']:.0f} gal, {d0['flow_gps']:.0f} gal/s, "
                 f"{d0['speed_kn']:.0f} kn, {d0['height_ft']:.0f} ft): predicted ground pattern", fontsize=10)
    fig.colorbar(im, ax=ax, label='gal/100 sq ft')
    ax = fig.add_subplot(3, 3, 4)
    rr = np.linspace(0, 1.5e-3, 300)
    for nm, k, rm in MODES:
        from scipy.stats import gamma
        ax.plot(rr * 1e6, gamma.pdf(rr / rm, k, scale=1 / k) / rm, label=f'{nm} (k {k}, {rm * 1e6:.0f} um)')
    ax.set_xlabel('drop radius (um)'); ax.set_ylabel('density'); ax.legend(fontsize=7)
    ax.set_title('drop sizes: Legendre (2024)', fontsize=9); ax.grid(alpha=.3)
    ax = fig.add_subplot(3, 3, 5)
    for k, st, nm in (('cloud', '^', 'cloud model (no fitting)'), ('fitted_22d', 'o', 'fitted 22d')):
        p = np.array([r[k] for r in rows])
        ax.loglog(meas + 10, p + 10, st, alpha=.5, label=nm)
    lim = [10, 3000]; ax.plot(lim, lim, 'k:'); ax.plot(lim, [2 * v for v in lim], 'k:', lw=.5); ax.plot(lim, [v / 2 for v in lim], 'k:', lw=.5)
    ax.set_xlabel('measured line length + 10 ft'); ax.set_ylabel('predicted + 10'); ax.legend(fontsize=7); ax.grid(alpha=.3)
    ax.set_title('line lengths, 24 drops', fontsize=9)
    ax = fig.add_subplot(3, 3, 6)
    ax.plot([r['measured'] for r in recs], [r['cloud'] for r in recs], 'o')
    ax.plot([0, 100], [0, 100], 'k:'); ax.set_xlabel('measured recovered (%)'); ax.set_ylabel('model (%)')
    ax.set_title(f'share reaching the ground (RMS {rec_err:.0f} pts)', fontsize=9); ax.grid(alpha=.3)
    ax = fig.add_subplot(3, 1, 3)
    lv_s = sorted(set(lv))
    for k, st, nm in (('cloud', '^-', 'cloud model'), ('fitted_22d', 'o--', 'fitted 22d')):
        b = [np.mean([logerr(r[k], r['measured']) for r in rows if r['level'] == c]) for c in lv_s]
        ax.plot(lv_s, b, st, label=nm)
    ax.axhline(0, color='k', lw=1); ax.set_xlabel('coverage level (gal/100 sq ft)'); ax.set_ylabel('mean log error (+ = too long)')
    ax.legend(fontsize=8); ax.grid(alpha=.3); ax.set_title('where each model goes wrong', fontsize=9)
    fig.tight_layout(); fig.savefig(WR / 'chap22_cloud.png', dpi=110)


if __name__ == '__main__':
    main()

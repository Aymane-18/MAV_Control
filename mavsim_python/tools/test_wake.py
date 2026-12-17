"""
test_wake
    - chapter 23: do the finite test grid (stage A) and the aircraft's trailing
      vortices (stage B) explain how much of a load reaches the ground?
      Follows water_release/chap23_wake_plan.json, frozen in commit 3a206ee.
      Writes water_release/chap23_results.json.

    usage: python tools/test_wake.py [--quick]
"""
import sys, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'tools'))
from water_release.cloud_model import run, line_lengths, Wake, GAL, FT, KNOT
import drift_ground_pattern as D
from water_release.parallel import run_cases

WR = ROOT / 'water_release'
PLAN = json.load(open(WR / 'chap23_wake_plan.json'))
N = 3000 if '--quick' in sys.argv else 100000
LEV = [0.5, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
GRID_L, GRID_W = 2010.0 * FT, 225.0 * FT      # the gum-study grid, from the report
SPAN, EMPTY = 22.12, 8500.0                   # CDF S-2T: span (m), empty weight (kg)
logerr = D.logerr


def caught(res):
    """share of the released volume landing inside the test grid"""
    x, y, w = res['x'], res['y'], res['w']
    if len(x) == 0:
        return 0.0
    xc = np.average(x, weights=w)
    inside = (np.abs(x - xc) <= GRID_L / 2) & (np.abs(y) <= GRID_W / 2)
    return float(w[inside].sum() / res['volume_m3'])


def one(d, use_wake, n=N, seed=1):
    w = d['wind_mph'] * 0.44704
    th = np.radians(d['wind_dir_deg'])
    wind = (-w * np.cos(th), -w * np.sin(th))
    U = d['speed_kn'] * KNOT
    wake = Wake(SPAN, EMPTY + d['volume_gal'] * GAL * 1000.0, U) if use_wake else None
    return run(d['volume_gal'] * GAL, d['flow_gps'] * GAL, U, d['height_ft'] * FT, rho_l=1000.0, sigma=0.072,
               wind=wind, T_a=293.15, RH=0.3, n_drops=n, seed=seed, history=True, mass='load', wake=wake)


def both(d):
    """one drop, without and with the wake (a pool worker)"""
    out = {}
    for key, wk in (('nowake', False), ('wake', True)):
        r = one(d, wk)
        out[key] = dict(all=100 * r['recovered'], grid=100 * caught(r),
                        ll5=line_lengths(r, LEV, 5.0, 5.0), ll15=line_lengths(r, LEV, 15.0, 15.0),
                        width=float((r['y'].max() - r['y'].min()) / FT) if len(r['y']) else 0.0)
    return out


def main():
    drops = [x for x in json.load(open(WR / 'gum_study_drops.json'))['drops']
             if x['chemical'].lower() == 'water' or x['chemical'].lower().startswith('unthick')]
    rows, recs = [], []
    outs = run_cases(both, [dict(d=d) for d in drops])
    for d, out in zip(drops, outs):
        recs.append(dict(drop=d['drop'], measured=d['recovered_pct'],
                         nowake_all=out['nowake']['all'], nowake_grid=out['nowake']['grid'],
                         wake_all=out['wake']['all'], wake_grid=out['wake']['grid'],
                         width_nowake=out['nowake']['width'], width_wake=out['wake']['width']))
        for c, L in d['line_length_ft'].items():
            if c == 'source':
                continue
            c = float(c)
            rows.append(dict(drop=d['drop'], level=c, measured=float(L),
                             nowake_5=out['nowake']['ll5'].get(c, 0.0), wake_5=out['wake']['ll5'].get(c, 0.0),
                             nowake_15=out['nowake']['ll15'].get(c, 0.0), wake_15=out['wake']['ll15'].get(c, 0.0)))
        print(f"drop {d['drop']}: measured {d['recovered_pct']:.0f} % | no wake {out['nowake']['all']:.0f} all / "
              f"{out['nowake']['grid']:.0f} on grid | wake {out['wake']['all']:.0f} / {out['wake']['grid']:.0f} | "
              f"width {out['nowake']['width']:.0f} -> {out['wake']['width']:.0f} ft", flush=True)
    meas = np.array([r['measured'] for r in rows])
    sc = {}
    for k in ('nowake_5', 'wake_5', 'nowake_15', 'wake_15'):
        p = np.array([r[k] for r in rows]); e = logerr(p, meas)
        sc[k] = dict(rms_log=float(np.sqrt(np.mean(e ** 2))), within2=float(np.mean(np.abs(e) < np.log(2))))
    rec = {}
    for k in ('nowake_all', 'nowake_grid', 'wake_all', 'wake_grid'):
        err = np.array([r[k] - r['measured'] for r in recs])
        rec[k] = dict(rms_points=float(np.sqrt(np.mean(err ** 2))), bias_points=float(np.mean(err)))
    best = min(rec, key=lambda k: rec[k]['rms_points'])
    ok_A = rec['nowake_grid']['rms_points'] < 10 and sc['nowake_5']['rms_log'] <= 0.4749
    ok_B = rec['wake_grid']['rms_points'] < 10 and sc['wake_5']['rms_log'] <= 0.4749
    out = dict(plan='water_release/chap23_wake_plan.json', n_simulated=N, grid_ft=[2010, 225],
               aircraft=dict(span_m=SPAN, empty_kg=EMPTY), line_lengths=sc, recovery=rec,
               stage_A_success=bool(ok_A), stage_B_success=bool(ok_B), best_recovery=best, rows=rows, recoveries=recs)
    json.dump(out, open(WR / 'chap23_results.json', 'w'), indent=2)
    print('\nrecovered share (RMS points, bias):')
    for k, v in rec.items():
        print(f"  {k:12s} RMS {v['rms_points']:5.1f}  bias {v['bias_points']:+5.1f}")
    print('line lengths (RMS log, within x2):')
    for k, v in sc.items():
        print(f"  {k:10s} {v['rms_log']:.3f}  {100 * v['within2']:.0f} %")
    print('stage A success', ok_A, '| stage B success', ok_B)


if __name__ == '__main__' and '--report' not in sys.argv:
    main()


def report():
    """append section 23.2 to water_release/chap23_report.md, from the saved results"""
    r = json.load(open(WR / 'chap23_results.json'))
    rec, sc = r['recovery'], r['line_lengths']
    wid = [x['width_nowake'] for x in r['recoveries']]
    L = ['', '## 23.2 Where the rest of the load goes', '',
         'Plan: water_release/chap23_wake_plan.json (commit 3a206ee, frozen before either stage was run). Section 23.1 '
         'predicts the shape of a drop well but says 67-87 % of the load lands where 37-79 % was measured. Two candidates '
         'were tested in order, cheapest first, on the same 24 drops. Neither is fitted: the grid is documented, the vortex '
         'model is classical lifting-line theory, the aircraft figures are published specifications.', '',
         '**Stage A, the grid only catches part of the pattern.** The cups cover 2,010 x 225 ft, and the model\'s patterns are '
         f'{min(wid):.0f} to {max(wid):.0f} ft wide, so some of the liquid lands beyond the cups and is counted as lost. '
         'Counting only what falls inside that rectangle:', '',
         '| predicted share reaching the ground | RMS error (points) | bias (points) |', '|---|---|---|',
         f"| everything that lands (23.1) | {rec['nowake_all']['rms_points']:.1f} | {rec['nowake_all']['bias_points']:+.1f} |",
         f"| only what lands on the cup grid | {rec['nowake_grid']['rms_points']:.1f} | {rec['nowake_grid']['bias_points']:+.1f} |",
         f"| with the wake, everything that lands | {rec['wake_all']['rms_points']:.1f} | {rec['wake_all']['bias_points']:+.1f} |",
         f"| with the wake, on the cup grid | {rec['wake_grid']['rms_points']:.1f} | {rec['wake_grid']['bias_points']:+.1f} |", '',
         'The grid cut swings the error from +12 points (too much lands) to -16 (too little): it overshoots. The truth sits '
         'between the two, and what sits between them is the width of the pattern. The model throws too much fine spray too '
         'far sideways; where it predicts a narrow pattern it is right (drop 103: 261 ft wide, 73 % predicted against 66 % '
         'measured), where it predicts a wide one it is badly wrong (drop 130: 707 ft wide, 15 % on the grid against 63 % '
         'measured). So the finite grid is a real effect and must be in any comparison, but it is not the answer by itself.', '',
         '**Stage B, the wing-tip vortices.** For this aircraft at this weight and speed the trailing pair carries a '
         'circulation of about 88 m2/s, sits 17 m apart and sinks at 0.8 m/s, giving about 1.4 m/s of downwash on the '
         'centreline. Adding it changes almost nothing:', '',
         '| line lengths | RMS log error | within a factor of 2 |', '|---|---|---|',
         f"| 23.1 model, 5 ft cells | {sc['nowake_5']['rms_log']:.3f} | {100 * sc['nowake_5']['within2']:.0f} % |",
         f"| with the wake, 5 ft cells | {sc['wake_5']['rms_log']:.3f} | {100 * sc['wake_5']['within2']:.0f} % |",
         f"| 23.1 model, 15 ft cells | {sc['nowake_15']['rms_log']:.3f} | {100 * sc['nowake_15']['within2']:.0f} % |",
         f"| with the wake, 15 ft cells | {sc['wake_15']['rms_log']:.3f} | {100 * sc['wake_15']['within2']:.0f} % |", '',
         'It widens each pattern by 30-50 ft, improves the line lengths on 5 ft cells in the third decimal, makes them '
         'slightly worse on 15 ft cells, and leaves the recovered share as far out as before. **Both stages fail their '
         'pre-registered bar** (recovered-share error under 10 points with the line lengths no worse than 0.47).', '',
         'The useful conclusion is a negative one, and it is worth stating plainly: for an airtanker this size the wake '
         'vortices are too weak to lose a third of a load. Their induced speeds are around 1 m/s against fall speeds of '
         '4-8 m/s for the drops that carry the volume. Denner reached the same dead end from the other side, finding '
         'evaporation could explain only 4-18 % of a 59 % loss and pointing at the wake; this chapter puts a number on the '
         'wake and it is too small. What is left is the breakup itself: if more of the load leaves the aircraft as fine '
         'spray than the Legendre distributions say, both the missing volume and the excess width follow at once. Testing '
         'that needs measured drop sizes from a full-scale release, which is the measurement nobody has published.', '']
    open(WR / 'chap23_report.md', 'a').write('\n'.join(L) + '\n')


if '--report' in sys.argv:
    report()

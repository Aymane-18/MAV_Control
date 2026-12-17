"""
validate_closed_loop
    - chapter 19 (closed loop): evaluate the Ranger 2400 model flown by the rebuilt INAV
      autopilot on the evaluation laps; writes flight_data/closed_loop_report.md

    usage: python tools/validate_closed_loop.py
"""
import os, sys, json
from pathlib import Path
sys.path.insert(0, os.fspath(Path(__file__).parents[1]))
import numpy as np
import warnings; warnings.filterwarnings('ignore')
from flight_data.idfds import load_lap
from flight_data.closed_loop_validation import horizon_errors, full_lap, HORIZONS, QUANTITIES
import parameters.ranger2400_parameters as P

DATA_DIR = os.fspath(Path(__file__).parents[2] / 'data' / 'IDF_DS' / 'Speedybee DataSet')
here = Path(__file__).parents[1] / 'flight_data'
split = json.load(open(here / 'ranger_split.json'))
coeffs = P.load_identified()['coefficients']
recs = [load_lap(DATA_DIR, k) for k in split['evaluation']]
res, n = horizon_errors(recs, coeffs)
laps = {rec.flight_id: full_lap(rec, coeffs) for rec in recs}


def table(stat):
    names = list(res)
    lines = ['| quantity | horizon | ' + ' | '.join(names) + ' |', '|---|---|' + '---|' * len(names)]
    for q, unit in QUANTITIES.items():
        for i, h in enumerate(HORIZONS):
            vals = [stat(np.nan_to_num(res[m][q][i], nan=1e9)) for m in names]
            best = int(np.argmin(vals))
            cells = [('diverged' if v > 1e5 else (f'**{v:.1f}**' if k == best else f'{v:.1f}')) for k, v in enumerate(vals)]
            lines.append(f'| {q} ({unit}) | {h:g} s | ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines)


L = ['# Chapter 19, closed loop: the model flown by the rebuilt INAV autopilot, against withheld flights', '',
     f'{n} starting points (every 20 s) on the {len(recs)} evaluation laps; none was used to fit or choose anything.',
     'From each start, the closed loop (identified Ranger 2400 model + rebuilt INAV autopilot) flies the mission '
     'on its own: only the state, the autopilot integrators, the throttle trim, the INAV wind estimate and the battery '
     'voltage at the start are used; nothing later is fed back.', '',
     '- **hold**: attitude frozen, position moving on at the starting ground velocity',
     '- **open loop**: the chapter 19 model driven by the RECORDED servo and throttle commands (it needs the future commands)',
     '- **closed loop**: the model flown by the rebuilt autopilot (needs no recorded commands)', '',
     '## Median absolute error (best in bold)', '', table(np.median), '',
     '## 90th percentile', '', table(lambda v: np.percentile(v, 90)), '',
     '## Whole laps flown by the closed loop from the start of the lap', '',
     '| lap | duration (s) | waypoints reached sim / real | timing at last common waypoint (s) | mean speed sim - real (m/s) | track distance median / 90% / max (m) | altitude at the same place, RMS (m) | altitude at the same time, RMS (m) |',
     '|---|---|---|---|---|---|---|---|']
for k, v in laps.items():
    L.append(f"| {k} | {v['duration']:.0f} | {v['waypoints_sim']} / {v['waypoints_real']} | {v['timing_error_last']:+.1f} | "
             f"{v['speed_bias']:+.2f} | {v['track_distance_median']:.1f} / {v['track_distance_p90']:.1f} / {v['track_distance_max']:.1f} | "
             f"{v['altitude_same_place_rms']:.1f} | {v['altitude_rms']:.1f} |")
tm = np.array([v['track_distance_median'] for v in laps.values()]); ar = np.array([v['altitude_rms'] for v in laps.values()])
ap = np.array([v['altitude_same_place_rms'] for v in laps.values()]); sb = np.array([v['speed_bias'] for v in laps.values()])
te = np.array([v['timing_error_last'] / v['duration'] * 100 for v in laps.values()])
L += ['', f'Over the {len(laps)} laps (medians): track distance {np.median(tm):.1f} m; altitude at the same place {np.median(ap):.1f} m RMS '
          f'(at the same time {np.median(ar):.1f} m, which mostly measures the timing); the simulated aircraft flies '
          f'{np.median(sb):+.2f} m/s faster on average and reaches the last common waypoint {-np.median(te):.1f} % of the lap early.']
open(here / 'closed_loop_report.md', 'w').write('\n'.join(L) + '\n')
json.dump({k: {kk: vv for kk, vv in v.items() if kk not in ('sim', 'real', 't')} for k, v in laps.items()},
          open(here / 'closed_loop_laps.json', 'w'), indent=1)
print('\n'.join(L))

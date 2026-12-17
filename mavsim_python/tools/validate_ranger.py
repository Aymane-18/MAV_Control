"""
validate_ranger
    - chapter 19: evaluate the identified Ranger 2400 model on the evaluation
      laps (never used for fitting) and write flight_data/ranger_validation_report.md

    usage: python tools/validate_ranger.py
"""
import os, sys, json
from pathlib import Path
sys.path.insert(0, os.fspath(Path(__file__).parents[1]))
import numpy as np
import warnings; warnings.filterwarnings('ignore')
from flight_data.idfds import load_lap
from flight_data.identification import PRIORS, FIXED, BOUNDS, outputs, simulate, wrap
from flight_data.validation import evaluate, table, HORIZONS, errors
import parameters.ranger2400_parameters as P

DATA_DIR = os.fspath(Path(__file__).parents[2] / 'data' / 'IDF_DS' / 'Speedybee DataSet')
here = Path(__file__).parents[1] / 'flight_data'
split = json.load(open(here / 'ranger_split.json'))
ident = P.load_identified()
fitted = ident['coefficients']
prior = {k: v[0] for k, v in PRIORS.items()}
recs = [load_lap(DATA_DIR, k) for k in split['evaluation']]
seg, res = evaluate(recs, {'hold': 'hold', 'prior': prior, 'fitted': fitted})
# ablation: the fitted model with the INAV wind only (no gust from the accelerometers)
res['fitted, INAV wind only'] = errors(outputs(simulate(fitted, seg, gusts=False)), seg)
# numerical check: half the integration step
Y1 = outputs(simulate(fitted, seg))
Y2 = outputs(simulate(fitted, seg, substeps=2))
d = Y2 - Y1; d[:, 3:6] = wrap(d[:, 3:6])
num = dict(position_m=float(np.nanmax(np.sqrt((d[-1, 9:12] ** 2).sum(0)))),
           attitude_deg=float(np.degrees(np.nanmax(np.abs(d[-1, 3:6])))))
n = seg['x0'].shape[1]
lines = ['# Chapter 19: Ranger 2400 model against withheld flights', '',
         f'{n} starting points (every 5 s) on the {len(recs)} evaluation laps {split["evaluation"]}; '
         'none of these laps was used to fit or to choose anything.',
         'Each prediction starts from the INAV real-time state estimate (available at that moment) and runs '
         'open loop with the logged servo, throttle and battery inputs and the logged wind, for 10 s.', '',
         '- **hold**: attitude and rates frozen, position moving on at the starting ground velocity',
         '- **prior**: the model with prior coefficients (geometry and typical values only)',
         '- **fitted**: coefficients identified on the development laps (output error, 2 s windows)',
         '- **fitted, INAV wind only**: the same without the gust measured by the accelerometers at the start', '',
         '## Median absolute error (best in bold)', '', table(res), '',
         '## 90th percentile', '', table(res, stat=lambda v: np.percentile(v, 90)), '',
         f'Numerical check: halving the integration step (16 ms to 8 ms) changes the 10 s predictions by at most '
         f'{num["position_m"]:.3f} m and {num["attitude_deg"]:.3f} deg, far below the errors above.', '',
         '## Identified coefficients', '',
         '| coefficient | prior | identified | moved (prior sd) | note |', '|---|---|---|---|---|']
moved = ident['identification']['moved_in_prior_sd']
for k, (v0, sd, src) in PRIORS.items():
    note = 'fixed (not identifiable here)' if k in FIXED else ('at a bound' if k in BOUNDS and (abs(fitted[k] - BOUNDS[k][0]) < 1e-3 or abs(fitted[k] - BOUNDS[k][1]) < 1e-3) else src)
    lines.append(f'| {k} | {v0:+.3f} | {fitted[k]:+.4f} | {moved.get(k, 0):+.2f} | {note} |')
open(here / 'ranger_validation_report.md', 'w').write('\n'.join(lines) + '\n')
json.dump({name: {q: {f'{h:g}s': dict(median=float(np.nanmedian(v[i])), p90=float(np.nanpercentile(v[i], 90)))
                     for i, h in enumerate(HORIZONS)} for q, v in r.items()} for name, r in res.items()},
          open(here / 'ranger_validation.json', 'w'), indent=1)
print('\n'.join(lines[:60]))

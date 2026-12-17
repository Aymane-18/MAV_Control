"""
validation
    - chapter 19: how well does the model predict real flights it was not
      fitted to? From many starting points on the evaluation laps, the model is
      started from the logged state (INAV's real-time estimate, so this is what
      could have been predicted at that moment) and driven by the logged servo
      and throttle commands and the logged wind; it then runs on its own state,
      never corrected by later measurements. Errors are measured against the
      recording at several horizons, for:
        hold   - simple baseline: attitude and rates frozen, position moving on
                 at the starting ground velocity
        prior  - the model with the prior coefficients (no flight data used)
        fitted - the model with the coefficients identified on the
                 development laps
"""
import numpy as np
from flight_data.identification import segments, outputs, simulate, wrap

HORIZONS = (0.5, 1.0, 2.0, 5.0, 10.0)


def errors(Ysim, seg):
    """absolute errors at each horizon: dict name -> (len(HORIZONS), n)"""
    dt = seg['dt']
    out = {k: [] for k in ('position', 'velocity', 'roll', 'pitch', 'heading', 'rates')}
    for h in HORIZONS:
        j = int(round(h / dt))
        e = Ysim[j] - seg['Y'][j]
        e[3:6] = wrap(e[3:6])
        out['position'].append(np.sqrt(e[9] ** 2 + e[10] ** 2 + e[11] ** 2))
        out['velocity'].append(np.sqrt(e[6] ** 2 + e[7] ** 2 + e[8] ** 2))
        out['roll'].append(np.degrees(np.abs(e[3])))
        out['pitch'].append(np.degrees(np.abs(e[4])))
        out['heading'].append(np.degrees(np.abs(e[5])))
        out['rates'].append(np.degrees(np.sqrt(e[0] ** 2 + e[1] ** 2 + e[2] ** 2)))
    return {k: np.array(v) for k, v in out.items()}


def hold_prediction(seg):
    Y0 = seg['Y'][0]
    K = seg['Y'].shape[0]
    t = np.arange(K)[:, None] * seg['dt']
    Y = np.repeat(Y0[None], K, axis=0)
    Y[:, 9] = Y0[9] + Y0[6] * t
    Y[:, 10] = Y0[10] + Y0[7] * t
    Y[:, 11] = Y0[11] - Y0[8] * t
    return Y


def evaluate(recs, models, length=10.0, spacing=5.0):
    """models: dict name -> coefficient dict (or 'hold'). Returns
    (seg, dict name -> errors dict)"""
    seg = segments(recs, length=length, spacing=spacing)
    res = {}
    for name, c in models.items():
        Y = hold_prediction(seg) if c == 'hold' else outputs(simulate(c, seg))
        res[name] = errors(Y, seg)
    return seg, res


def table(res, stat=np.median):
    lines = ['| quantity | horizon | ' + ' | '.join(res) + ' |', '|---|---|' + '---|' * len(res)]
    units = dict(position='m', velocity='m/s', roll='deg', pitch='deg', heading='deg', rates='deg/s')
    for q in ('position', 'velocity', 'roll', 'pitch', 'heading', 'rates'):
        for i, h in enumerate(HORIZONS):
            vals = [stat(np.nan_to_num(r[q][i], nan=1e6)) for r in res.values()]
            best = int(np.argmin(vals))
            cells = [(f'**{v:.2f}**' if k == best else f'{v:.2f}') if v < 1e5 else 'diverged' for k, v in enumerate(vals)]
            lines.append(f'| {q} ({units[q]}) | {h:g} s | ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines)

"""Boom flow as a spray recorder reports it (chapter 28b).

The recorder gives, row by row, the flow the controller wants (required), the
flow it reports (applied) and a spray flag. The model turns required flow and
the flag into a prediction of the applied channel:

    target  = gain x required, while the valve is open
    valve   = opens d_on after the flag goes on, closes d_off after it goes off
    start   = the target is raised by a fraction A that dies away over tau_o
    flow    = first-order lag (tau) of the target
    report  = what the meter shows at each row: the flow at that instant
              ('point') or its mean since the previous row ('mean')

Everything is worked on a fine clock inside a window around each spray-on
interval and read back at the recorder's own row times. Nothing is
interpolated into the measurements.
"""
import numpy as np
from scipy.signal import lfilter
from . import flight_log as FL

H = 0.01            # fine clock (s)
BEFORE, AFTER = 1.0, 2.0   # scored rows: from 1 s before the flag goes on to 2 s after it goes off

PARAMS = ('gain', 'd_on', 'd_off', 'tau', 'A', 'tau_o')
CH27 = dict(gain=1.0, d_on=0.01, d_off=0.01, tau=0.065, A=0.0, tau_o=0.1, meter='point')   # the lag of chapter 27
INSTANT = dict(gain=1.0, d_on=0.0, d_off=0.0, tau=0.0, A=0.0, tau_o=0.1, meter='point')    # required flow while the flag is on


def windows(log, carry=False):
    """scored stretches of the record: dict(rows, events, first, last). Each
    spray-on interval gives an event (t_on, t_off): t_on is the time of its
    first on row, t_off the time of the first row after it that is not on (the
    recorder logs both as events). Its rows run from BEFORE ahead of t_on to
    AFTER past t_off. Intervals whose rows overlap share one window."""
    t = log['t']; b = FL.blocks(t)
    out = []
    for a, c in FL.on_intervals(log, carry):
        j = c + 1 if c + 1 < len(t) and b[c + 1] == b[c] else c
        t_on, t_off = t[a], t[j]
        rows = np.where((b == b[a]) & (t >= t_on - BEFORE) & (t <= t_off + AFTER))[0]
        if out and out[-1]['rows'][-1] >= rows[0] and b[out[-1]['first']] == b[a]:
            w = out[-1]
            w['rows'] = np.arange(w['rows'][0], rows[-1] + 1); w['events'].append((t_on, t_off)); w['spans'].append((a, c)); w['last'] = c
        else:
            out.append(dict(rows=rows, events=[(t_on, t_off)], spans=[(a, c)], first=a, last=c))
    return out


def predict_window(log, w, p):
    """predicted report at the window's rows"""
    t = log['t'][w['rows']]; req = log['required_L_min'][w['rows']]
    tt = np.arange(t[0] - 0.5, t[-1] + H / 2, H)
    r = np.interp(tt, t, req)
    ramp = lambda t0: np.clip((tt - t0) / H + 0.5, 0.0, 1.0)             # a switch placed to a fraction of a step
    open_ = np.zeros(len(tt)); surge = np.ones(len(tt))
    for t_on, t_off in w['events']:
        o = np.clip(ramp(t_on + p['d_on']) - ramp(t_off + p['d_off']), 0.0, 1.0)
        open_ = np.maximum(open_, o)
        since = tt - (t_on + p['d_on'])
        surge = np.where(since >= 0, 1.0 + p['A'] * np.exp(-since.clip(0) / max(p['tau_o'], 1e-3)), surge)
    u = p['gain'] * r * open_ * surge
    if p['tau'] > 1e-4:
        a = 1.0 - np.exp(-H / p['tau'])
        q = lfilter([a], [1.0, a - 1.0], u)
    else:
        q = u
    if p.get('meter', 'point') == 'point':
        return np.interp(t, tt, q)
    cum = np.concatenate(([0.0], np.cumsum(q) * H))                       # integral up to the end of each fine step
    at = lambda x: np.interp(x, tt + H / 2, cum[1:])
    prev = np.concatenate(([t[0] - 0.2], t[:-1]))
    span = t - prev
    out = np.interp(t, tt, q)                                             # a repeated time: the flow at that instant
    ok = span > 1e-9
    out[ok] = (at(t[ok]) - at(prev[ok])) / span[ok]
    return out


def zero_interval(log, w):
    """a window in which more than half the on rows report no flow at all"""
    a = np.concatenate([log['applied_L_min'][i:j + 1] for i, j in w['spans']])
    return np.mean(a == 0) > 0.5


def score(log, p, carry=False, include_zero=False, ws=None):
    """errors of the predicted report against the applied channel, over the windows"""
    ws = ws if ws is not None else windows(log, carry)
    t = log['t']; app = log['applied_L_min']
    E, S, ST, SH, vol, per, ref = [], [], [], [], [], [], []
    for w in ws:
        if not include_zero and zero_interval(log, w):
            continue
        rows = w['rows']; pr = predict_window(log, w, p); a = app[rows]; tr = t[rows]
        e = pr - a
        steady = np.zeros(len(tr), bool); start = np.zeros(len(tr), bool); shut = np.zeros(len(tr), bool)
        for t_on, t_off in w['events']:
            steady |= (tr > t_on + 2.0) & (tr < t_off - 0.5)
            start |= (tr >= t_on) & (tr <= t_on + 1.0)
            shut |= (tr >= t_off - 1e-9) & (tr <= t_off + AFTER)
        E.append(e); S.append(e[steady] / a[steady].clip(1e-9)); ST.append(e[start]); SH.append(e[shut & ~start]); ref.append(a[steady])
        va, vp = FL.integrate(tr, a), FL.integrate(tr, pr)
        vol.append((va, vp)); per.append(100 * (vp - va) / va if va > 0 else float('nan'))
    ref = float(np.mean(np.concatenate(ref)))
    rms = lambda x: float(np.sqrt(np.mean(np.concatenate(x) ** 2)))
    vol = np.array(vol)
    return dict(n_windows=len(E), n_events=int(sum(len(w['events']) for w in ws if include_zero or not zero_interval(log, w))),
                n_rows=int(sum(len(e) for e in E)), steady_flow_L_min=ref,
                rms_pct=100 * rms(E) / ref, rms_startup_pct=100 * rms(ST) / ref, rms_shutoff_pct=100 * rms(SH) / ref,
                steady_mean_abs_pct=100 * float(np.mean(np.abs(np.concatenate(S)))),
                steady_bias_pct=100 * float(np.mean(np.concatenate(S))),
                volume_total_pct=100 * float(vol[:, 1].sum() / vol[:, 0].sum() - 1),
                volume_window_mean_abs_pct=float(np.nanmean(np.abs(per))), volume_window_pct=[float(x) for x in per],
                sq_err_by_window=[float(np.sum(e ** 2)) for e in E], rows_by_window=[len(e) for e in E])

"""Reader for recorder logs of real spray flights (chapter 27c onwards).

A recorder clock is not a simulation clock: times repeat, states are blank
and the record stops and starts. The rules here are fixed:

  - rows are kept in source order and never merged or re-sorted;
  - a repeated time has zero length, so it adds nothing to any integral;
  - nothing is integrated across a gap longer than GAP_S (a new block starts);
  - a blank spray state is unknown: neither on nor off. Counting it as the
    previous row's state is available as a stated alternative (carry=True).
"""
import csv
import numpy as np

GAP_S = 2.0


def _num(v):
    return float(v) if v not in ('', None) else np.nan


def read(inputs_csv, responses_csv=None, on_value=1.0):
    """columns of a packaged flight table as arrays. Adds 'applied_L_min' when a
    response table is given (joined on source_line, never on time)."""
    rows = list(csv.DictReader(open(inputs_csv)))
    out = {'source_line': np.array([int(r['source_line']) for r in rows])}
    for k in rows[0]:
        if k in ('source_line', 'source_clock', 'utc', 'time_or_flag_note', 'on_interval'):
            continue
        out[k] = np.array([_num(r[k]) for r in rows])
    out['note'] = np.array([r.get('time_or_flag_note', '') for r in rows])
    out['t'] = out.pop('elapsed_s')
    raw = out['spray_raw']
    out['on'] = np.where(np.isnan(raw), np.nan, (raw == on_value).astype(float))
    if responses_csv:
        resp = {int(r['source_line']): _num(r['reported_applied_L_min']) for r in csv.DictReader(open(responses_csv))}
        assert set(resp) == set(out['source_line'].tolist()), 'response rows do not match input rows'
        out['applied_L_min'] = np.array([resp[k] for k in out['source_line']])
    return out


def steps(t):
    """(length of each step between consecutive rows, whether it may be integrated).
    Repeated times give zero; steps over a gap are not integrated."""
    d = np.diff(t)
    assert (d >= 0).all(), 'time runs backwards'
    return d, d <= GAP_S


def blocks(t):
    """block number of each row, starting at 1; a new block after each gap"""
    d, ok = steps(t)
    return np.concatenate(([1], 1 + np.cumsum(~ok)))


def state(log, carry=False):
    """spray state per row: 1 on, 0 off, nan unknown. carry=True gives a blank
    row the state of the row before it (within a block)."""
    on = log['on'].copy()
    if carry:
        b = blocks(log['t'])
        for i in np.where(np.isnan(on))[0]:
            if i > 0 and b[i] == b[i - 1]:
                on[i] = on[i - 1]
    return on


def on_intervals(log, carry=False):
    """runs of consecutive rows with the spray on, within a block: list of (first, last) row indices"""
    on = state(log, carry) == 1
    b = blocks(log['t'])
    out, start = [], None
    for i in range(len(on)):
        if on[i] and (start is None or b[i] != b[i - 1]):
            if start is not None:
                out.append((start, i - 1))
            start = i
        elif not on[i] and start is not None:
            out.append((start, i - 1)); start = None
    if start is not None:
        out.append((start, len(on) - 1))
    return out


def integrate(t, flow_L_min, mask=None):
    """litres: trapezoid over each step that may be integrated and, with a mask,
    whose two ends are both in it. Steps touching a missing value add nothing."""
    d, ok = steps(t)
    f = 0.5 * (flow_L_min[1:] + flow_L_min[:-1])
    use = ok & ~np.isnan(f)
    if mask is not None:
        use &= mask[1:] & mask[:-1]
    return float(np.sum(f[use] * d[use]) / 60.0)


def clock_summary(log):
    """the counts the data package publishes in clock_checks.csv"""
    d, ok = steps(log['t'])
    iv = on_intervals(log)
    s = dict(n_data_rows=len(log['t']), blocks_with_gap_over_2s=int(blocks(log['t'])[-1]),
             rows_same_time_as_previous=int(np.sum(d == 0)), max_dt_s=float(d.max()),
             missing_flags_when_recorded=int(np.isnan(log['on']).sum()),
             flow_log_on_intervals=len(iv), flow_log_on_rows=int(np.nansum(log['on'] == 1)))
    if 'applied_L_min' in log:
        s['on_rows_with_zero_applied'] = int(np.sum((log['on'] == 1) & (log['applied_L_min'] == 0)))
    return s

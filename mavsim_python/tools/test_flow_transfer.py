"""Chapter 28b: the flow model frozen on the 2024 AT-502B, scored on the 2018 AT-502B.
Plan: water_release/chap28b_plan.json. Writes chap28b_results.json and chap28b_flow.png."""
import json, os, sys
import numpy as np
from scipy.optimize import minimize
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..'))
from water_release import flight_log as FL, flow_model as FM
W = os.path.join(HERE, '..', 'water_release'); A = os.path.join(W, 'agri', 'chap28')
PLAN = json.load(open(os.path.join(W, 'chap28b_plan.json')))
P = PLAN['frozen_parameters']
MODELS = {'frozen': P, 'chapter_27_lag': FM.CH27, 'instant': FM.INSTANT}


def load(rec):
    return FL.read(os.path.join(A, f'flow_inputs_{rec}.csv'), os.path.join(A, f'flow_responses_{rec}.csv'))


def strip(s):
    return {k: v for k, v in s.items()}


def bootstrap(log, n=2000, seed=1):
    ws = [w for w in FM.windows(log) if not FM.zero_interval(log, w)]
    sc = {m: FM.score(log, p, ws=ws) for m, p in MODELS.items()}
    sq = {m: np.array(sc[m]['sq_err_by_window']) for m in MODELS}; nr = np.array(sc['frozen']['rows_by_window']); ref = sc['frozen']['steady_flow_L_min']
    rng = np.random.default_rng(seed); out = {m: [] for m in MODELS}
    for _ in range(n):
        i = rng.integers(0, len(ws), len(ws))
        for m in MODELS:
            out[m].append(100 * np.sqrt(sq[m][i].sum() / nr[i].sum()) / ref)
    q = lambda x: [float(np.quantile(x, 0.05)), float(np.quantile(x, 0.95))]
    res = {m: q(out[m]) for m in MODELS}
    for m in ('chapter_27_lag', 'instant'):
        d = np.array(out[m]) - np.array(out['frozen'])
        res[f'{m}_minus_frozen'] = q(d); res[f'{m}_minus_frozen_share_positive'] = float(np.mean(d > 0))
    return res


def thomson():
    d = json.load(open(os.path.join(W, 'agri', 'thomson_at402b_variable_rate.json')))['flow_profiles']
    out = {}
    for fig in ('fig6', 'fig7'):
        cmd = np.array(d[fig]['command_L_min'], float); act = np.array(d[fig]['actual_L_min'], float)
        t = 0.1 * np.arange(len(cmd))
        on = cmd > 0
        a = int(np.argmax(on)); c = len(on) - 1 - int(np.argmax(on[::-1])); j = min(c + 1, len(t) - 1)
        log = dict(t=t, required_L_min=np.where(on, cmd, cmd[c]), applied_L_min=act)
        w = dict(rows=np.arange(len(t)), events=[(t[a], t[j])], spans=[(a, c)], first=a, last=c)
        ref = float(np.mean(act[on]))
        out[fig] = {m: 100 * float(np.sqrt(np.mean((FM.predict_window(log, w, p) - act) ** 2))) / ref for m, p in MODELS.items()}
    return out


def refit(log):
    ws = FM.windows(log)
    keys = ('gain', 'd_on', 'd_off', 'tau', 'A', 'tau_o')
    lo = dict(gain=0.8, d_on=-0.2, d_off=-0.2, tau=0.0, A=0.0, tau_o=0.02); hi = dict(gain=1.2, d_on=0.6, d_off=0.8, tau=0.6, A=1.5, tau_o=1.0)
    full = lambda x: dict({k: float(np.clip(v, lo[k], hi[k])) for k, v in zip(keys, x)}, meter='mean')
    f = lambda x: sum(float(np.sum((FM.predict_window(log, w, full(x)) - log['applied_L_min'][w['rows']]) ** 2)) for w in ws)
    best = None
    for x0 in ([P[k] for k in keys], [1.0, 0.1, 0.2, 0.05, 0.2, 0.15]):
        r = minimize(f, x0, method='Nelder-Mead', options=dict(xatol=1e-3, fatol=1.0, maxiter=2000))
        best = r if best is None or r.fun < best.fun else best
    p = full(best.x)
    return dict(parameters=p, rms_pct=FM.score(log, p)['rms_pct'])


if __name__ == '__main__':
    L18 = load('CEN18FA339_AT502B'); L24 = load('WPR24FA201_AT502B')
    out = dict(plan=PLAN, test_2018={m: FM.score(L18, p) for m, p in MODELS.items()}, development_2024={m: FM.score(L24, p) for m, p in MODELS.items()})
    out['bootstrap_2018'] = bootstrap(L18); out['bootstrap_2024'] = bootstrap(L24)
    out['test_2018_blank_states_carried'] = FM.score(L18, P, carry=True)
    out['development_2024_with_zero_windows'] = {k: v for k, v in FM.score(L24, P, include_zero=True).items() if k in ('n_windows', 'n_events', 'rms_pct', 'volume_total_pct')}
    out['thomson_at402b_rms_pct'] = thomson()
    out['refit_on_2018'] = refit(L18)
    s = out['test_2018']; f = s['frozen']
    lpm = lambda L: (lambda x: dict(mean_L_per_m=float(x.mean()), cv_pct=float(100 * x.std() / x.mean())))((L['required_L_min'] / 60 / L['groundspeed_m_s'])[L['on'] == 1])
    out['required_litres_per_metre'] = {'2024': lpm(L24), '2018': lpm(L18)}
    out['pass'] = dict(P1_beats_baselines=bool(f['rms_pct'] < s['chapter_27_lag']['rms_pct'] and f['rms_pct'] < s['instant']['rms_pct']),
                       P2_transfers=bool(f['rms_pct'] <= 1.5 * 8.08),
                       P3_volume=bool(abs(f['volume_total_pct']) <= 2 and f['volume_window_mean_abs_pct'] <= 3),
                       P4_steady=bool(f['steady_mean_abs_pct'] <= 3))
    json.dump(out, open(os.path.join(W, 'chap28b_results.json'), 'w'), indent=1)
    short = lambda d: {k: round(v, 2) for k, v in d.items() if not isinstance(v, list)}
    for m in MODELS:
        print('2018', m, short(s[m]))
    for m in MODELS:
        print('2024', m, short(out['development_2024'][m]))
    print('bootstrap 2018', {k: np.round(v, 2).tolist() for k, v in out['bootstrap_2018'].items()})
    print('bootstrap 2024', {k: np.round(v, 2).tolist() for k, v in out['bootstrap_2024'].items()})
    print('thomson', out['thomson_at402b_rms_pct']); print('refit', out['refit_on_2018']); print('litres per metre', out['required_litres_per_metre'])
    print('pass', out['pass'])

    # figure: every 2018 window, measured against predicted
    ws = FM.windows(L18)
    fig, ax = plt.subplots(3, 4, figsize=(17, 10)); ax = ax.ravel()
    for k, w in enumerate(ws[:10]):
        r = w['rows']; t = L18['t'][r] - w['events'][0][0]
        ax[k].plot(t, L18['required_L_min'][r], color='0.6', lw=1, label='required')
        ax[k].plot(t, L18['applied_L_min'][r], 'ko', ms=3, label='reported applied')
        ax[k].plot(t, FM.predict_window(L18, w, FM.INSTANT), color='tab:orange', lw=1, ls=':', label='required while flag on')
        ax[k].plot(t, FM.predict_window(L18, w, P), color='tab:blue', lw=1.4, label='model frozen on the 2024 aircraft')
        ax[k].set_title(f'2018 aircraft, window {k + 1}: volume {f["volume_window_pct"][k]:+.1f} %', fontsize=9); ax[k].grid(alpha=.3)
        if k == 0: ax[k].legend(fontsize=7)
        if k >= 6: ax[k].set_xlabel('s after flag on')
    a = ax[10]; names = ['frozen', 'chapter_27_lag', 'instant']; x = np.arange(3)
    a.bar(x - 0.2, [out['development_2024'][m]['rms_pct'] for m in names], 0.4, label='2024 (development)', color='0.7')
    a.bar(x + 0.2, [s[m]['rms_pct'] for m in names], 0.4, label='2018 (test)', color='tab:blue')
    for i, m in enumerate(names):
        lo_, hi_ = out['bootstrap_2018'][m]; a.plot([i + 0.2, i + 0.2], [lo_, hi_], 'k-', lw=1.5)
    a.axhline(12.1, color='r', ls='--', lw=1); a.text(2.45, 12.3, 'P2 limit', color='r', fontsize=7, ha='right')
    a.set_xticks(x); a.set_xticklabels(['frozen model', 'chapter 27 lag', 'required\nwhile on'], fontsize=8); a.set_ylabel('RMS error, % of steady flow'); a.legend(fontsize=7); a.grid(alpha=.3, axis='y')
    a = ax[11]; w = ws[0]; r = w['rows']; t = L18['t'][r] - w['events'][0][0]; m = (t > -0.6) & (t < 2.0)
    a.plot(t[m], L18['applied_L_min'][r][m], 'ko-', ms=4, lw=.6, label='reported'); a.plot(t[m], FM.predict_window(L18, w, P)[m], 's-', color='tab:blue', ms=3, lw=1, label='frozen model')
    a.plot(t[m], FM.predict_window(L18, w, FM.CH27)[m], '^-', color='tab:green', ms=3, lw=1, label='chapter 27 lag')
    a.set_title('start of window 1, row by row', fontsize=9); a.legend(fontsize=7); a.grid(alpha=.3); a.set_xlabel('s after flag on')
    fig.suptitle('Chapter 28b: boom flow predicted on a second aircraft (AT-502B, 2018) by a model frozen on the first (AT-502B, 2024)', fontsize=12)
    fig.tight_layout(); fig.savefig(os.path.join(W, 'chap28b_flow.png'), dpi=110)

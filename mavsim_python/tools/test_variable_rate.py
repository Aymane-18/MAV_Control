"""
test_variable_rate
    - chapter 27: the variable-rate pass (water_release/variable_rate.py)
      against the Air Tractor 402B tests of Thomson et al. (2009, 2010).
      Plan: water_release/chap27_plan.json. Writes
      water_release/chap27_results.json and chap27_variable_rate.png.

    usage: python tools/test_variable_rate.py
"""
import os, sys, json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, os.fspath(ROOT))
from water_release import physics_config as PC
from water_release import variable_rate as VR
from water_release.spray_boom import rosin_rammler
from water_release.mixed_boom import layout, spray_mixed, area_flow_shares
from water_release.parallel import run_cases

WR = ROOT / 'water_release'
D = json.load(open(WR / 'agri' / 'thomson_at402b_variable_rate.json'))
B25 = json.load(open(WR / 'agri' / 'butts2022_at802a.json'))
SPAN, MASS, BOOM, SWATH, LEAD, ZONE = 15.54, 3600.0, 0.75, 18.3, 0.5, 81.0
N, LEN = 200000, 160.0
IN = 0.0254
AREA = (19 * 0.078 ** 2 + 38 * 0.125 ** 2) * np.pi / 4 * IN ** 2          # total orifice area (m2)
DT = 0.01


def kernel_run(rate_L_ha, U=65.0, height=3.0, cross=3.0, along=0.0, seed=1, n=None):
    """the throw distribution of the AT-402B boom at one application rate: (offsets, share)"""
    flow = VR.required_flow(rate_L_ha, SWATH, U) / 60000.0                # m3/s
    P = 0.5 * 1000.0 * (flow / (0.8 * AREA)) ** 2
    wind = (along, -cross)
    wake = PC.make_model(SPAN, MASS, U, wind)[0]
    G = {g['orifice']: g for g in B25['nozzle_groups']}
    yy, orifice = layout(57, BOOM * SPAN, [0.125, 0.125, 0.078])
    r = spray_mixed(yy, orifice, {o: rosin_rammler(g['Dv10_um'] * 1e-6, g['Dv90_um'] * 1e-6) for o, g in G.items()}, flow,
                    shares=area_flow_shares(orifice), n_drops=n or N, seed=seed, U=U, height_m=height, P_pa=P, deflection_deg=0.0,
                    pass_length_m=LEN, wind=wind, T_a=298.15, RH=0.5, wake=wake, solids=0.01, y_stop=-200.0, **PC.flight_kwargs())
    off, share = VR.throw_kernel(r, SWATH / 2, LEN)
    c = np.cumsum(share) / share.sum()
    return dict(off=off.tolist(), share=share.tolist(), landed_in_band=float(share.sum()), P_kPa=P / 1e3,
                throw_p10=float(np.interp(0.1, c, off)), throw_p50=float(np.interp(0.5, c, off)), throw_p90=float(np.interp(0.9, c, off)))


def K(run):
    return np.array(run['off']), np.array(run['share'])


# ------------------------------------------------------------------ A
def check_A():
    p6, p7 = D['flow_profiles']['fig6'], D['flow_profiles']['fig7']
    t6, c6, a6 = 0.1 * np.arange(len(p6['command_L_min'])), np.array(p6['command_L_min'], float), np.array(p6['actual_L_min'], float)
    t7, c7, a7 = 0.1 * np.arange(len(p7['command_L_min'])), np.array(p7['command_L_min'], float), np.array(p7['actual_L_min'], float)
    tau, delay, rms6 = VR.fit_lag(t6, c6, a6)
    pred7 = VR.predict_trace(t7, c7, tau, delay)
    on = c7 > 0
    rms7 = float(np.sqrt(np.mean((pred7 - a7)[on] ** 2)))
    ratio_meas, ratio_model = float(a7.sum() / c7.sum()), float(pred7.sum() / c7.sum())
    first = np.where(on)[0][:10]
    return dict(tau_s=tau, delay_s=delay, rms_fig6_L_min=rms6, rms_fig6_pct=100 * rms6 / c6[c6 > 0].mean(),
                rms_fig7_L_min=rms7, rms_fig7_pct=100 * rms7 / c7[on].mean(),
                rms_fig7_first_zone_L_min=float(np.sqrt(np.mean((pred7 - a7)[first] ** 2))),
                area_ratio_fig7_measured=ratio_meas, area_ratio_fig7_model=ratio_model,
                areas_command=dict(fig6=float(c6.sum() * 0.1), fig7=float(c7.sum() * 0.1)),
                pred7=pred7.tolist(), pred6=VR.predict_trace(t6, c6, tau, delay).tolist(),
                passed=bool(100 * rms7 / c7[on].mean() <= 10.0 and abs(ratio_model - ratio_meas) <= 0.02))


# ------------------------------------------------------------------ B
def four_zone(rates, s0=150.0):
    return VR.Prescription(s0 + ZONE * np.arange(5), rates)


def check_B(n_phase=200):
    err = []
    for U, rates in ((67.9, [28, 47, 56, 37]), (64.3, [37, 56, 47, 28])):
        fl = VR.steady_pass(U, 3.0, (150 + 4 * ZONE + 150) / U, DT)
        presc = four_zone(rates)
        need = sum(VR.required_flow(r, SWATH, U) * ZONE / U for r in rates)
        for ph in (np.arange(n_phase) + 0.5) / n_phase * 0.2:
            cmd = VR.command(fl, presc, SWATH, LEAD, 5.0, 0.0, ph)
            err.append(100 * (cmd.sum() * DT / need - 1))
    err = np.array(err)
    pub = D['flow_passes']['published_means']
    m = float(np.abs(err).mean())
    return dict(model_mean_abs_pct=m, model_mean_pct=float(err.mean()), model_range_pct=[float(err.min()), float(err.max())],
                published_mean_abs_pct=pub['timing_abs'], published_mean_pct=pub['timing'], published_passes_pct=D['flow_passes']['timing_error_pct'],
                passed=bool(pub['timing_abs'] / 2 <= m <= pub['timing_abs'] * 2))


# ------------------------------------------------------------------ C
def onset_errors(U, rate, kernel, tau, delay, latency_s, threshold=0.1, n_phase=40):
    """boundary minus onset (m), as the paper signs it, for fixes at every phase"""
    b = 300.0
    presc = VR.Prescription([b, b + 400.0], [rate])
    fl = VR.steady_pass(U, 3.0, 9.0, DT)
    out = []
    for ph in (np.arange(n_phase) + 0.5) / n_phase * 0.2:
        cmd = VR.command(fl, presc, SWATH, LEAD, 5.0, latency_s, ph)
        q = VR.boom_flow(cmd, DT, tau, delay)
        g, dep = VR.deposit(fl, q, kernel, SWATH, s_range=(150.0, 480.0))
        out.append(b - VR.onset_position(g, dep, rate * kernel[1].sum(), threshold, 2.0, origin=b))
    return np.array(out)


def check_C(runs, tau, delay):
    bp = D['boundary_passes']; lat = D['gps_latency_quoted']
    ew, ns = np.array(bp['east_west']['errors_m'], float), np.array(bp['north_south']['errors_m'], float)
    U_ew, U_ns = bp['east_west']['ground_speed_m_s'], 64.0
    k56, k28 = K(runs['rate|56']), K(runs['rate|28'])
    e_ew = onset_errors(U_ew, 56, k56, tau, delay, lat['east_west_m'] / U_ew)
    e_ns = onset_errors(U_ns, 28, k28, tau, delay, lat['north_south_m'] / U_ns)
    c1 = dict(east_west=dict(model_mean_m=float(e_ew.mean()), model_sd_m=float(e_ew.std()), measured_mean_m=float(ew.mean()), measured_sd_m=float(ew.std(ddof=1))),
              north_south=dict(model_mean_m=float(e_ns.mean()), model_sd_m=float(e_ns.std()), measured_mean_m=float(ns.mean()), measured_sd_m=float(ns.std(ddof=1))))
    c1['passed'] = bool(abs(e_ew.mean() - ew.mean()) <= 6.4 and abs(e_ns.mean() - ns.mean()) <= 6.4)
    # the lead-time budget, in seconds, east-west
    e0 = onset_errors(U_ew, 56, k56, tau, delay, 0.0)
    c1['zero_latency'] = dict(east_west_mean_m=float(e0.mean()), north_south_mean_m=float(onset_errors(U_ns, 28, k28, tau, delay, 0.0).mean()))
    # C2: one delay from the east-west passes
    sys_delay = (e0.mean() - ew.mean()) / U_ew                       # each second of delay moves the onset U metres later
    for _ in range(3):                                              # the delay acts in whole steps; settle it
        sys_delay += (onset_errors(U_ew, 56, k56, tau, delay, sys_delay).mean() - ew.mean()) / U_ew
    sys_delay = round(sys_delay / DT) * DT
    f_ew = onset_errors(U_ew, 56, k56, tau, delay, sys_delay)
    f_ns = onset_errors(U_ns, 28, k28, tau, delay, sys_delay)
    c2 = dict(system_delay_s=float(sys_delay), east_west_fitted_mean_m=float(f_ew.mean()), east_west_sd_m=float(f_ew.std()),
              north_south_model_mean_m=float(f_ns.mean()), north_south_model_sd_m=float(f_ns.std()), north_south_measured_mean_m=float(ns.mean()),
              measured_sd_m=dict(east_west=float(ew.std(ddof=1)), north_south=float(ns.std(ddof=1))),
              passed=bool(abs(f_ns.mean() - ns.mean()) <= 6.4))
    budget = dict(lead_s=LEAD, mean_wait_for_a_fix_s=0.1, quoted_latency_s=dict(east_west=lat['east_west_m'] / U_ew, north_south=lat['north_south_m'] / U_ns),
                  system_delay_fitted_s=float(sys_delay), flow_delay_s=delay, flow_time_constant_s=tau,
                  throw_p10_m=dict(rate_56=runs['rate|56']['throw_p10'], rate_28=runs['rate|28']['throw_p10']))
    sens = {}
    for name, key56, key28 in (('height_2', 'h2|56', 'h2|28'), ('height_4.6', 'h4.6|56', 'h4.6|28'), ('cross_1', 'c1|56', 'c1|28'), ('cross_5', 'c5|56', 'c5|28')):
        sens[name] = dict(east_west=float(onset_errors(U_ew, 56, K(runs[key56]), tau, delay, lat['east_west_m'] / U_ew).mean()),
                          north_south=float(onset_errors(U_ns, 28, K(runs[key28]), tau, delay, lat['north_south_m'] / U_ns).mean()))
    for th in (0.02, 0.5):
        sens[f'threshold_{th}'] = dict(east_west=float(onset_errors(U_ew, 56, k56, tau, delay, lat['east_west_m'] / U_ew, th).mean()),
                                       north_south=float(onset_errors(U_ns, 28, k28, tau, delay, lat['north_south_m'] / U_ns, th).mean()))
    c1['sensitivities_mean_m'] = sens
    return c1, c2, budget


# ------------------------------------------------------------------ D
def check_D(tau, delay):
    rows, agree, diffs = [], 0, []
    for direction, z in D['zones_2010']['before'].items():
        U = 65.0
        F = np.array([VR.required_flow(r, SWATH, U) for r in z['rates_L_ha']])
        T = np.array(z['required']) / F                               # how long each rate was commanded
        t = np.arange(0.0, 1.0 + T.sum() + 1.0, DT)
        edges = 1.0 + np.concatenate(([0.0], np.cumsum(T)))
        i = np.searchsorted(edges, t, side='right') - 1
        cmd = np.where((i >= 0) & (i < 4), F[np.clip(i, 0, 3)], 0.0)
        q = VR.boom_flow(cmd, DT, tau, delay)
        for zi in range(4):
            m = (t >= edges[zi]) & (t < edges[zi + 1])
            e = 100 * (q[m].sum() / cmd[m].sum() - 1)
            pub = z['error_pct'][zi]
            agree += int(np.sign(round(e, 1)) == np.sign(pub) or abs(pub) < 1.0 and abs(e) < 1.0)
            diffs.append(abs(e - pub))
            rows.append(dict(direction=direction, zone=zi + 1, rate_L_ha=z['rates_L_ha'][zi], commanded_s=float(T[zi]), model_pct=float(e), published_pct=pub))
    return dict(rows=rows, sign_agrees=agree, mean_abs_difference_points=float(np.mean(diffs)), duration_sum_s={d: float(sum(r['commanded_s'] for r in rows if r['direction'] == d)) for d in D['zones_2010']['before']},
                passed=bool(agree >= 6 and np.mean(diffs) <= 4.0))


# ------------------------------------------------------------------ what if
def rate_kernel(runs):
    ks = {r: K(runs[f'rate|{r}']) for r in (28, 37, 47, 56)}
    return ks


def lay(fl, presc, runs, tau, delay, sys_delay, gps_hz=5.0, lead=LEAD, phase=0.07, interpolate=False, hold_flow=None, kernel=None):
    cmd = VR.command(fl, presc, SWATH, lead, gps_hz, sys_delay, phase, interpolate)
    if hold_flow is not None:                                         # the flow not following ground speed: set for a fixed speed
        cmd = cmd / np.maximum(fl['Vg'][np.clip(np.arange(len(cmd)) - int(round(sys_delay / DT)), 0, None)], 1.0) * hold_flow
    q = VR.boom_flow(cmd, DT, tau, delay)
    g, dep = VR.deposit(fl, q, kernel or K(runs['rate|47']), SWATH)
    return cmd, q, g, dep


def what_if(runs, tau, delay, sys_delay):
    out = {}
    rates = [28, 47, 56, 37]
    U = 65.0
    kn = K(runs['rate|47'])
    norm = kn[1].sum()
    acc = lambda g, dep, presc: VR.zone_accuracy(g, dep / norm, presc)
    phases = (np.arange(20) + 0.5) / 20
    fl = VR.steady_pass(U, 3.0, (150 + 4 * ZONE + 150) / U, DT)
    presc = four_zone(rates)
    out['gps_rate'] = {}
    for hz in (5.0, 10.0, 20.0):
        out['gps_rate'][f'{hz:g}'] = float(np.mean([acc(*lay(fl, presc, runs, tau, delay, sys_delay, hz, phase=p / hz)[2:], presc) for p in phases]))
    out['gps_rate']['dead_reckoning'] = float(acc(*lay(fl, presc, runs, tau, delay, sys_delay, interpolate=True)[2:], presc))
    out['lead'] = {f'{ld:g}': float(np.mean([acc(*lay(fl, presc, runs, tau, delay, sys_delay, lead=ld, phase=p / 5)[2:], presc) for p in phases])) for ld in (0.3, 0.4, 0.5, 0.6, 0.7)}
    out['zone_length'] = {}
    for L in (40.0, 81.0, 162.0):
        pz = VR.Prescription(150.0 + L * np.arange(5), rates)
        fz = VR.steady_pass(U, 3.0, (300 + 4 * L) / U, DT)
        out['zone_length'][f'{L:g}'] = float(np.mean([acc(*lay(fz, pz, runs, tau, delay, sys_delay, phase=p / 5)[2:], pz) for p in phases]))
    # a wind that changes along the track: the aircraft flies into it part way through a uniform block
    out['wind_change'] = {}
    block = VR.Prescription([150.0, 1350.0], [47.0])
    for name, dw in (('headwind_5', -5.0), ('tailwind_5', 5.0)):
        fw = VR.fly_pass(U, 3.0, 26.0, wind_along=lambda s, t, dw=dw: dw * float(np.clip((s - 500.0) / 100.0, 0.0, 1.0)), dt=DT)
        row = dict(ground_speed_end=float(fw['Vg'][-1]), ground_speed_min=float(fw['Vg'].min()), ground_speed_max=float(fw['Vg'].max()),
                   height_min=float(fw['h'].min()), height_max=float(fw['h'].max()))
        for label, hold in (('flow_follows_speed', None), ('flow_held', U)):
            cmd, q, g, dep = lay(fw, block, runs, tau, delay, sys_delay, hold_flow=hold)
            m = (g > 700) & (g < 1300)
            row[label] = dict(rate_after_change_L_ha=float((dep / norm)[m].mean()), worst_error_pct=float(100 * np.abs((dep / norm)[m] / 47.0 - 1).max()))
        row['profile'] = dict(s=fw['s'][::25].tolist(), Vg=fw['Vg'][::25].tolist(), h=fw['h'][::25].tolist())
        out['wind_change'][name] = row
    out['throw_with_wind_along'] = {k: dict(p10=runs[k]['throw_p10'], p50=runs[k]['throw_p50'], p90=runs[k]['throw_p90']) for k in ('rate|47', 'head3|47', 'tail3|47')}
    out['throw_by_rate'] = {str(r): dict(p10=runs[f'rate|{r}']['throw_p10'], p50=runs[f'rate|{r}']['throw_p50'], p90=runs[f'rate|{r}']['throw_p90'],
                                         P_kPa=runs[f'rate|{r}']['P_kPa'], landed_in_band=runs[f'rate|{r}']['landed_in_band']) for r in rates}
    cmd, q, g, dep = lay(fl, presc, runs, tau, delay, sys_delay)
    out['example'] = dict(t=fl['t'][::5].tolist(), s=fl['s'][::5].tolist(), command=cmd[::5].tolist(), flow=q[::5].tolist(), grid=g.tolist(), deposit=(dep / norm).tolist(),
                          edges=presc.edges.tolist(), rates=rates)
    return out


def flight_checks():
    """the flight model on cases with known answers"""
    f = VR.fly_pass(65.0, 3.0, 30.0)
    g = VR.fly_pass(65.0, 3.0, 120.0, wind_along=lambda s, t: -5.0 if s > 300 else 0.0)
    i = int(np.searchsorted(g['s'], 300.0))
    return dict(trim_drift_speed=float(abs(f['V'] - 65).max()), trim_drift_height=float(abs(f['h'] - 3).max()),
                step_headwind=dict(ground_speed_just_after=float(g['Vg'][i + 3]), airspeed_just_after=float(g['V'][i + 3]),
                                   airspeed_end=float(g['V'][-1]), ground_speed_end=float(g['Vg'][-1])),
                passed=bool(abs(f['V'] - 65).max() < 1e-6 and abs(g['Vg'][i + 3] - 65) < 0.1 and abs(g['V'][i + 3] - 70) < 0.1 and abs(g['V'][-1] - 65) < 1.0))


def main():
    out = dict(plan='water_release/chap27_plan.json', model=PC.describe())
    out['flight_checks'] = flight_checks(); print('flight', out['flight_checks'], flush=True)
    A = check_A(); out['A_flow_response'] = A
    print('A', {k: v for k, v in A.items() if not k.startswith('pred')}, flush=True)
    tau, delay = A['tau_s'], A['delay_s']
    B = check_B(); out['B_rate_timing'] = B; print('B', B, flush=True)
    Dz = check_D(tau, delay); out['D_zones_2008'] = Dz; print('D', json.dumps(Dz), flush=True)

    jobs = {f'rate|{r}': dict(rate_L_ha=r) for r in (28, 37, 47, 56)}
    for r in (28, 56):
        jobs[f'h2|{r}'] = dict(rate_L_ha=r, height=2.0); jobs[f'h4.6|{r}'] = dict(rate_L_ha=r, height=4.6)
        jobs[f'c1|{r}'] = dict(rate_L_ha=r, cross=1.0); jobs[f'c5|{r}'] = dict(rate_L_ha=r, cross=5.0)
    jobs['head3|47'] = dict(rate_L_ha=47, along=-3.0); jobs['tail3|47'] = dict(rate_L_ha=47, along=3.0)
    jobs['seed2|56'] = dict(rate_L_ha=56, seed=7)
    keys = list(jobs); print(len(keys), 'spray runs', flush=True)
    runs = dict(zip(keys, run_cases(kernel_run, [jobs[k] for k in keys], progress=lambda k, n: print(f'  {k}/{n}', flush=True))))
    out['throw'] = runs
    C1, C2, budget = check_C(runs, tau, delay)
    out['C1_onset_without_calibration'], out['C2_onset_after_one_calibration'], out['lead_time_budget'] = C1, C2, budget
    print('C1', json.dumps(C1)); print('C2', json.dumps(C2)); print('budget', json.dumps(budget), flush=True)
    W = what_if(runs, tau, delay, C2['system_delay_s']); out['what_if'] = W
    print('what if', json.dumps({k: v for k, v in W.items() if k != 'example' and k != 'wind_change'}))
    print('wind', json.dumps({k: {a: b for a, b in v.items() if a != 'profile'} for k, v in W['wind_change'].items()}), flush=True)
    json.dump(out, open(WR / 'chap27_results.json', 'w'))

    fig, ax = plt.subplots(2, 3, figsize=(17, 9))
    p7 = D['flow_profiles']['fig7']; t7 = 0.1 * np.arange(len(p7['command_L_min']))
    a = ax[0, 0]
    a.step(t7, p7['command_L_min'], where='post', color='0.5', label='command (logged)')
    a.plot(t7, p7['actual_L_min'], 'k.-', label='boom flow, measured')
    a.plot(t7, A['pred7'], 'C0-', label=f"model, fitted on the other pass\n(delay {delay:.2f} s, time constant {tau:.2f} s)")
    a.set_xlabel('time (s)'); a.set_ylabel('flow (L/min)'); a.set_title('A: flow response, the pass held back'); a.legend(fontsize=8)
    a = ax[0, 1]
    a.bar([0, 1], [B['model_mean_abs_pct'], B['published_mean_abs_pct']], color=['C0', 'k'])
    a.set_xticks([0, 1]); a.set_xticklabels(['model:\n5 Hz fixes alone', 'published,\nsix passes'])
    a.plot(np.full(6, 1.3), np.abs(B['published_passes_pct']), 'k.'); a.set_ylabel('mean |commanded - prescribed| (%)'); a.set_title('B: rate-change timing')
    a = ax[0, 2]
    bp = D['boundary_passes']
    for x0, key, col in ((0, 'east_west', 'C1'), (4, 'north_south', 'C2')):
        e = np.array(bp[key]['errors_m'], float)
        a.plot(np.full(len(e), x0), e, 'k.'); a.errorbar([x0 + 0.3], [e.mean()], yerr=[e.std(ddof=1)], fmt='ks', capsize=4)
        a.errorbar([x0 + 1], [C1[key]['model_mean_m']], yerr=[C1[key]['model_sd_m']], fmt='s', color='C3', capsize=4)
    a.errorbar([2], [C2['east_west_fitted_mean_m']], yerr=[C2['east_west_sd_m']], fmt='s', color='C0', capsize=4)
    a.errorbar([6], [C2['north_south_model_mean_m']], yerr=[C2['north_south_model_sd_m']], fmt='s', color='C0', capsize=4)
    a.axhline(0, color='0.6', lw=0.8); a.set_xticks([0.3, 1, 2, 4.3, 5, 6]); a.set_xticklabels(['measured', 'quoted\nlatency', 'one delay\n(fitted here)', 'measured', 'quoted\nlatency', 'one delay\n(predicted)'], fontsize=8)
    a.set_ylabel('boundary - spray onset (m); negative = late'); a.set_title('C: where the spray starts. Left east-west, right north-south')
    a = ax[1, 0]
    rows = Dz['rows']
    a.plot([r['published_pct'] for r in rows], [r['model_pct'] for r in rows], 'o'); lim = [-18, 12]; a.plot(lim, lim, color='0.6', lw=0.8)
    a.axhline(0, color='0.8', lw=0.6); a.axvline(0, color='0.8', lw=0.6)
    a.set_xlabel('published zone error (%)'); a.set_ylabel('model zone error (%)'); a.set_title('D: zone by zone, 2008 test before the controller change')
    a = ax[1, 1]
    ex = W['example']
    a.step(ex['edges'], ex['rates'] + [ex['rates'][-1]], where='post', color='k', label='prescription')
    a.plot(ex['grid'], ex['deposit'], 'C0', label='deposit, share landing in the swath = 1')
    a.set_xlim(100, 150 + 4 * ZONE + 60); a.set_xlabel('along the track (m)'); a.set_ylabel('rate (L/ha)'); a.set_title('four zones at 65 m/s, fixes at 5 Hz'); a.legend(fontsize=8)
    a = ax[1, 2]
    for name, col in (('headwind_5', 'C3'), ('tailwind_5', 'C2')):
        pr = W['wind_change'][name]['profile']
        a.plot(pr['s'], pr['Vg'], col, label=name.replace('_', ' ') + ' m/s from 500 m')
    a.set_xlabel('along the track (m)'); a.set_ylabel('ground speed (m/s)'); a.set_title('flight model: flying into a wind change'); a.legend(fontsize=8)
    fig.suptitle('Chapter 27: a variable-rate pass, from the flight to the deposit')
    fig.tight_layout(); fig.savefig(WR / 'chap27_variable_rate.png', dpi=110)


if __name__ == '__main__':
    main()

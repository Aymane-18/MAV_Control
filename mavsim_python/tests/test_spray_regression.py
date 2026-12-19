"""Regression tests for the faults found in the chapter 27b review. Fast:
run with  python -m pytest tests/test_spray_regression.py  from mavsim_python."""
import os, sys
from pathlib import Path
sys.path.insert(0, os.fspath(Path(__file__).resolve().parents[1]))
import numpy as np
import pytest
from water_release import swath as SW
from water_release import variable_rate as VR
from water_release.spray_boom import spray, fate_by_release


# ---- release timing and accounting
@pytest.mark.parametrize('U', [50.0, 58.0, 64.7, 67.9, 71.5])
def test_release_spans_the_pass(U):
    r = spray(U=U, height_m=3.0, pass_length_m=100.0, n_drops=4000, evaporate=False, seed=2)
    x = r['x_release_all']
    assert x.min() >= 0.0 and x.max() <= 100.0
    assert x.max() > 100.0 - 1.5 * U * r['dt_release'] * 0.2 - 0.5      # the last step reaches the end
    assert abs(r['dt_release'] * round(r['pass_s'] / r['dt_release']) - r['pass_s']) < 1e-9
    # every release step carries the same volume, and the steps tile the pass exactly
    n = int(round(r['pass_s'] / r['dt_release']))
    h, _ = np.histogram(x, bins=np.linspace(0, 100, n + 1), weights=r['w_start'])
    assert np.allclose(h, r['applied_m3'] / n, rtol=1e-9)
    assert abs(r['w_start'].sum() - r['applied_m3']) < 1e-9 * r['applied_m3']


def test_fate_by_release_sums_to_one_and_is_never_negative():
    r = spray(U=58.0, height_m=4.0, pass_length_m=100.0, n_drops=6000, wind=(0.0, -3.0), seed=3, y_stop=-60.0)
    f = fate_by_release(r, (30.0, 70.0), [-60.0, -9.0, 9.0])
    parts = f['landed_in'] + [f['landed_elsewhere'], f['not_landed']]
    assert min(parts) >= 0.0
    assert abs(sum(parts) - 1.0) < 1e-12


# ---- overlap with the wind fixed on the ground
def _gauss(y, c, s=4.0):
    return np.exp(-0.5 * ((y - c) / s) ** 2)


def test_back_and_forth_needs_the_reverse_pattern():
    y = np.arange(-60, 60, 0.25) + 0.125
    with pytest.raises(ValueError):
        SW.overlap(y, _gauss(y, 0.0), 12.0, 'back_and_forth')


def test_wind_displacement_is_not_mirrored_on_the_return_pass():
    """a symmetric aircraft in a steady crosswind lays the same displaced pattern both ways,
    so flying back and forth is as even as flying a racetrack"""
    y = np.arange(-80, 80, 0.25) + 0.125
    dep = _gauss(y, -8.0)                                              # displaced 8 m downwind
    for L in (8.0, 12.0, 16.0):
        assert abs(SW.cv(y, dep, L, 'back_and_forth', dep) - SW.cv(y, dep, L)) < 1e-6
    # the old behaviour (mirroring the displacement) is clearly different, so the test can tell them apart
    assert SW.cv(y, dep, 12.0, 'back_and_forth', SW.mirrored(y, dep)) > SW.cv(y, dep, 12.0) + 0.05


def test_one_sided_aircraft_in_still_air_still_differs():
    y = np.arange(-60, 60, 0.05) + 0.025
    one_sided = np.where((y > 0) & (y < 10), 1.0, 0.0)
    assert abs(SW.cv(y, one_sided, 10.0) - SW.cv(y, one_sided, 10.0, 'back_and_forth', SW.mirrored(y, one_sided))) > 0.05


# ---- controller
def _accelerating(v0=60.0, a=4.0, T=8.0, dt=0.01):
    t = np.arange(int(round(T / dt)) + 1) * dt
    v = v0 + a * t
    return dict(t=t, s=v0 * t + 0.5 * a * t ** 2, Vg=v, h=np.full(len(t), 3.0))


def test_dead_reckoning_reads_nothing_newer_than_the_last_fix():
    fl = _accelerating()
    presc = VR.Prescription([200.0, 400.0], [40.0])
    hz, phase, lead = 2.0, 0.13, 0.0
    cmd = VR.command(fl, presc, 18.3, lead, hz, 0.0, phase, interpolate=True)
    on = fl['t'][np.argmax(cmd > 0)]
    # by hand: from the last fix before the switch, position carried forward at that fix's speed
    tf = phase + np.floor((on - phase) * hz + 1e-9) / hz
    s_f, v_f = 60 * tf + 2 * tf ** 2, 60 + 4 * tf
    assert abs((tf + (200.0 - s_f) / v_f) - on) <= 0.011
    # the true position reaches the boundary earlier (the aircraft is speeding up); reading it would be cheating
    t_true = fl['t'][np.argmax(fl['s'] >= 200.0)]
    assert on > t_true + 0.005
    # changing the future of the flight after the last fix must not change the command before the next one
    fl2 = {k: v.copy() for k, v in fl.items()}
    i = int(round((tf + 0.01) / 0.01)); j = int(round((tf + 0.5 - 0.01) / 0.01))
    fl2['s'][i:j] += 50.0; fl2['Vg'][i:j] += 20.0
    cmd2 = VR.command(fl2, presc, 18.3, lead, hz, 0.0, phase, interpolate=True)
    assert np.array_equal(cmd[i:j], cmd2[i:j])


def test_dead_reckoning_equals_true_position_at_constant_speed():
    fl = VR.steady_pass(65.0, 3.0, 8.0)
    presc = VR.Prescription([150.0, 231.0, 312.0], [28.0, 47.0])
    a = VR.command(fl, presc, 18.3, 0.5, 5.0, 0.0, 0.07, interpolate=True)
    on = fl['t'][np.argmax(a > 0)]
    assert abs(on - (0.07 + (150.0 - 0.5 * 65.0 - 65.0 * 0.07) / 65.0)) <= 0.011


# ---- flow and deposit
def test_lag_fit_recovers_a_known_lag():
    t = 0.1 * np.arange(60)
    cmd = np.where((t >= 0.5) & (t < 2), 200.0, np.where((t >= 2) & (t < 4), 350.0, 0.0))
    act = VR.predict_trace(t, cmd, 0.12, 0.03)
    tau, delay, rms = VR.fit_lag(t, cmd, act)
    assert abs(tau - 0.12) < 0.006 and abs(delay - 0.03) < 0.011 and rms < 1e-6


def test_deposit_has_no_ripple_and_conserves_volume():
    fl = VR.steady_pass(65.0, 3.0, 10.0)                              # 0.65 m a step against 0.5 m cells
    flow = np.full(len(fl['t']), 300.0)
    off = np.arange(-40, 80, 0.5) + 0.25
    ker = (off, np.where(np.abs(off - 2.25) < 0.1, 1.0, 0.0))
    g, dep = VR.deposit(fl, flow, ker, 18.3)
    mid = (g > 100) & (g < 500)
    assert dep[mid].std() / dep[mid].mean() < 1e-6
    assert abs(dep[mid].mean() - 300.0 / 60.0 / 65.0 / 18.3 / 1e-4) < 1e-6 * dep[mid].mean()
    assert abs(dep.sum() * 0.5 * 18.3 * 1e-4 - 300.0 / 60.0 * 10.0) < 1e-3


def test_zero_command_shuts_the_flow_without_a_tail():
    cmd = np.concatenate((np.zeros(50), np.full(200, 250.0), np.zeros(50)))
    q = VR.boom_flow(cmd, 0.01, 0.1)
    assert q[251] == 0.0 and q[249] > 200.0


# ---- chapter 27c: uneven clocks, the half-cell offset, recorder logs
from water_release import flight_log as FL
import csv
AGRI = Path(__file__).resolve().parents[1] / 'water_release' / 'agri' / 'chap28'


def _uneven_pass(seed=3):
    rng = np.random.default_rng(seed)
    step = rng.choice([0.05, 0.1, 0.2, 0.4, 0.8], size=120)
    t = np.concatenate(([0.0], np.cumsum(step)))
    return dict(t=t, s=60.0 * t, Vg=np.full(len(t), 60.0)), step


def test_one_litre_on_uneven_steps_is_one_litre_on_the_ground():
    fl, step = _uneven_pass()
    flow = np.full(len(fl['t']), 60.0 / fl['t'][-1])                    # one litre over the record
    ker = (np.arange(-10, 10.01, 0.5), np.where(np.abs(np.arange(-10, 10.01, 0.5)) < 0.1, 1.0, 0.0))
    g, dep = VR.deposit(fl, flow, ker, 18.3)
    assert abs(dep.sum() * 0.5 * 18.3 * 1e-4 - 1.0) < 1e-9


@pytest.mark.parametrize('first', [-40.0, -39.75, -39.9])
def test_a_point_release_lands_where_the_throw_puts_it(first):
    fl = VR.steady_pass(50.0, 3.0, 4.0)
    flow = np.where(np.abs(fl['s'] - 100.0) < 0.26, 300.0, 0.0)         # released within a quarter metre of 100 m
    off = first + 0.5 * np.arange(240)
    j = np.argmin(np.abs(off - 7.0))
    ker = (off, np.where(np.arange(240) == j, 1.0, 0.0))                # thrown off[j] metres forward
    g, dep = VR.deposit(fl, flow, ker, 18.3)
    centre = np.sum(g * dep) / dep.sum()
    assert abs(centre - (100.0 + off[j])) < 0.005


def test_throw_kernel_cells_sit_on_whole_multiples():
    rng = np.random.default_rng(0)
    xr = rng.uniform(0, 100, 20000)
    res = dict(x_release=xr, x=xr + 3.0, y=np.zeros(20000), w_tracer=np.ones(20000), applied_m3=20000.0)
    off, share = VR.throw_kernel(res, 5.0, 100.0)
    assert abs(off[np.argmax(share)] - 3.0) < 1e-9 and abs(off[0] / 0.5 - round(off[0] / 0.5)) < 1e-9
    assert abs(share.sum() - 1.0) < 0.02


@pytest.mark.parametrize('rec', ['WPR24FA201_AT502B', 'CEN18FA339_AT502B'])
def test_reader_reproduces_the_published_clock_checks(rec):
    log = FL.read(AGRI / f'flow_inputs_{rec}.csv', AGRI / f'flow_responses_{rec}.csv')
    want = {r['record']: r for r in csv.DictReader(open(AGRI / 'clock_checks.csv'))}[rec]
    got = FL.clock_summary(log)
    for k, v in got.items():
        assert abs(float(want[k]) - v) < 0.051, k
    n = sum(1 for r in csv.DictReader(open(AGRI / 'spray_intervals.csv')) if r['record'] == rec)
    assert len(FL.on_intervals(log)) == n


def test_a_repeated_time_adds_no_volume_and_a_gap_is_not_integrated():
    t = np.array([0.0, 1.0, 1.0, 2.0, 60.0, 61.0])
    q = np.array([60.0, 60.0, 600.0, 60.0, 60.0, 60.0])                 # the repeated row carries a wild value
    assert abs(FL.integrate(t, np.full(6, 60.0)) - 3.0) < 1e-12         # 2 s + 1 s; the 58 s gap is left out
    assert FL.integrate(t, q) == pytest.approx(1.0 + 0.0 + 5.5 + 1.0)   # trapezoids over 1 s, 0 s, 1 s, then 1 s after the gap
    assert list(FL.blocks(t)) == [1, 1, 1, 1, 2, 2]


def test_blank_states_are_unknown_unless_carried():
    log = dict(t=np.arange(6.0), on=np.array([0, 1, np.nan, 1, 0, np.nan]))
    assert FL.on_intervals(log) == [(1, 1), (3, 3)]
    assert FL.on_intervals(log, carry=True) == [(1, 3)]
    assert np.isnan(FL.state(log)[2]) and FL.state(log, carry=True)[5] == 0
    on = FL.state(log) == 1
    assert FL.integrate(log['t'], np.full(6, 60.0), on) == 0.0          # no step has both ends known to be on
    assert FL.integrate(log['t'], np.full(6, 60.0), FL.state(log, carry=True) == 1) == pytest.approx(2.0)

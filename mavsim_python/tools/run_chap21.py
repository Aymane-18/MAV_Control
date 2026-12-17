"""
run_chap21
    - chapter 21: coupled water release on the Ranger 2400 flown by the
      rebuilt INAV autopilot. Runs the scenarios, the numerical checks, and
      writes water_release/chap21_report.md and chap21_release.png

    usage: python tools/run_chap21.py
"""
import os, sys, json, copy
from pathlib import Path
sys.path.insert(0, os.fspath(Path(__file__).parents[1]))
import numpy as np
import warnings; warnings.filterwarnings('ignore')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from flight_data.idfds import load_lap
import parameters.ranger2400_parameters as P
from water_release.coupled import run

DATA_DIR = os.fspath(Path(__file__).parents[2] / 'data' / 'IDF_DS' / 'Speedybee DataSet')
here = Path(__file__).parents[1] / 'water_release'
LAP, LEG, RELEASE_AT, DURATION = 90, 3, 20.0, 60.0
env = json.load(open(here / 'identified_envelope.json'))
coeffs = P.load_identified()['coefficients']
rec = load_lap(DATA_DIR, LAP)
s = rec.streams['telemetry']
t_start = s.t[np.argmax(s['waypoint'] == LEG)] + 2.0

SCENARIOS = [
    ('keep the water', dict(release=False)),
    ('jet down', dict()),
    ('jet down, force -20 %', dict(force_scale=0.8)),
    ('jet down, adiabatic air', dict(polytropic=1.4)),
    ('jet aft', dict(direction=(-1.0, 0.0, 0.0))),
    ('gravity dump (3 cm door)', dict(mode='gravity', outlet_diameter=0.03)),
    ('no water carried', dict(release=False, water_kg=0.0)),
]
names = [n for n, _ in SCENARIOS]
r = run(rec, coeffs, t_start, DURATION, RELEASE_AT, [copy.deepcopy(a) for _, a in SCENARIOS])
t = r['t'][:, 0]
after = t >= RELEASE_AT
base = names.index('keep the water')

# ---- numerical checks
r2 = run(rec, coeffs, t_start, DURATION, RELEASE_AT, [copy.deepcopy(SCENARIOS[1][1]), copy.deepcopy(SCENARIOS[5][1])],
         dt=r['dt'] / 2)
j1, j5 = names.index('jet down'), names.index('gravity dump (3 cm door)')
dt_alt = [abs(r2['alt'][-1, 0] - r['alt'][-1, j1]), abs(r2['alt'][-1, 1] - r['alt'][-1, j5])]
dt_theta = [np.degrees(np.max(np.abs(np.interp(t, r2['t'][:, 0], r2['theta'][:, 0]) - r['theta'][:, j1]))),
            np.degrees(np.max(np.abs(np.interp(t, r2['t'][:, 0], r2['theta'][:, 1]) - r['theta'][:, j5])))]
mass_err = np.abs(r['released'] + r['water'][-1] - r['initial_water'])
# sign: at the moment the downward jet starts, the aircraft must accelerate upward relative to the baseline
k0 = int(np.searchsorted(t, RELEASE_AT)) + 1
sign_ok = (r['alt'][k0 + 30, j1] - r['alt'][k0 + 30, base]) > 0 and r['jet_force_z'][k0, j1] < 0

L = ['# Chapter 21: water released from the aircraft in flight (simulation study)', '',
     f'The Ranger 2400 model identified in chapter 19, flown by the INAV autopilot rebuilt in chapter 19, carries a '
     f'0.75 L tank with 0.5 kg of water on its centre of gravity (take-off mass {P.mass + 0.5:.2f} kg, maximum 3.5 kg). '
     f'It flies the real mission from lap {LAP} (start of leg {LEG}, climbing), and {RELEASE_AT:.0f} s later the valve opens. '
     'Pressurised tanks hold 0.2 MPa of air above the water and release through a 4 mm nozzle 6 cm below the centre of '
     'gravity; the gravity dump opens a 3 cm door. Wind and battery voltage are held at their start values.', '',
     '**Nothing here is validated as a coupled system**: no measurements of liquid release from an aircraft in flight '
     'exist for this or a similar aircraft. What each part rests on:', '',
     '| part | evidence |', '|---|---|',
     '| aircraft | chapter 19: withheld real flights; good to ~2 s open loop and ~60 s in closed loop, '
     f'inside Va {env["Va"][0]:.0f}-{env["Va"][1]:.0f} m/s, alpha {env["alpha_deg"][0]:.0f}-{env["alpha_deg"][1]:.0f} deg, bank < {env["roll_deg"]:.0f} deg |',
     '| autopilot | chapter 19: INAV\'s own logs (tuned for the empty aircraft and not retuned here) |',
     '| nozzle flow and jet force | chapter 20: steady state on a fixed rig; force about 20 % high there |',
     '| tank air expansion, water head under load factor, instant valve, no slosh, no centre-of-gravity shift | assumptions, not tested |',
     '', 'Start: the angle of attack at the start comes from the measured lift (the accelerometer, as in chapter 19), raised '
     'for the extra weight; the recorded state alone implies 12.9 deg here (ground velocity minus a wind estimate that misses '
     'vertical gusts), outside the identified 2-9 deg, and the loaded aircraft would stall immediately.',
     '', '## Results (from the moment the valve opens, against keeping the water)', '',
     '| scenario | water out (g) | peak jet force (N) | altitude change (m) | pitch change (deg) | elevator change (% of travel) | Va range (m/s) | alpha max (deg) | load factor | outside the identified envelope |',
     '|---|---|---|---|---|---|---|---|---|---|']
rows = {}
for j, nm in enumerate(names):
    dalt = r['alt'][after, j] - r['alt'][after, base]
    dth = np.degrees(r['theta'][after, j] - r['theta'][after, base])
    del_ = 100 * (r['elevator'][after, j] - r['elevator'][after, base]) / 2.0
    Va, al = r['Va'][after, j], np.degrees(r['alpha'][after, j])
    out = (Va < env['Va'][0]) | (Va > env['Va'][1]) | (al > env['alpha_deg'][1] + 2) | (np.abs(np.degrees(r['phi'][after, j])) > env['roll_deg'] + 5)
    first_out = t[after][np.argmax(out)] - RELEASE_AT if out.any() else None
    pk = lambda v: v[np.argmax(np.abs(v))]
    rows[nm] = dict(dalt=pk(dalt), dth=pk(dth), first_out=first_out, frac_out=float(out.mean()))
    L.append(f"| {nm} | {1000 * r['released'][j]:.0f} | {np.max(np.abs(r['jet_force_z'][:, j]) + np.abs(r['jet_force_x'][:, j])):.2f} | "
             f"{pk(dalt):+.1f} | {pk(dth):+.1f} | {pk(del_):+.1f} | {Va.min():.1f}-{Va.max():.1f} | {al.max():.1f} | "
             f"{r['nz'][after, j].min():.2f}-{r['nz'][after, j].max():.2f} | "
             + (f"yes, after {first_out:.1f} s ({100 * out.mean():.0f} % of the time): **results after that are not credible**" if out.any() else 'no') + ' |')
nw = names.index('no water carried')
L += ['', '## Reading the results', '',
      f"- Carrying the water costs height on this climbing leg: just before release the aircraft with water is "
      f"{r['alt'][after, nw][0] - r['alt'][after, base][0]:.0f} m below the same aircraft flown empty. The autopilot was tuned "
      'for the empty aircraft and its altitude loop cannot hold the climb with 23 % more weight.',
      f"- A downward jet pushes up by about {np.max(np.abs(r['jet_force_z'][:, j1])):.1f} N (a fifth of the weight) for a few seconds: "
      f"the aircraft rises {rows['jet down']['dalt']:+.1f} m relative to keeping the water and the autopilot pitches "
      f"{rows['jet down']['dth']:+.1f} deg to hold its altitude target. With the chapter 20 force 20 % lower the effect barely changes.",
      (f"- A jet pointing aft pushes the aircraft forward by {np.max(np.abs(r['jet_force_x'][:, names.index('jet aft')])):.1f} N "
       '(the cruise thrust is about 2 N) and, because the nozzle is 6 cm below the centre of gravity, it also pitches the nose '
       f"up with {0.06 * np.max(np.abs(r['jet_force_x'][:, names.index('jet aft')])):.2f} N m. "
       + (f"The pitch-up comes first: the aircraft leaves the identified envelope {rows['jet aft']['first_out']:.1f} s after the "
          'valve opens, and what follows is not a prediction. ' if rows['jet aft']['first_out'] is not None else
          f"The pitch changes by {rows['jet aft']['dth']:+.1f} deg and the aircraft stays inside the identified envelope. ")
       + 'How strongly it pitches depends on the identified pitch stiffness and elevator power, the weakest part of the '
       'chapter 19 model, so the size of this effect is the least certain number in this chapter. The design lesson holds '
       'either way: an aft-pointing nozzle below the centre of gravity is both extra thrust and a pitch-up moment.'),
      '- The gravity dump empties in about a second with almost no jet force; the effect is the sudden loss of 0.5 kg, '
      'which the autopilot absorbs as a small climb.', '',
      '## Numerical checks', '',
      f'- Water bookkeeping: released + left - loaded = {mass_err.max():.1e} kg at most (all scenarios).',
      f'- Sign: when the downward jet starts, the jet force points up (body -z) and the aircraft gains height on the baseline: {"pass" if sign_ok else "FAIL"}.',
      f'- Time step: halving it (16 ms -> 8 ms) changes the final altitude by {max(dt_alt):.2f} m and the pitch history by at most {max(dt_theta):.2f} deg.',
      '- The jet loads are held over each step and the water mass uses the mean over the step; the specific force that weighs '
      'the water comes from the previous step (one step of lag, 16 ms).',
      '', '## What would turn this into evidence', '',
      '- A flight of this (or a similar) aircraft with a known tank, logging the valve command, tank pressure or water '
      'mass, and the usual telemetry; even one release would test the coupling.',
      '- A static test of the actual 4 mm nozzle and tank: flow and thrust against tank pressure, including start-up.']
open(here / 'chap21_report.md', 'w').write('\n'.join(L) + '\n')

# ---- figure
fig, ax = plt.subplots(3, 2, figsize=(13, 10), sharex=True)
show = ['keep the water', 'jet down', 'jet aft', 'gravity dump (3 cm door)', 'no water carried']
for nm in show:
    j = names.index(nm)
    ax[0, 0].plot(t, r['alt'][:, j], label=nm)
    ax[0, 1].plot(t, 1000 * r['water'][:, j], label=nm)
    ax[1, 0].plot(t, np.degrees(r['theta'][:, j]), label=nm)
    ax[1, 1].plot(t, -r['jet_force_z'][:, j] + r['jet_force_x'][:, j], label=nm)
    ax[2, 0].plot(t, r['Va'][:, j], label=nm)
    ax[2, 1].plot(t, 100 * r['elevator'][:, j] / 2, label=nm)
for a, lab in zip(ax.flat, ['altitude (m)', 'water in the tank (g)', 'pitch (deg)', 'jet force: up + forward (N)',
                            'airspeed (m/s)', 'elevator command (% of travel)']):
    a.axvline(RELEASE_AT, color='k', lw=0.8, ls=':'); a.set_ylabel(lab); a.grid(alpha=.3)
ax[2, 0].axhspan(env['Va'][0], env['Va'][1], color='green', alpha=0.08, label='identified airspeed range')
ax[0, 0].legend(fontsize=8); ax[2, 0].legend(fontsize=7)
ax[2, 0].set_xlabel('time (s)'); ax[2, 1].set_xlabel('time (s)')
fig.suptitle('Chapter 21: water release from the Ranger 2400 under the rebuilt INAV autopilot (simulation; valve opens at the dotted line)')
fig.tight_layout(); fig.savefig(here / 'chap21_release.png', dpi=120)
print('\n'.join(L))

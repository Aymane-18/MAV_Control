"""
mavsim_python
    - Chapter 21: water released from the aircraft in flight (simulation study)

    The Ranger 2400 identified in chapter 19, flown by the INAV autopilot
    rebuilt in chapter 19, carries a 0.75 L tank with 0.5 kg of water. Over a
    real mission leg the valve opens and the water leaves through a 4 mm
    nozzle (pressurised tank, release physics from chapter 20) or through a
    door in the tank floor. Each step the aircraft, the autopilot and the tank
    are integrated together: the jet pushes on the aircraft and the aircraft
    gets lighter.

    No measurements of this coupled system exist, so this is a simulation
    study: water_release/chap21_report.md says what each part rests on.
    Change the scenarios below and run; the figure compares them.

    First:  python tools/fetch_idfds.py      (the data, for the starting state and mission)
"""
import os, sys
from pathlib import Path
sys.path.insert(0, os.fspath(Path(__file__).parents[2]))
import numpy as np
import matplotlib.pyplot as plt
from flight_data.idfds import load_lap
import parameters.ranger2400_parameters as P
from water_release.coupled import run

DATA_DIR = os.fspath(Path(__file__).parents[3] / 'data' / 'IDF_DS' / 'Speedybee DataSet')
LAP, LEG = 90, 3            # start of this mission leg on this lap
RELEASE_AT = 20.0           # s after the start
DURATION = 60.0
SCENARIOS = {               # OnboardTank settings (water_release/onboard_tank.py)
    'keep the water': dict(release=False),
    'jet down, 0.2 MPa, 4 mm': dict(),
    'jet down, 0.1 MPa, 4 mm': dict(air_gauge=1.0e5),
    'gravity dump, 3 cm door': dict(mode='gravity', outlet_diameter=0.03),
}

rec = load_lap(DATA_DIR, LAP)
s = rec.streams['telemetry']
t0 = s.t[np.argmax(s['waypoint'] == LEG)] + 2.0
r = run(rec, P.load_identified()['coefficients'], t0, DURATION, RELEASE_AT, list(SCENARIOS.values()))
t = r['t'][:, 0]
fig, ax = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
for j, name in enumerate(SCENARIOS):
    ax[0, 0].plot(t, r['alt'][:, j], label=name)
    ax[0, 1].plot(t, 1000 * r['water'][:, j], label=name)
    ax[1, 0].plot(t, np.degrees(r['theta'][:, j]), label=name)
    ax[1, 1].plot(t, -r['jet_force_z'][:, j], label=name)
for a, lab in zip(ax.flat, ['altitude (m)', 'water left (g)', 'pitch (deg)', 'upward jet force (N)']):
    a.axvline(RELEASE_AT, color='k', ls=':', lw=0.8); a.set_ylabel(lab); a.grid(alpha=.3)
ax[0, 0].legend(fontsize=8); ax[1, 0].set_xlabel('time (s)'); ax[1, 1].set_xlabel('time (s)')
fig.suptitle('Chapter 21: water release in flight (simulation study; valve opens at the dotted line)')
fig.tight_layout()
plt.show()

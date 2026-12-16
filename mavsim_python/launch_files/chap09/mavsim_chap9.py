"""
mavsim_python
    - Chapter 9: the guidance model, compared with the six-DOF model

    Both models receive the same course, altitude and airspeed commands in
    the same wind; the six-DOF model flies them through the autopilot. The
    plot shows how closely the guidance model (models/mav_dynamics_guidance.py)
    follows the full aircraft, and how much faster it runs.
"""
import os, sys
from pathlib import Path
sys.path.insert(0, os.fspath(Path(__file__).parents[2]))
import time
import numpy as np
import matplotlib.pyplot as plt
import parameters.simulation_parameters as SIM
from models.mav_dynamics_control import MavDynamics as SixDof
from models.mav_dynamics_guidance import MavDynamics as Guidance
from controllers.autopilot import Autopilot
from message_types.msg_autopilot import MsgAutopilot

wind = np.array([[3.], [-3.], [0.], [0.], [0.], [0.]])     # steady wind (north, east, down), no gusts
end_time = 160.

def commands(t):
    c = MsgAutopilot()
    c.course_command = np.radians(90) if t >= 20 else 0.
    if t >= 130:
        c.course_command = np.radians(-60)
    c.altitude_command = 150. if t >= 60 else 100.
    c.airspeed_command = 30. if t >= 100 else 25.
    return c

def run(model, use_autopilot):
    ap = Autopilot(SIM.ts_simulation)
    log, t, t0 = [], 0., time.time()
    while t < end_time:
        c = commands(t)
        if use_autopilot:
            delta, _ = ap.update(c, model.true_state)
            model.update(delta, wind)
        else:
            model.update(c, wind)
        s = model.true_state
        log.append((t, s.north, s.east, s.altitude, s.Va, np.degrees(s.chi), np.degrees(s.phi)))
        t += SIM.ts_simulation
    return np.array(log), time.time() - t0

full, t_full = run(SixDof(SIM.ts_simulation), True)
guid, t_guid = run(Guidance(SIM.ts_simulation), False)
print(f'six-DOF + autopilot: {t_full:.1f} s of computing;  guidance model: {t_guid:.1f} s')

fig, ax = plt.subplots(2, 3, figsize=(15, 8))
ax[0, 0].plot(full[:, 2], full[:, 1], label='six-DOF + autopilot'); ax[0, 0].plot(guid[:, 2], guid[:, 1], '--', label='guidance model')
ax[0, 0].set_xlabel('east (m)'); ax[0, 0].set_ylabel('north (m)'); ax[0, 0].axis('equal'); ax[0, 0].legend(); ax[0, 0].set_title('ground track (wind 3, -3 m/s)')
for a, i, lab in ((ax[0, 1], 5, 'course (deg)'), (ax[0, 2], 3, 'altitude (m)'), (ax[1, 0], 4, 'airspeed (m/s)'), (ax[1, 1], 6, 'roll (deg)')):
    a.plot(full[:, 0], full[:, i]); a.plot(guid[:, 0], guid[:, i], '--'); a.set_ylabel(lab); a.set_xlabel('time (s)'); a.grid(alpha=.3)
ax[1, 2].plot(full[:, 0], np.hypot(full[:, 1] - guid[:, 1], full[:, 2] - guid[:, 2]))
ax[1, 2].set_ylabel('distance between the two (m)'); ax[1, 2].set_xlabel('time (s)'); ax[1, 2].grid(alpha=.3)
fig.suptitle('Chapter 9: guidance model vs six-DOF model with autopilot')
fig.tight_layout()
plt.show()

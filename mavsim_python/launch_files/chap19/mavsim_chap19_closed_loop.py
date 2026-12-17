"""
mavsim_python
    - Chapter 19, closed loop: the identified Ranger 2400 model flown by the
      INAV autopilot rebuilt from its own logs

    Every PREDICTION_LENGTH seconds the simulated aircraft (blue) starts from
    the real aircraft's state and autopilot state, then flies the mission on
    its own: the rebuilt autopilot (controllers/inav_autopilot.py) chooses its
    servo and throttle commands, the model (models/ranger_dynamics.py) flies
    them. Nothing recorded after the start is used. The real aircraft is orange.

    Results on the withheld laps: flight_data/closed_loop_report.md
    First:  python tools/fetch_idfds.py      (the data)
"""
import os, sys
from pathlib import Path
sys.path.insert(0, os.fspath(Path(__file__).parents[2]))
import time, json
import numpy as np
import pyqtgraph as pg
import parameters.ranger2400_parameters as P
from flight_data.idfds import load_lap, flown_waypoints
from flight_data.closed_loop import simulate
from viewers.replay_viewer import ReplayViewer

DATA_DIR = os.fspath(Path(__file__).parents[3] / 'data' / 'IDF_DS' / 'Speedybee DataSet')
LAP = 90                  # an evaluation lap (see flight_data/ranger_split.json)
PREDICTION_LENGTH = 60.0  # s flown by the closed loop from each start
REPLAY_SPEED = 6.0

if not os.path.isdir(DATA_DIR):
    sys.exit(f'no data in {DATA_DIR}: run  python tools/fetch_idfds.py  first')
coeffs = P.load_identified()['coefficients']
rec = load_lap(DATA_DIR, LAP)
starts = np.arange(rec.t0 + 2.0, rec.t1 - PREDICTION_LENGTH, PREDICTION_LENGTH)
tt, Ys, Yr, logs, idx = simulate(rec, coeffs, starts, PREDICTION_LENGTH)
starts = rec.streams['telemetry'].t[idx]
dt = tt[1] - tt[0]

app = pg.QtWidgets.QApplication([])
viewer = ReplayViewer(app, rec, waypoints=flown_waypoints(rec))
viewer.window.setWindowTitle(f'Chapter 19 - closed loop (model + rebuilt INAV autopilot) against real flight, lap {LAP}')
t = rec.t0
t_wall = time.time()
while t <= rec.t1 and viewer.window.isVisible():
    viewer.update(t, window_s=90., chase_distance=320.)
    j = int(np.searchsorted(starts, t, side='right')) - 1
    if 0 <= j < len(starts) and t - starts[j] <= PREDICTION_LENGTH:
        k = min(int((t - starts[j]) / dt), len(tt) - 1)
        sim = np.column_stack((Ys[:k + 1, 9, j], Ys[:k + 1, 10, j], -Ys[:k + 1, 11, j]))
        real = np.column_stack((Yr[:k + 1, 9, j], Yr[:k + 1, 10, j], -Yr[:k + 1, 11, j]))
        viewer.show_prediction(sim, Ys[k, 3:6, j], real)
    else:
        viewer.show_prediction(None, None, None)
    app.processEvents()
    now = time.time(); t += REPLAY_SPEED * (now - t_wall); t_wall = now
    time.sleep(0.02)
if viewer.window.isVisible():
    pg.exec()

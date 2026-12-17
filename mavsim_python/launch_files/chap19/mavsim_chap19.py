"""
mavsim_python
    - Chapter 19: does the model predict real flight?

    The Volantex Ranger 2400 of the IDF_DS flights is modelled with the book's
    equations (chapters 3-4); its coefficients were identified on development
    laps only (flight_data/identification.py) and it is evaluated on laps it
    never saw (flight_data/ranger_validation_report.md).

    Here, on an evaluation lap, the model starts every PREDICTION_LENGTH
    seconds from the aircraft's recorded state and flies open loop with the
    recorded servo and throttle commands (blue). The real aircraft (orange)
    flies on; the gap between them is the prediction error.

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
from flight_data.identification import segments, simulate, outputs
from viewers.replay_viewer import ReplayViewer

DATA_DIR = os.fspath(Path(__file__).parents[3] / 'data' / 'IDF_DS' / 'Speedybee DataSet')
LAP = 90                  # an evaluation lap (see flight_data/ranger_split.json)
PREDICTION_LENGTH = 10.0  # s of open-loop prediction from each start
REPLAY_SPEED = 3.0

if not os.path.isdir(DATA_DIR):
    sys.exit(f'no data in {DATA_DIR}: run  python tools/fetch_idfds.py  first')
split = json.load(open(Path(__file__).parents[2] / 'flight_data' / 'ranger_split.json'))
if LAP not in split['evaluation']:
    print(f'note: lap {LAP} is a development lap (the model was fitted on it)')
coeffs = P.load_identified()['coefficients']
rec = load_lap(DATA_DIR, LAP)
starts = np.arange(rec.t0 + 5.0, rec.t1 - PREDICTION_LENGTH, PREDICTION_LENGTH)
seg = segments([rec], length=PREDICTION_LENGTH, starts=starts)
Ysim = outputs(simulate(coeffs, seg))          # (K, 12, n): rates, euler, velocity, position
tt = np.arange(seg['Y'].shape[0]) * seg['dt']

app = pg.QtWidgets.QApplication([])
viewer = ReplayViewer(app, rec, waypoints=flown_waypoints(rec))
viewer.window.setWindowTitle(f'Chapter 19 - model prediction against real flight, lap {LAP}')
t = rec.t0
t_wall = time.time()
while t <= rec.t1 and viewer.window.isVisible():
    viewer.update(t, window_s=60., chase_distance=260.)
    j = int(np.searchsorted(starts, t, side='right')) - 1
    if 0 <= j < Ysim.shape[2] and t - starts[j] <= PREDICTION_LENGTH:
        k = int((t - starts[j]) / seg['dt'])
        ned = np.column_stack((Ysim[:k + 1, 9, j], Ysim[:k + 1, 10, j], -Ysim[:k + 1, 11, j]))
        true = np.column_stack((seg['Y'][:k + 1, 9, j], seg['Y'][:k + 1, 10, j], -seg['Y'][:k + 1, 11, j]))
        viewer.show_prediction(ned, Ysim[k, 3:6, j], true)
    else:
        viewer.show_prediction(None, None, None)
    app.processEvents()
    now = time.time(); t += REPLAY_SPEED * (now - t_wall); t_wall = now
    time.sleep(0.02)
if viewer.window.isVisible():
    pg.exec()

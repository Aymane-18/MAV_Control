"""
mavsim_python
    - Chapter 18: import and replay of real flight data

    A real autonomous flight of a small fixed-wing aircraft (IDF_DS benchmark,
    SpeedyBee F405 WING running INAV 7.1.1, Universitat Politecnica de
    Valencia, CC-BY-4.0) is imported into the book's conventions (NED, front-
    right-down body axes, SI units), checked against the physics, and
    replayed: the aircraft at its recorded attitude over the waypoints it
    actually flew, with altitude, attitude, control commands and speeds on one
    time axis. GPS gaps are shaded, not joined up.

    First get the data (581 MB):  python tools/fetch_idfds.py
    This chapter checks the data handling only. It does not yet compare the
    recorded flight with a simulation (chapter 19).
"""
import os, sys
from pathlib import Path
sys.path.insert(0, os.fspath(Path(__file__).parents[2]))
import time
import numpy as np
import pyqtgraph as pg
from flight_data.idfds import load_lap, flown_waypoints
from flight_data.checks import run_checks, report
from viewers.replay_viewer import ReplayViewer

DATA_DIR = os.fspath(Path(__file__).parents[3] / 'data' / 'IDF_DS' / 'Speedybee DataSet')
LAP = 1                  # 1-111 (not 68); see flight_data/idfds_quality_report.md
REPLAY_SPEED = 8.0       # recorded seconds per wall-clock second
FOLLOW_AIRCRAFT = True   # keep the 3D view centred on the aircraft

if not os.path.isdir(DATA_DIR):
    sys.exit(f'no data in {DATA_DIR}: run  python tools/fetch_idfds.py  first')
rec = load_lap(DATA_DIR, LAP)
print(report(rec, run_checks(rec)))
print(f'fingerprint of the imported data: {rec.fingerprint()}')

app = pg.QtWidgets.QApplication([])
viewer = ReplayViewer(app, rec, waypoints=flown_waypoints(rec))
t, t_end = rec.t0, rec.t1
t_wall = time.time()
while t <= t_end and viewer.window.isVisible():
    viewer.update(t, follow=FOLLOW_AIRCRAFT, window_s=90., chase_distance=350.)
    app.processEvents()
    now = time.time()
    t += REPLAY_SPEED * (now - t_wall)
    t_wall = now
    time.sleep(0.02)
if viewer.window.isVisible():
    pg.exec()

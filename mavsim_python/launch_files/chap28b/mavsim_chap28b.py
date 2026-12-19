"""
mavsim_python
    - Chapter 28b: boom flow predicted on a second aircraft

    Two real Air Tractor 502B spray flights replayed from their recorders,
    with the boom flow the recorder reports against the flow predicted by
    the model that was built on the 2024 aircraft and frozen before the
    2018 aircraft was scored (water_release/flow_model.py).

    Left: the aircraft over the crop; the spray behind it follows the
    reported flow, and each lane is coloured by reported flow over flow
    asked for (red too little, green as asked, blue too much). The scenery
    around the treated crop is invented; the aircraft is a schematic. Right: flow asked for, reported and predicted over the
    last 30 s, the model's error, ground speed and height.

    Result on the 2018 aircraft: error 14.3 % of the steady flow against
    17.9 and 26.3 % for two simpler models; volume -1.3 %; a limit of 12.1 %
    set beforehand is not met, because that aircraft's flow starts more
    slowly. See water_release/chap28b_report.md. The reported flow is the
    recorder's own channel; nothing here measures spray on the ground.
    For sliders on the model: launch_files/chap28b/mavsim_chap28b_sliders.py
"""
import os, sys
from pathlib import Path
sys.path.insert(0, os.fspath(Path(__file__).parents[2]))
import time
import pyqtgraph as pg
from viewers.spray_replay_viewer import SprayReplayViewer

AIRCRAFT = 'at502b_2018'  # 'at502b_2018' (the test) or 'at502b' (2024, where the model was built)
REPLAY_SPEED = 3.0        # recorded seconds per wall-clock second
FOLLOW_AIRCRAFT = True    # keep the camera behind the aircraft; False: drag the view with the mouse
START_AT_RUN = 1          # begin shortly before this spray run

app = pg.QtWidgets.QApplication([])
viewer = SprayReplayViewer(app, AIRCRAFT, flow_window_s=30.0)
T = viewer.T
t = max(T['t'][T['runs'][START_AT_RUN - 1][0]] - 8.0, 0.0)
t_end = T['t'][-1]
viewer.window.show()
t_wall = time.time()
while t <= t_end and viewer.window.isVisible():
    viewer.update(t, follow=FOLLOW_AIRCRAFT, chase_distance=230.0)
    app.processEvents()
    now = time.time()
    t += REPLAY_SPEED * (now - t_wall)
    t_wall = now
    time.sleep(0.02)
if viewer.window.isVisible():
    pg.exec()

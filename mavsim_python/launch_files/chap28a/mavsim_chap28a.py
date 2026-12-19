"""
mavsim_python
    - Chapter 28a: replay of real spray flights from their recorders

    Three Air Tractor spray flights (public NTSB docket exhibits, chapter 28
    data package) are imported with the reader of chapter 27c, checked, and
    replayed: the aircraft at its recorded position and direction over the
    crop, the lanes it has sprayed so far in light green, and for the 802
    the aircraft's own application map in gold; ground speed, height and
    the spray flag (for the 502B the boom flow) on one time axis.

    The lanes are pale blue where the log has only the spray flag and, for
    the 502B, coloured by reported flow over flow asked for (red too little,
    green as asked, blue too much, as in chapters 26 and 27).

    Nothing is simulated here. This chapter checks the import and the
    timing; see water_release/chap28a_import_report.md. Only spraying work
    is stored, as metres from the middle of the track: no place, date or
    time. Bank and pitch are worked out from the track; height above ground
    was not recorded. The fields, roads, trees and farms around the treated
    crop are invented scenery, and the aircraft is a schematic of its type
    (viewers/farm_world.py).
"""
import os, sys
from pathlib import Path
sys.path.insert(0, os.fspath(Path(__file__).parents[2]))
import time
import pyqtgraph as pg
from viewers.spray_replay_viewer import SprayReplayViewer

AIRCRAFT = 'at802'       # 'at802' (with its application map), 'at402b' or 'at502b' (with boom flow)
REPLAY_SPEED = 8.0       # recorded seconds per wall-clock second
FOLLOW_AIRCRAFT = True   # keep the camera behind the aircraft; False: drag the view with the mouse
START_AT_RUN = 1         # begin shortly before this spray run

app = pg.QtWidgets.QApplication([])
viewer = SprayReplayViewer(app, AIRCRAFT)
T = viewer.T
t = max(T['t'][T['runs'][START_AT_RUN - 1][0]] - 15.0, 0.0)
t_end = T['t'][-1]
viewer.window.show()
t_wall = time.time()
while t <= t_end and viewer.window.isVisible():
    viewer.update(t, follow=FOLLOW_AIRCRAFT)
    app.processEvents()
    now = time.time()
    t += REPLAY_SPEED * (now - t_wall)
    t_wall = now
    time.sleep(0.02)
if viewer.window.isVisible():
    pg.exec()

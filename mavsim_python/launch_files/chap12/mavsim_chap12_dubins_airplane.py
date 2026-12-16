"""
mavsim_python
    - Chapter 12 supplement: Dubins airplane paths (3D path planning)

    The ordinary Dubins path joins two poses with turn - straight - turn in the
    plane. The Dubins airplane path does the same in 3D for an aircraft that
    cannot climb or descend steeper than gamma_max: the altitude changes at a
    constant flight-path angle along the path, and when the climb is too steep
    for the horizontal path the aircraft adds whole helical turns.

    Here an RRT grows a tree of 3D Dubins airplane paths through the city,
    sampling altitude as well as position, so the tree climbs over low
    buildings and weaves around the towers. The tour: take off low from the
    field, climb to inspect the top of the tallest tower, drop into a park
    for a low pass, and fly home. The full simulation flies it: 6-DOF
    dynamics, sensors, the 15-state EKF, the chapter 6 autopilot, the
    chapter 10 path follower and the 3D path manager, in wind and gusts.

    In the 3D view: cyan = planned path (thin lines drop to the ground to show
    its altitude), yellow = RRT trees, rings on poles = the tour goals.
"""
import os, sys
from pathlib import Path
sys.path.insert(0, os.fspath(Path(__file__).parents[2]))
import time
import numpy as np
import pyqtgraph as pg
from message_types.msg_city_map import MsgCityMap
from planners.tour_mission_3d import TourMission3D
from viewers.city_world_viewer import CityWorldViewer

SEED = 8                 # None: a new city and tour every run; or an integer to repeat one
WIND_NE = None           # steady wind (north, east) in m/s; None = random, up to 4 m/s
SHOW_TREES = True        # draw the RRT trees of every leg
AUTO_CAMERA = True       # False: move the camera with the mouse
REAL_TIME_FACTOR = 4.0   # simulated seconds per wall-clock second (if the computer keeps up)

seed = SEED if SEED is not None else int(np.random.randint(0, 100000))
print(f'Chapter 12 supplement (Dubins airplane), seed {seed}')
city = MsgCityMap(seed=seed)
mission = TourMission3D(city, seed=seed, wind_ne=WIND_NE)
for k, leg in enumerate(mission.planner.leg_summary()):
    print(f"  leg {k + 1}: {leg['h0']:4.0f} -> {leg['h1']:4.0f} m, {leg['case']:6s} altitude case, "
          f"flight-path angle {leg['gamma']:+5.1f} deg, {leg['turns']} helix turns, {leg['length']:5.0f} m")

app = pg.QtWidgets.QApplication([])
viewer = CityWorldViewer(app, city, [mission.uav.color], size=(1400, 850), plane_scale=5.0,
                         title='Chapter 12 supplement - Dubins airplane 3D path planning')
viewer.show_path_3d(mission.planner.path_points(3.0))
viewer.show_tree_3d(mission.planner.tree_segments(),
                    color=(1.0, 0.95, 0.3, 0.5 if SHOW_TREES else 0.0))
viewer.show_goals_3d(mission.planner.goals)
hud = pg.QtWidgets.QLabel(viewer.window)
hud.setStyleSheet('QLabel { background-color: rgba(10, 16, 24, 170); color: white; '
                  'padding: 10px; border-radius: 8px; font-family: Menlo, monospace; font-size: 13px; }')
hud.move(14, 14)
hud.show()


def hud_text():
    s = mission.uav.state
    info = mission.leg_info()
    seg = {'helix': f"HELIX ({info['turns']} extra turn{'s' if info['turns'] > 1 else ''})",
           'turn': 'turn', 'line': 'straight'}.get(info['segment'], '')
    rows = ['<b>DUBINS AIRPLANE - 3D PATH PLANNING</b>',
            f'T+{mission.t:6.1f} s &nbsp; wind {np.hypot(*mission.wind_ne):.1f} m/s + gusts',
            f'altitude {s.altitude:5.1f} m &nbsp; airspeed {s.Va:4.1f} m/s &nbsp; '
            f'flight-path angle {np.degrees(s.gamma):+5.1f} deg',
            f"<span style='color:#78e6ff'>leg {info['leg']}/{mission.waypoints.num_waypoints - 1}: {seg}, "
            f"planned {info['gamma']:+.1f} deg ({info['case']} altitude case)</span>"]
    for t, e in mission.events[-3:]:
        rows.append(f"<span style='color:#bbbbbb'>[{t:5.1f}s] {e}</span>")
    return '<br>'.join(rows)


cam = None
t_wall0 = time.time()
while mission.phase != 'DONE' and viewer.window.isVisible():
    for _ in range(5):
        mission.step()
    viewer.update(mission)
    viewer.labels[0].setData(text='')
    if AUTO_CAMERA:
        s = mission.uav.state
        az = np.degrees(np.arctan2(np.cos(s.chi), np.sin(s.chi))) + 205
        target = np.array([s.east, s.north, s.altitude, 220, 18, az])
        if cam is None:
            cam = target
        else:
            d_az = (target[5] - cam[5] + 180) % 360 - 180
            cam[:3] = target[:3]
            cam[3:5] += 0.05 * (target[3:5] - cam[3:5]); cam[5] += 0.05 * d_az
        viewer.set_camera(cam[0:3], cam[3], cam[4], cam[5])
    hud.setText(hud_text()); hud.adjustSize()
    app.processEvents()
    lag = mission.t / REAL_TIME_FACTOR - (time.time() - t_wall0)
    if lag > 0:
        time.sleep(lag)

print('Mission log:')
for t, e in mission.events:
    print(f'  [{t:6.1f} s] {e}')
if viewer.window.isVisible():
    pg.exec()

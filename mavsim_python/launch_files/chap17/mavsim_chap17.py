"""
mavsim_python
    - Chapter 17: precision package drop into a moving truck

    UAV-1 orbits the truck and keeps its camera on it; UAV-2 carries three
    packages. UAV-2 lines up behind the truck along its street, comes down
    to the drop height, and steers so that the predicted impact point of a
    package (simulated ahead of time, with drag and the steady wind) lies
    on the predicted position of the truck's open cargo bed. It releases
    when the two meet, then climbs out and comes back for the next one.

    In the 3D view the white cross on the street is the predicted impact
    point (CCIP); falling packages leave a yellow trail.
"""
import os, sys
from pathlib import Path
sys.path.insert(0, os.fspath(Path(__file__).parents[2]))
import time
import numpy as np
import pyqtgraph as pg
from message_types.msg_city_map import MsgCityMap
from planners.drop_mission import DropMission
from viewers.city_world_viewer import CityWorldViewer

SEED = None              # None: a new city and scenario every run; or an integer to repeat one
N_PACKAGES = 3
DROP_HEIGHT = 15.0       # m above the street
WIND_NE = None           # steady wind (north, east) in m/s; None = random, up to 6 m/s
AUTO_CAMERA = True       # False: move the camera with the mouse
REAL_TIME_FACTOR = 3.0   # simulated seconds per wall-clock second (if the computer keeps up)
END_TIME = 900.

seed = SEED if SEED is not None else int(np.random.randint(0, 100000))
print(f'Chapter 17 mission, seed {seed}')
city = MsgCityMap(seed=seed)
mission = DropMission(city, seed=seed, n_packages=N_PACKAGES, wind_ne=WIND_NE, h_drop=DROP_HEIGHT)

app = pg.QtWidgets.QApplication([])
# aircraft drawn 3x life size (7x in chapters 15-16): the close views here put them next to the truck
viewer = CityWorldViewer(app, city, [a.color for a in mission.aircraft], size=(1400, 850), plane_scale=3.0,
                         title='Chapter 17 - precision package drop into a moving truck')
hud = pg.QtWidgets.QLabel(viewer.window)
hud.setStyleSheet('QLabel { background-color: rgba(10, 16, 24, 170); color: white; '
                  'padding: 10px; border-radius: 8px; font-family: Menlo, monospace; font-size: 13px; }')
hud.move(14, 14)
hud.show()


def hud_text():
    rows = ['<b>PRECISION PACKAGE DROP</b>',
            f'T+{mission.t:6.1f} s &nbsp; wind {np.hypot(*mission.wind_ne):.1f} m/s + gusts &nbsp; '
            f'truck ±{mission.geo.sigma_position():.1f} m']
    for a in mission.aircraft:
        c = '#%02x%02x%02x' % tuple(int(255 * x) for x in a.color)
        rows.append(f"<span style='color:{c}'>● <b>{a.name}</b></span> {a.status} "
                    f"{a.state.altitude:4.0f} m {a.state.Va:4.1f} m/s")
    if mission.ccip_error is not None and mission.approach.was_in_corridor:
        al, cr = mission.ccip_error
        rows.append(f"<span style='color:#ffffff'>bomb sight: impact point {al:+6.1f} m along, {cr:+5.1f} m across the bed</span>")
    marks = []
    for k, pk in enumerate(mission.packages):
        if pk.result is None:
            marks.append('falling' if pk.status == 'falling' else 'on board')
        else:
            marks.append(f"<span style='color:{'#78ff8c' if pk.result['hit'] else '#ff6a50'}'>"
                         f"{'IN THE BED' if pk.result['hit'] else 'missed'} ({pk.result['miss']:.1f} m)</span>")
    rows.append('packages: ' + ' &nbsp;|&nbsp; '.join(marks))
    for t, e in mission.events[-3:]:
        rows.append(f"<span style='color:#bbbbbb'>[{t:5.1f}s] {e}</span>")
    return '<br>'.join(rows)


cam = None
orbit_az = 20.
t_wall0 = time.time()
while mission.t < END_TIME and viewer.window.isVisible():
    for _ in range(5):
        mission.step()
    viewer.update(mission)
    viewer.show_packages([p for p in mission.packages if p.status != 'carried'])
    viewer.show_ccip(mission.ccip)
    if AUTO_CAMERA:
        c = mission.carrier
        s = c.state
        falling = [p for p in mission.packages if p.status == 'falling']
        tp = mission.truck.position()
        if falling or (mission.approach.was_in_corridor and s.altitude < 40):
            # behind the delivery aircraft, looking down the street at the truck
            center = 0.4 * np.array([s.east, s.north, s.altitude]) + 0.6 * np.array([tp.item(1), tp.item(0), 2.])
            az = np.degrees(np.arctan2(np.cos(s.chi), np.sin(s.chi))) + 200
            target = np.array([*center, 120, 22, az])
        else:
            orbit_az += 0.2
            ep = mission.geo.position()
            target = np.array([ep.item(1), ep.item(0), 40, 900, 35, orbit_az])
        if cam is None:
            cam = target
        else:
            d_az = (target[5] - cam[5] + 180) % 360 - 180
            cam[:5] += 0.06 * (target[:5] - cam[:5]); cam[5] += 0.06 * d_az
        viewer.set_camera(cam[0:3], cam[3], cam[4], cam[5])
    hud.setText(hud_text()); hud.adjustSize()
    app.processEvents()
    lag = mission.t / REAL_TIME_FACTOR - (time.time() - t_wall0)
    if lag > 0:
        time.sleep(lag)
    if mission.phase == 'DONE' and mission.t - mission.t_done > 8:
        break

print('Mission log:')
for t, e in mission.events:
    print(f'  [{t:6.1f} s] {e}')
if viewer.window.isVisible():
    pg.exec()

"""
mavsim_python
    - Chapter 15: emergency landing after an engine failure

    One aircraft patrols over the city. At a random moment its engine
    quits. It works out which parks and fields it can still reach by
    gliding (height, glide ratio, wind, and the roofs under each glide
    path), chooses the nearest one with height to spare, glides there at
    best-glide airspeed, spirals down over it and lands straight ahead.

    In the 3D view: the yellow ring is the ground the aircraft can still
    glide to (it shrinks as the aircraft comes down and stretches
    downwind); green rings are reachable landing sites, grey ones are out
    of reach, and the red ring is the chosen one.
"""
import os, sys
from pathlib import Path
sys.path.insert(0, os.fspath(Path(__file__).parents[2]))
import time
import numpy as np
import pyqtgraph as pg
from message_types.msg_city_map import MsgCityMap
from planners.engine_out_mission import EngineOutMission
from viewers.city_world_viewer import CityWorldViewer

SEED = None                 # None: a new city and scenario every run; or an integer to repeat one
FAILURE_TIME = None         # seconds after the start; None = random (15-60 s)
ALTITUDE = None             # patrol altitude (m); None = random (140-240 m)
WIND_NE = None              # steady wind (north, east) in m/s; None = random, up to 7 m/s
AUTO_CAMERA = True          # False: move the camera with the mouse
REAL_TIME_FACTOR = 2.0      # simulated seconds per wall-clock second (if the computer keeps up)

seed = SEED if SEED is not None else int(np.random.randint(0, 100000))
print(f'Chapter 15 mission, seed {seed}')
city = MsgCityMap(seed=seed)
mission = EngineOutMission(city, seed=seed, failure_time=FAILURE_TIME, altitude=ALTITUDE, wind_ne=WIND_NE)
a = mission.aircraft[0]

app = pg.QtWidgets.QApplication([])
viewer = CityWorldViewer(app, city, [a.color], size=(1400, 850),
                         title='Chapter 15 - emergency landing after engine failure')
hud = pg.QtWidgets.QLabel(viewer.window)
hud.setStyleSheet('QLabel { background-color: rgba(10, 16, 24, 170); color: white; '
                  'padding: 10px; border-radius: 8px; font-family: Menlo, monospace; font-size: 13px; }')
hud.move(14, 14)
hud.show()


def hud_text():
    s = a.state
    col = '#ff5a46' if 'ENGINE' in a.status or 'CRASH' in a.status else ('#78ff8c' if 'SAFE' in a.status else '#78c8ff')
    rows = ['<b>ENGINE FAILURE - EMERGENCY LANDING</b>',
            f'T+{mission.t:6.1f} s &nbsp; wind {np.hypot(*mission.wind_ne):.1f} m/s',
            f"<span style='color:{col}'><b>{a.status}</b></span>"]
    if a.mode in ('PATROL', 'ENGINE OUT'):
        rows.append(f'altitude {s.altitude:5.1f} m &nbsp; airspeed {s.Va:4.1f} m/s &nbsp; '
                    f'sink {max(0., s.Vg * np.sin(s.gamma)):3.1f} m/s')   # gamma > 0: descending (NED)
    if a.engine_out is not None:
        eo = a.engine_out
        site = eo.site
        rows.append(f"{sum(eo.reachable)} of {len(eo.reachable)} sites reachable; "
                    f"target: {site['kind']} {np.hypot(site['n'] - s.north, site['e'] - s.east):.0f} m away")
    for t, e in mission.events[-3:]:
        rows.append(f"<span style='color:#bbbbbb'>[{t:5.1f}s] {e}</span>")
    return '<br>'.join(rows)


cam = None
t_wall0 = time.time()
t_done = None
while viewer.window.isVisible():
    for _ in range(5):
        if mission.phase != 'DONE':
            mission.step()
    if mission.phase == 'DONE' and t_done is None:
        t_done = time.time()
    viewer.update(mission)
    eo = a.engine_out
    if eo is not None:
        viewer.show_sites(city.emergency_sites, eo.reachable, chosen=eo.site)
    viewer.show_reach(mission.reach_area())
    if AUTO_CAMERA:
        s = a.state
        az = np.degrees(np.arctan2(np.cos(s.chi), np.sin(s.chi))) + 210
        if a.mode == 'PATROL':
            target = np.array([s.east, s.north, s.altitude, 700, 30, az])
        elif a.mode == 'ENGINE OUT' and eo.phase == 'glide':
            # frame both the aircraft and its landing site
            mid = 0.5 * np.array([s.east + eo.site['e'], s.north + eo.site['n'], s.altitude])
            span = np.hypot(s.east - eo.site['e'], s.north - eo.site['n'])
            target = np.array([*mid, max(500, 1.6 * span), 35, az])
        else:
            target = np.array([s.east, s.north, max(s.altitude, 1.), 230, 22, az])
        if cam is None:
            cam = target
        else:
            d_az = (target[5] - cam[5] + 180) % 360 - 180
            cam[:5] += 0.06 * (target[:5] - cam[:5]); cam[5] += 0.06 * d_az
        viewer.set_camera(cam[0:3], cam[3], cam[4], cam[5])
    hud.setText(hud_text()); hud.adjustSize()
    app.processEvents()
    lag = mission.t / REAL_TIME_FACTOR - (time.time() - t_wall0)
    if lag > 0 and mission.phase != 'DONE':
        time.sleep(lag)
    if t_done is not None and time.time() - t_done > 1.0 and mission.phase == 'DONE':
        break

print('Mission log:')
for t, e in mission.events:
    print(f'  [{t:6.1f} s] {e}')
if viewer.window.isVisible():
    pg.exec()

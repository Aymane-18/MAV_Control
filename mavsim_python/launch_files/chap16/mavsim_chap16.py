"""
mavsim_python
    - Chapter 16: cooperative search, track and land on a moving truck,
      with a random engine failure during the search

    Four aircraft search a city for a truck, using only what their cameras
    see. After the first sighting they orbit the truck together and fuse
    their camera measurements into one estimate; then one aircraft lines
    up behind the truck along its street and lands on it. During the
    search a random aircraft may lose its engine and has to glide to a
    park or field it can still reach.

    Controls: with AUTO_CAMERA the view follows the action; set it to
    False to move the camera with the mouse.
"""
import os, sys
from pathlib import Path
sys.path.insert(0, os.fspath(Path(__file__).parents[2]))
import time
import numpy as np
import pyqtgraph as pg
from message_types.msg_city_map import MsgCityMap
from planners.swarm_mission import SwarmMission
from viewers.city_world_viewer import CityWorldViewer

SEED = None                 # None: a new city and scenario every run; or an integer to repeat one
N_AIRCRAFT = 4
ENGINE_FAILURE = 'random_one'   # 'random_one', 'none', or (aircraft index, time in s)
AUTO_CAMERA = True
REAL_TIME_FACTOR = 4.0      # simulated seconds per wall-clock second (if the computer keeps up)
END_TIME = 900.

seed = SEED if SEED is not None else int(np.random.randint(0, 100000))
print(f'Chapter 16 mission, seed {seed}')
city = MsgCityMap(seed=seed)
mission = SwarmMission(city, n_aircraft=N_AIRCRAFT, seed=seed,
                       engine_failure=ENGINE_FAILURE if ENGINE_FAILURE != 'none' else None)

app = pg.QtWidgets.QApplication([])
viewer = CityWorldViewer(app, city, [a.color for a in mission.aircraft], size=(1400, 850))
# status panel drawn over the 3D view
hud = pg.QtWidgets.QLabel(viewer.window)
hud.setStyleSheet('QLabel { background-color: rgba(10, 16, 24, 170); color: white; '
                  'padding: 10px; border-radius: 8px; font-family: Menlo, monospace; font-size: 13px; }')
hud.move(14, 14)
hud.show()


def hud_text():
    phase_col = {'SEARCH': '#78c8ff', 'TRACK': '#ffd250', 'LAND': '#78ff8c', 'DONE': '#78ff8c'}[mission.phase]
    rows = [f"<b>COOPERATIVE SEARCH · TRACK · LAND</b>",
            f"<span style='color:{phase_col}'>T+{mission.t:6.1f} s &nbsp; PHASE: {mission.phase}</span>",
            f"city searched {mission.coverage_fraction() * 100:4.1f} %"]
    if mission.geo.initialized:
        rows.append(f"truck estimate ±{mission.geo.sigma_position():.1f} m, "
                    f"{sum(a.sees for a in mission.aircraft)} cameras on target")
    for a in mission.aircraft:
        c = '#%02x%02x%02x' % tuple(int(255 * x) for x in a.color)
        alt = '' if a.mode in ('LANDED', 'DOWN') else f" {a.state.altitude:4.0f} m {a.state.Va:4.1f} m/s"
        rows.append(f"<span style='color:{c}'>● <b>{a.name}</b></span> {a.status}{alt}")
    for t, e in mission.events[-4:]:
        rows.append(f"<span style='color:#bbbbbb'>[{t:5.1f}s] {e}</span>")
    return '<br>'.join(rows)


cam = None
orbit_az = -60.
t_wall0 = time.time()
frame = 0
while mission.t < END_TIME and viewer.window.isVisible():
    # advance the simulation in steps of 0.05 s
    for _ in range(5):
        mission.step()          # keeps running after touchdown: the others still fly
    frame += 1
    if frame % 10 == 0:
        viewer.update_coverage(mission.coverage)
    viewer.update(mission)
    if AUTO_CAMERA:
        tp = mission.truck.position()
        lander = mission.lander if mission.lander is not None and mission.lander.mode in ('LAND', 'LANDED') else None
        if lander is not None:
            s = lander.state
            az = np.degrees(np.arctan2(np.cos(s.chi), np.sin(s.chi))) + 205
            close = s.altitude < 60
            center = np.array([s.east, s.north, max(s.altitude, 0.5)])
            if close:
                center = 0.5 * center + 0.5 * np.array([tp.item(1), tp.item(0), 0.])
            target = np.array([*center, 170 if close else 380, 14 if close else 24, az])
        elif mission.phase == 'TRACK' and mission.geo.initialized:
            orbit_az += 0.25
            ep = mission.geo.position()
            target = np.array([ep.item(1), ep.item(0), 60, 1350, 32, orbit_az])
        else:
            orbit_az += 0.12
            W = city.city_width
            target = np.array([W / 2, W / 2, 0, 3600, 40, orbit_az])
        if cam is None:
            cam = target
        else:
            d_az = (target[5] - cam[5] + 180) % 360 - 180
            cam[:5] += 0.06 * (target[:5] - cam[:5]); cam[5] += 0.06 * d_az
        viewer.set_camera(cam[0:3], cam[3], cam[4], cam[5])
    hud.setText(hud_text()); hud.adjustSize()
    app.processEvents()
    # keep to the requested speed if the computer is fast enough
    lag = mission.t / REAL_TIME_FACTOR - (time.time() - t_wall0)
    if lag > 0:
        time.sleep(lag)

print('Mission log:')
for t, e in mission.events:
    print(f'  [{t:6.1f} s] {e}')
if viewer.window.isVisible():
    pg.exec()

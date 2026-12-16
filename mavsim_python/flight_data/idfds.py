"""
idfds
    - chapter 18: importer for the IDF_DS fixed-wing telemetry benchmark,
      SpeedyBee F405 WING / INAV 7.1.1 flights (García Gascón et al.,
      Zenodo 10.5281/zenodo.16992976, CC-BY-4.0)

    The archive holds INAV blackbox logs decoded to CSV: one telemetry file
    per lap (62.5 Hz) and one GPS file per lap (5 Hz), on the same clock.
    Every conversion to the book's conventions is listed in CHANNELS below,
    with how it was established. The audit that fixed the signs (on the data
    itself, not on assumptions) is in flight_data/checks.py.

    INAV conventions found in these logs:
      - body axes front-left-up: roll rate keeps its sign, pitch and yaw
        rates flip to become front-right-down
      - attitude in tenths of a degree; pitch positive nose DOWN; heading
        0-360 deg clockwise from north
      - navPos / navVel: north-east-UP, cm and cm/s, from the home point
      - accelerometer: specific force in units of acc_1G = 2048 (log header),
        front-left-up
      - wind: velocity of the air (north, east), cm/s; air velocity = ground
        velocity - wind. The vertical component is not usable (median about
        +1.9 m/s) and is not imported.
      - airspeed is NOT logged in these files (no Pitot channel)
"""
import csv
import hashlib
import os
import re
import numpy as np
from flight_data.flight_record import FlightRecord, Stream

G = 9.80665
ACC_1G = 2048.0                  # log header: acc_1G
MOTOR_MIN, MOTOR_MAX = 1042.0, 1850.0   # log header: motorOutput

# name: (source column, conversion, unit, how it was established)
CHANNELS = {
    'north':      ('navPos[0]', lambda v: v / 100, 'm', 'INAV position estimate, cm north of home'),
    'east':       ('navPos[1]', lambda v: v / 100, 'm', 'cm east of home'),
    'altitude':   ('navPos[2]', lambda v: v / 100, 'm', 'cm above home (up positive); agrees with BaroAlt'),
    'v_north':    ('navVel[0]', lambda v: v / 100, 'm/s', 'agrees with GPS velned north (0.3 m/s RMS)'),
    'v_east':     ('navVel[1]', lambda v: v / 100, 'm/s', 'agrees with GPS velned east'),
    'v_down':     ('navVel[2]', lambda v: -v / 100, 'm/s', 'INAV is up positive (anti-correlated with GPS down)'),
    'phi':        ('attitude[0]', lambda v: np.radians(v / 10), 'rad', 'roll right positive: matches turn rate bank'),
    'theta':      ('attitude[1]', lambda v: -np.radians(v / 10), 'rad', 'INAV pitch is nose-down positive'),
    'psi':        ('attitude[2]', lambda v: np.radians(v / 10), 'rad', 'heading; equals GPS course on average'),
    'p':          ('gyroADC[0]', lambda v: np.radians(v), 'rad/s', 'deg/s; d(roll)/dt slope +0.99'),
    'q':          ('gyroADC[1]', lambda v: -np.radians(v), 'rad/s', 'front-left-up y axis: sign flipped'),
    'r':          ('gyroADC[2]', lambda v: -np.radians(v), 'rad/s', 'up z axis: sign flipped'),
    'ax':         ('accSmooth[0]', lambda v: v / ACC_1G * G, 'm/s^2', 'specific force, forward'),
    'ay':         ('accSmooth[1]', lambda v: -v / ACC_1G * G, 'm/s^2', 'specific force, right (sign flipped)'),
    'az':         ('accSmooth[2]', lambda v: -v / ACC_1G * G, 'm/s^2', 'specific force, down (about -g level)'),
    'baro_altitude': ('BaroAlt (cm)', lambda v: v / 100, 'm', 'barometric altitude above the arming point'),
    'wind_north': ('wind[0]', lambda v: v / 100, 'm/s', 'air velocity north: Vg - w makes Va heading-independent'),
    'wind_east':  ('wind[1]', lambda v: v / 100, 'm/s', 'air velocity east'),
    'elevator_us':   ('servo[1]', lambda v: v, 'us', 'follows the pitch PID output (corr -1.00)'),
    'aileron_l_us':  ('servo[2]', lambda v: v, 'us', 'follows the roll PID output (corr -1.00); flaperon'),
    'aileron_r_us':  ('servo[3]', lambda v: v, 'us', 'identical to servo[2] in every lap'),
    'rudder_us':     ('servo[4]', lambda v: v, 'us', 'follows the yaw PID output (corr +1.00)'),
    'throttle':   ('motor[0]', lambda v: (v - MOTOR_MIN) / (MOTOR_MAX - MOTOR_MIN), '0-1',
                   'motor command scaled by the header motorOutput range 1042-1850 us'),
    'vbat':       ('vbat (V)', lambda v: v, 'V', 'battery voltage'),
    'current':    ('amperage (A)', lambda v: v, 'A', 'battery current'),
    'target_north':    ('navTgtPos[0]', lambda v: v / 100, 'm', 'INAV navigation target (active waypoint), cm north of home'),
    'target_east':     ('navTgtPos[1]', lambda v: v / 100, 'm', 'navigation target, cm east of home'),
    'target_altitude': ('navTgtPos[2]', lambda v: v / 100, 'm', 'navigation target altitude, cm above home'),
    'waypoint':   ('activeWpNumber', lambda v: v, '-', 'active mission waypoint'),
    'nav_state':  ('navState', lambda v: v, '-', 'INAV navigation state (17 = waypoint mission)'),
}

GPS_CHANNELS = {
    'lat':      ('GPS_coord[0]', 'deg'),
    'lon':      ('GPS_coord[1]', 'deg'),
    'alt_msl':  ('GPS_altitude', 'm'),
    'speed':    ('GPS_speed (m/s)', 'm/s'),
    'course':   ('GPS_ground_course', 'deg'),
    'v_north':  ('GPS_velned[0]', 'cm/s -> m/s'),
    'v_east':   ('GPS_velned[1]', 'cm/s -> m/s'),
    'v_down':   ('GPS_velned[2]', 'cm/s -> m/s'),
    'num_sat':  ('GPS_numSat', '-'),
    'fix_type': ('GPS_fixType', '-'),
    'hdop':     ('GPS_hdop', '1/100'),
}

# channels some laps do not have (laps 33-40 lack INAV's slow 'S' frames)
OPTIONAL = {'wind_north', 'wind_east', 'waypoint'}

def flown_waypoints(rec):
    """the mission waypoints as INAV flew them: each distinct navigation
    target, in the order it became active (north, east, altitude in m),
    and INAV's number for each"""
    s = rec.streams['telemetry']
    P = np.column_stack((s['target_north'], s['target_east'], s['target_altitude']))
    change = np.nonzero(np.any(np.abs(np.diff(P, axis=0)) > 0.5, axis=1))[0] + 1
    starts = np.concatenate(([0], change))
    # keep targets held for at least 2 s (short ones are transients)
    ends = np.concatenate((change, [len(P)]))
    keep = [i for i, j in zip(starts, ends) if s.t[j - 1] - s.t[i] > 2.0]
    numbers = s['waypoint'][keep] if not np.all(np.isnan(s['waypoint'])) else np.arange(1, len(keep) + 1)
    return P[keep], numbers.astype(int)


# from the paper (Garcia Gascon et al., Scientific Data 13:364, 2026, Methods),
# with what each value rests on
AIRFRAME = {
    'model': 'Volantex Ranger 2400, high wing, conventional tail (dual ailerons, elevator, rudder)',
    'wingspan_m': 2.40,
    'fuselage_length_m': 1.10,
    'wing_area_m2': (0.42, 0.45),          # paper: "approximate", 42-45 dm^2
    'mean_chord_m': (0.18, 0.20),          # paper: "estimated"
    'airfoil': 'Clark Y-like, 11-12 % thick, no washout',
    'mass_without_battery_kg': 1.590,      # SpeedyBee configuration
    'battery_kg': 0.590,                   # "4S 10000 mAh: 590 g". The paper's battery section
                                           # also gives 305 g / 5000 mAh for a 4S2P pack of 5000 mAh
                                           # cells, which is not self-consistent (2P doubles the capacity)
    'takeoff_mass_kg': 2.18,               # 1.590 + 0.590
    'cruise_speed_mps': (14, 17),
    'stall_speed_mps': 9,                  # paper: "~9 m/s"
    'motor': '4023-class outrunner, 1050 KV, rear-mounted (pusher), 10 in two-blade folding propeller, 4S',
    'airspeed_sensor': 'none logged on the SpeedyBee aircraft (the Pixhawk aircraft has a DroneCAN Pitot)',
}

KNOWN_ISSUES = [
    ('info', 'airspeed is not logged in the SpeedyBee/INAV files; Va in state_at() is ground speed minus INAV wind estimate'),
    ('info', 'airframe from the paper: Volantex Ranger 2400 (see AIRFRAME); inertia and aerodynamic coefficients are not given'),
    ('info', 'the QGroundControl plan in the archive is the Pixhawk (54-waypoint racetrack) mission, not these laps; use flown_waypoints()'),
    ('info', 'servo PWM is not calibrated to surface angles; the left and right flaperon servos log the same value'),
    ('info', 'INAV vertical wind estimate is not imported (not physically plausible)'),
]


def sha256(path, block=1 << 20):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            b = f.read(block)
            if not b:
                return h.hexdigest()
            h.update(b)


def find_laps(data_dir):
    """lap number -> (telemetry csv, gps csv or None)"""
    tdir = os.path.join(data_dir, 'processed', 'telemetry')
    gdir = os.path.join(data_dir, 'processed', 'GPS')
    laps = {}
    for f in os.listdir(tdir):
        m = re.fullmatch(r'Lap(\d+)\.csv', f)
        if m:
            k = int(m.group(1))
            g = os.path.join(gdir, f'Lap{k:03d}_gps.csv')
            laps[k] = (os.path.join(tdir, f), g if os.path.exists(g) else None)
    return dict(sorted(laps.items()))


def _read(path, wanted, optional=()):
    """columns in `wanted` order; optional ones that are absent come back as NaN"""
    with open(path, newline='') as f:
        r = csv.reader(f)
        header = next(r)
        missing = [w for w in wanted if w not in header]
        if [m for m in missing if m not in optional]:
            raise KeyError(f'{os.path.basename(path)}: missing columns {missing}')
        idx = [header.index(w) if w in header else None for w in wanted]
        rows = [[float(row[i]) if i is not None else np.nan for i in idx] for row in r if row]
    return np.array(rows, float).reshape(-1, len(wanted)), missing


def load_lap(data_dir, lap):
    laps = find_laps(data_dir)
    if lap not in laps:
        raise ValueError(f'lap {lap} is not in {data_dir} (available: {list(laps)[:5]}...)')
    tfile, gfile = laps[lap]
    quality = list(KNOWN_ISSUES)
    cols = ['time (us)'] + [c[0] for c in CHANNELS.values()]
    A, missing = _read(tfile, cols, optional={CHANNELS[k][0] for k in OPTIONAL})
    if missing:
        quality.append(('warning', f'channels not in this lap: {missing}'))
    t = A[:, 0] / 1e6
    telem = {name: spec[1](A[:, i + 1]) for i, (name, spec) in enumerate(CHANNELS.items())}
    telem['psi'] = np.unwrap(telem['psi'])
    if np.any(np.diff(t) <= 0):
        quality.append(('error', 'telemetry timestamps are not strictly increasing'))
    # position jumps the velocity cannot explain (navigation resets, GPS glitches)
    step = np.hypot(np.diff(telem['north']), np.diff(telem['east']))
    moved = np.hypot(telem['v_north'], telem['v_east'])[1:] * np.diff(t)
    jumps = np.nonzero(step - moved > 5.0)[0]
    if len(jumps):
        quality.append(('warning', f'{len(jumps)} position jump(s) of up to {float((step - moved).max()):.0f} m, '
                                   f'first {t[jumps[0]] - t[0]:.1f} s into the lap'))
    streams = {'telemetry': Stream('telemetry', t, telem, {k: v[2] for k, v in CHANNELS.items()}, max_gap=0.05)}
    gaps = streams['telemetry'].gaps()
    if gaps:
        quality.append(('warning', f'{len(gaps)} telemetry gaps, longest {max(b - a for a, b in gaps):.2f} s'))
    files = {'telemetry': (os.path.relpath(tfile, data_dir), sha256(tfile))}
    if gfile is not None:
        gcols = ['time (us)'] + [c[0] for c in GPS_CHANNELS.values()] + ['GPS_home_lat', 'GPS_home_lon']
        B, _ = _read(gfile, gcols)
        files['gps'] = (os.path.relpath(gfile, data_dir), sha256(gfile))
        if len(B) < 2:
            quality.append(('warning', 'GPS file has no fixes'))
        else:
            gps = {name: B[:, i + 1] for i, name in enumerate(GPS_CHANNELS)}
            for k in ('v_north', 'v_east', 'v_down'):
                gps[k] = gps[k] / 100
            lat0, lon0 = B[0, -2], B[0, -1]
            R = 6371000.0
            gps['north'] = np.radians(gps['lat'] - lat0) * R
            gps['east'] = np.radians(gps['lon'] - lon0) * R * np.cos(np.radians(lat0))
            streams['gps'] = Stream('gps', B[:, 0] / 1e6, gps, {k: v[1] for k, v in GPS_CHANNELS.items()}, max_gap=1.0)
            gg = streams['gps'].gaps()
            if gg:
                quality.append(('warning', f'{len(gg)} GPS gaps, longest {max(b - a for a, b in gg):.1f} s'))
    else:
        quality.append(('warning', 'no GPS file for this lap'))
    provenance = dict(dataset='IDF_DS (Zenodo 10.5281/zenodo.16992976, CC-BY-4.0)',
                      platform='SpeedyBee F405 WING, INAV 7.1.1', lap=lap, files=files,
                      conversions={k: f'{v[0]} -> {k} [{v[2]}]: {v[3]}' for k, v in CHANNELS.items()})
    return FlightRecord('IDF_DS SpeedyBee / INAV', f'Lap{lap:03d}', streams, provenance, quality)

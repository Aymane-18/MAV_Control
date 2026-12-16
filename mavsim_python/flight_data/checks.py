"""
checks
    - chapter 18 acceptance checks on an imported flight record: the converted
      channels must agree with each other the way the physics says they must.
      These are what fix the axis signs and units, so they run on every lap.

    Each check returns (name, value, passed, what it tests).
"""
import numpy as np

G = 9.80665


def _corr(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def run_checks(rec):
    s = rec.streams['telemetry']
    t = s.t
    vn, ve, vd = s['v_north'], s['v_east'], s['v_down']
    Vg = np.hypot(vn, ve)
    fly = Vg > 6.0
    chi = np.unwrap(np.arctan2(ve, vn))
    out = []

    def add(name, value, ok, what):
        out.append((name, value, bool(ok), what))

    # heading versus GPS-derived course (small crab angles only)
    d = np.degrees((s['psi'] - chi + np.pi) % (2 * np.pi) - np.pi)[fly]
    add('heading - course, median (deg)', float(np.median(d)), abs(np.median(d)) < 10,
        'psi and course agree: heading convention and units')
    # roll: coordinated-turn bank from the measured turn rate
    chi_dot = np.gradient(chi, t)
    phi_turn = np.arctan(Vg * chi_dot / G)
    m = fly & (np.abs(s['phi']) > np.radians(5))
    slope = float(np.polyfit(phi_turn[m], s['phi'][m], 1)[0]) if m.sum() > 50 else np.nan
    add('roll vs bank needed for the turn rate (slope)', slope, 0.7 < slope < 1.3, 'roll sign and scale')
    # pitch: nose up when climbing
    gam = np.arctan2(-vd, np.maximum(Vg, 1e-3))
    c = _corr(s['theta'][fly], gam[fly])
    add('corr(pitch, climb angle)', c, c > 0.5, 'pitch sign (nose up positive)')
    # body rates against attitude kinematics (eq. 3.3), small-angle form per axis
    phi, th = s['phi'], s['theta']
    p_k = np.gradient(phi, t) - np.sin(th) * np.gradient(s['psi'], t)
    q_k = np.cos(phi) * np.gradient(th, t) + np.sin(phi) * np.cos(th) * np.gradient(s['psi'], t)
    r_k = -np.sin(phi) * np.gradient(th, t) + np.cos(phi) * np.cos(th) * np.gradient(s['psi'], t)
    for name, meas, kin, lim in (('p', s['p'], p_k, 0.8), ('q', s['q'], q_k, 0.4), ('r', s['r'], r_k, 0.8)):
        c = _corr(meas, kin)
        add(f'corr(gyro {name}, attitude kinematics)', c, c > lim, f'{name} sign and units')
    # accelerometer: gravity direction in the body and magnitude
    a = np.column_stack((s['ax'], s['ay'], s['az']))
    add('|accelerometer| median (g)', float(np.median(np.linalg.norm(a, axis=1)) / G),
        0.9 < np.median(np.linalg.norm(a, axis=1)) / G < 1.1, 'acc_1G scale')
    add('accelerometer z median (g)', float(np.median(s['az']) / G), np.median(s['az']) < -0.8 * G,
        'down axis: specific force is -g in level flight')
    c = _corr(s['ax'], G * np.sin(th))
    add('corr(acc x, g sin(theta))', c, c > 0.5, 'forward axis sign')
    # velocity versus position: position change over 2 s against integrated velocity
    w = max(1, int(round(2.0 / np.median(np.diff(t)))))
    for k, v in (('north', vn), ('east', ve)):
        integ = np.concatenate(([0.], np.cumsum(0.5 * (v[1:] + v[:-1]) * np.diff(t))))
        err = (s[k][w:] - s[k][:-w]) - (integ[w:] - integ[:-w])
        e = float(np.sqrt(np.mean(err ** 2)))
        add(f'{k} change vs integrated velocity over 2 s, RMS (m)', e, e < 1.0, 'position/velocity frames agree')
    # GPS against the navigation solution (frame checks)
    gps_ok = 'gps' in rec.streams and len(rec.streams['gps'].t) > 10
    if gps_ok:
        g = rec.streams['gps']
        e = [np.sqrt(np.mean((g[k] - np.interp(g.t, t, s[k])) ** 2)) for k in ('v_north', 'v_east', 'v_down')]
        add('GPS - nav velocity, RMS (m/s)', float(max(e)), max(e) < 1.5, 'GPS velocity frame and units')
        dn = g['north'] - np.interp(g.t, t, s['north'])
        de = g['east'] - np.interp(g.t, t, s['east'])
        off = (float(np.median(dn)), float(np.median(de)))
        res = float(np.median(np.hypot(dn - off[0], de - off[1])))
        add('GPS - nav position after a constant offset, median (m)', res, res < 3.0,
            'GPS position frame (INAV position origin differs per lap)')

    # ---- data-quality flags: recorded, but do not stop the lap being used
    q = []
    dh = float(np.median(s['baro_altitude'] - s['altitude']))
    q.append(('barometer - nav altitude, median (m)', dh, abs(dh) < 5, 'barometer drift'))
    if gps_ok:
        q.append(('INAV position origin offset from GPS home (m)', float(np.hypot(*off)), True,
                  f'north {off[0]:+.1f} m, east {off[1]:+.1f} m'))
    if np.all(np.isnan(s['wind_north'])):
        q.append(('wind estimate', np.nan, False, 'not logged in this lap'))
    elif np.nanmax(np.hypot(s['wind_north'], s['wind_east'])) < 1e-6:
        q.append(('wind estimate', 0.0, False, 'INAV logged no wind estimate (all zero)'))
    else:
        def heading_part(V):
            A = np.column_stack((np.ones(fly.sum()), np.cos(chi[fly]), np.sin(chi[fly])))
            cc = np.linalg.lstsq(A, V[fly], rcond=None)[0]
            return float(np.hypot(cc[1], cc[2]))
        h_g = heading_part(Vg)
        h_a = heading_part(np.hypot(vn - s['wind_north'], ve - s['wind_east']))
        q.append(('airspeed heading dependence with wind removed (m/s)', h_a, h_a <= h_g,
                  f'ground speed {h_g:.2f} m/s; the wind estimate is usable when removing it reduces this'))
    rec.quality_flags = q
    return out


def report(rec, checks=None):
    checks = checks if checks is not None else run_checks(rec)
    lines = [f'{rec.source} {rec.flight_id}: {len(rec.streams["telemetry"].t)} telemetry samples, '
             f'{rec.t1 - rec.t0:.1f} s']
    for name, v, ok, what in checks:
        lines.append(f'  [{"PASS" if ok else "FAIL"}] {name:52s} {v:+8.3f}   {what}')
    for name, v, ok, what in getattr(rec, 'quality_flags', []):
        lines.append(f'  [{"ok  " if ok else "FLAG"}] {name:52s} {v:+8.3f}   {what}')
    for level, text in rec.quality:
        lines.append(f'  ({level}) {text}')
    return '\n'.join(lines)

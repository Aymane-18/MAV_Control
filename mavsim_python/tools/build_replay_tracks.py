"""Chapter 28a: build the replay tracks from the chapter 28 data package and check them.

    python3 tools/build_replay_tracks.py /path/to/Chapter28_public_data

Writes water_release/agri/chap28/replay_<name>.csv (metres from the middle of
the kept track; no latitude, longitude, date or clock time), replay_at802_map.json
and water_release/chap28a_replay_checks.json. Rules: chap28a_plan.json."""
import csv, json, os, re, sys
import numpy as np
from matplotlib.path import Path
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..'))
from water_release import flight_log as FL
D = sys.argv[1]; W = os.path.join(HERE, '..', 'water_release'); OUT = os.path.join(W, 'agri', 'chap28')
RECS = {'at802': ('02_flight_import/WPR24FA201_AT802.csv', 3, 'Air Tractor 802'), 'at402b': ('02_flight_import/CEN23LA324_AT402B.csv', 1, 'Air Tractor 402B'),
        'at502b': ('01_flow/inputs/WPR24FA201_AT502B.csv', 1, 'Air Tractor 502B'),
        'at502b_2018': ('01_flow/inputs/CEN18FA339_AT502B.csv', 1, 'Air Tractor 502B (2018)')}
R = 6371000.0; MAP_W = 24.4
res = {}


def keep_rows(log):
    b = FL.blocks(log['t']); on = log['on'] == 1
    spraying = [k for k in np.unique(b) if on[b == k].any()]
    keep = np.zeros(len(b), bool)
    if len(spraying) == 1:                                    # one block: leave out the last spray run and everything after it
        iv = FL.on_intervals(log)
        return (log['t'] >= log['t'][iv[0][0]] - 30) & (log['t'] <= log['t'][iv[-2][1]] + 2), b
    for k in spraying[:-1]:                                   # the last spraying block is left out whole
        i = np.where((b == k) & on)[0]; t0, t1 = log['t'][i[0]] - 30, log['t'][i[-1]] + 30
        keep |= (b == k) & (log['t'] >= t0) & (log['t'] <= t1)
    return keep, b


for name, (path, onv, label) in RECS.items():
    log = FL.read(os.path.join(D, path), on_value=onv)
    keep, b = keep_rows(log)
    lat0, lon0 = log['lat_deg'][keep].mean(), log['lon_deg'][keep].mean()
    x = R * np.radians(log['lon_deg'] - lon0) * np.cos(np.radians(lat0)); y = R * np.radians(log['lat_deg'] - lat0)
    on = log['on'] == 1
    z = log['altitude_as_logged_m'] - np.median(log['altitude_as_logged_m'][keep & on])
    t = log['t'] - log['t'][keep][0]
    K = dict(t=t[keep], x=x[keep], y=y[keep], z=z[keep], v=log['groundspeed_m_s'][keep], dirn=log['direction_as_logged_deg'][keep], on=on[keep].astype(float), block=b[keep])
    if name.startswith('at502b'):
        resp = {int(r['source_line']): float(r['reported_applied_L_min']) for r in csv.DictReader(open(os.path.join(D, path.replace('inputs', 'responses'))))}
        K['required'] = log['required_L_min'][keep]; K['applied'] = np.array([resp[s] for s in log['source_line'][keep]])
    cols = list(K)
    with open(os.path.join(OUT, f'replay_{name}.csv'), 'w', newline='') as f:
        w = csv.writer(f); w.writerow(cols)
        for i in range(len(K['t'])):
            w.writerow([f'{K[c][i]:.2f}' if c not in ('on', 'block') else int(K[c][i]) for c in cols])

    # R1: speed along direction against positions, per spray interval
    kl = dict(t=K['t'], on=K['on']); errs = []; passes = []
    for a, c in FL.on_intervals(kl):
        if K['t'][c] - K['t'][a] < 5:
            continue
        s = slice(a, c + 1); tt = K['t'][s]; th = np.radians(K['dirn'][s])
        ex = FL.integrate(tt, K['v'][s] * np.sin(th) * 60); ny = FL.integrate(tt, K['v'][s] * np.cos(th) * 60)
        dx, dy = K['x'][c] - K['x'][a], K['y'][c] - K['y'][a]; L = np.hypot(dx, dy)
        errs.append(100 * np.hypot(ex - dx, ny - dy) / L)
        if K['t'][c] - K['t'][a] >= 10:
            passes.append((K['x'][a], K['y'][a], K['x'][c], K['y'][c]))
    # R2: spacing to the nearest parallel pass
    P = np.array(passes); hd = np.degrees(np.arctan2(P[:, 2] - P[:, 0], P[:, 3] - P[:, 1])) % 180
    sp = []
    for i in range(len(P)):
        u = np.array([P[i, 2] - P[i, 0], P[i, 3] - P[i, 1]]); u /= np.hypot(*u); n = np.array([-u[1], u[0]]); mid = 0.5 * (P[i, :2] + P[i, 2:])
        best = None
        for j in range(len(P)):
            if j == i or min(abs(hd[i] - hd[j]), 180 - abs(hd[i] - hd[j])) > 5:
                continue
            mj = 0.5 * (P[j, :2] + P[j, 2:]); along = abs(np.dot(mj - mid, u)); half = 0.5 * (np.hypot(*(P[i, 2:] - P[i, :2])) + np.hypot(*(P[j, 2:] - P[j, :2])))
            d = abs(np.dot(mj - mid, n))
            if along < half and d > 3 and (best is None or d < best):
                best = d
        if best is not None:
            sp.append(best)
    res[name] = dict(label=label, rows_kept=int(keep.sum()), rows_total=len(keep), duration_kept_s=float(K['t'][-1]), blocks_kept=[int(k) for k in np.unique(K['block'])],
                     spray_intervals=len(FL.on_intervals(kl)), intervals_checked=len(errs), R1_median_error_pct=float(np.median(errs)), R1_p90_error_pct=float(np.quantile(errs, .9)),
                     passes=len(P), R2_lane_spacing_median_m=float(np.median(sp)), R2_lane_spacing_p25_p75_m=[float(np.quantile(sp, .25)), float(np.quantile(sp, .75))],
                     spray_speed_median_m_s=float(np.median(K['v'][K['on'] == 1])), spray_altitude_spread_p05_p95_m=[float(np.quantile(K['z'][K['on'] == 1], .05)), float(np.quantile(K['z'][K['on'] == 1], .95))],
                     pass_length_median_m=float(np.median(np.hypot(P[:, 2] - P[:, 0], P[:, 3] - P[:, 1]))))
    if name == 'at802':
        kml = open(os.path.join(D, '02_flight_import', 'WPR24FA201_AT802_spray_map.kml')).read()
        polys = []
        for m in re.findall(r'<coordinates>(.*?)</coordinates>', kml, re.S):
            c = np.array([[float(a) for a in q.split(',')[:2]] for q in m.split()])
            polys.append(np.column_stack((R * np.radians(c[:, 0] - lon0) * np.cos(np.radians(lat0)), R * np.radians(c[:, 1] - lat0))))
        onp = np.column_stack((K['x'], K['y']))[K['on'] == 1]
        touch = [p for p in polys if Path(p).contains_points(onp).any()]
        g = 2.0; x0, x1 = min(p[:, 0].min() for p in touch) - 50, max(p[:, 0].max() for p in touch) + 50; y0, y1 = min(p[:, 1].min() for p in touch) - 50, max(p[:, 1].max() for p in touch) + 50
        gx, gy = np.meshgrid(np.arange(x0, x1, g), np.arange(y0, y1, g)); pts = np.column_stack((gx.ravel(), gy.ravel()))
        in_map = np.zeros(len(pts), bool)
        for p in touch:
            in_map |= Path(p).contains_points(pts)
        swept = np.zeros(len(pts), bool)
        for a, c in FL.on_intervals(kl):
            for i in range(a, c):
                if K['t'][i + 1] - K['t'][i] > FL.GAP_S or K['t'][i + 1] == K['t'][i]:
                    continue
                p0 = np.array([K['x'][i], K['y'][i]]); p1 = np.array([K['x'][i + 1], K['y'][i + 1]]); u = p1 - p0; L = np.hypot(*u)
                if L < 1e-6:
                    continue
                u /= L; n = np.array([-u[1], u[0]]) * MAP_W / 2
                swept |= Path(np.array([p0 + n, p1 + n, p1 - n, p0 - n])).contains_points(pts)
        res[name]['R3_footprint'] = dict(map_polygons_total=len(polys), map_polygons_touching_kept_blocks=len(touch), map_area_ha=float(in_map.sum() * g * g / 1e4), swept_area_ha=float(swept.sum() * g * g / 1e4),
                                         share_of_swept_inside_map=float((swept & in_map).sum() / swept.sum()), share_of_map_inside_swept=float((swept & in_map).sum() / in_map.sum()))
        json.dump(dict(width_m=MAP_W, polygons=[np.round(p, 1).tolist() for p in touch]), open(os.path.join(OUT, 'replay_at802_map.json'), 'w'))
res['pass'] = dict(R1_reconstruction={k: bool(v['R1_median_error_pct'] < 2) for k, v in res.items() if k != 'at502b_2018'}, R2_lane_spacing_at802=bool(abs(res['at802']['R2_lane_spacing_median_m'] / MAP_W - 1) <= 0.10))
json.dump(res, open(os.path.join(W, 'chap28a_replay_checks.json'), 'w'), indent=1)
print(json.dumps(res, indent=1))

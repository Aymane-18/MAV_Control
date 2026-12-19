"""Chapter 28a, first part: import all seven recorder tables of the chapter 28
data package and check them. Positions stay where the package is:

    python3 tools/check_flight_import.py /path/to/Chapter28_public_data

Writes water_release/chap28a_import_checks.json (summary numbers only)."""
import csv, json, os, re, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..'))
from water_release import flight_log as FL
D = sys.argv[1]
TABLES = {'WPR24FA201_AT502B': ('01_flow/inputs', 1), 'CEN18FA339_AT502B': ('01_flow/inputs', 1), 'CEN23LA324_AT402B': ('02_flight_import', 1),
          'WPR24FA201_AT802': ('02_flight_import', 3), 'ERA21FA184_A188B': ('02_flight_import', 2),
          'CEN24FA221_AT502B_A': ('02_flight_import', None), 'CEN24FA221_AT502B_B': ('02_flight_import', None)}
want = {r['record']: r for r in csv.DictReader(open(os.path.join(D, 'clock_checks.csv')))}
R = 6371000.0


def local(lat, lon):
    la0 = np.radians(np.nanmean(lat))
    return R * np.radians(lon - np.nanmean(lon)) * np.cos(la0), R * np.radians(lat - np.nanmean(lat))


out = dict(tables={}, total_rows=0)
logs = {}
for rec, (folder, on_value) in TABLES.items():
    log = FL.read(os.path.join(D, folder, rec + '.csv'), on_value=on_value if on_value else 1.0)
    logs[rec] = log
    got = FL.clock_summary(log); w = want[rec]
    cmp_keys = ['n_data_rows', 'blocks_with_gap_over_2s', 'rows_same_time_as_previous', 'max_dt_s']
    if on_value and w['missing_flags_when_recorded'] != '':
        cmp_keys.append('missing_flags_when_recorded')
    if w['flow_log_on_rows'] != '':
        cmp_keys += ['flow_log_on_rows', 'flow_log_on_intervals']
    match = {k: bool(abs(float(w[k]) - got[k]) < 0.051) for k in cmp_keys}
    x, y = local(log['lat_deg'], log['lon_deg'])
    d, ok = FL.steps(log['t'])
    dist = np.hypot(np.diff(x), np.diff(y)); v = 0.5 * (log['groundspeed_m_s'][1:] + log['groundspeed_m_s'][:-1])
    use = ok & (d >= 0.1) & (v > 5)
    ratio = dist[use] / (v[use] * d[use])
    brg = np.degrees(np.arctan2(np.diff(x), np.diff(y))) % 360
    fast = use & (v > 20)
    dd = np.abs((brg[fast] - log['direction_as_logged_deg'][1:][fast] + 180) % 360 - 180)
    on_rows = int(np.nansum(log['on'] == 1)) if on_value else None
    out['tables'][rec] = dict(counts=got, counts_match=match, all_counts_match=all(match.values()), on_rows=on_rows,
                              spray_on_intervals=len(FL.on_intervals(log)) if on_value else None,
                              speed_ratio_median=float(np.median(ratio)) if len(ratio) else None,
                              speed_ratio_p05_p95=[float(np.quantile(ratio, .05)), float(np.quantile(ratio, .95))] if len(ratio) else None,
                              steps_used=int(use.sum()), direction_median_abs_diff_deg=float(np.median(dd)) if len(dd) else None,
                              duration_recorded_s=float(np.sum(d[ok])), distance_km=float(np.sum(dist[ok]) / 1000),
                              spray_on_distance_km=float(np.sum(dist[ok & (log['on'][1:] == 1) & (log['on'][:-1] == 1)]) / 1000) if on_value else None)
    out['total_rows'] += got['n_data_rows']

# the application map against the AT-802 table
kml = open(os.path.join(D, '02_flight_import', 'WPR24FA201_AT802_spray_map.kml')).read()
polys = [np.array([[float(a) for a in c.split(',')[:2]] for c in m.split()]) for m in re.findall(r'<coordinates>(.*?)</coordinates>', kml, re.S)]
log = logs['WPR24FA201_AT802']; lat0, lon0 = np.nanmean(log['lat_deg']), np.nanmean(log['lon_deg'])
to_xy = lambda lon, lat: (R * np.radians(lon - lon0) * np.cos(np.radians(lat0)), R * np.radians(lat - lat0))
from matplotlib.path import Path
px, py = to_xy(log['lon_deg'], log['lat_deg']); pts = np.column_stack((px, py))
inside = np.zeros(len(pts), bool); area = []; width = []
for p in polys:
    qx, qy = to_xy(p[:, 0], p[:, 1]); q = np.column_stack((qx, qy))
    a = 0.5 * abs(np.sum(qx * np.roll(qy, -1) - qy * np.roll(qx, -1))); per = np.sum(np.hypot(np.diff(qx), np.diff(qy)))
    area.append(a); width.append((per - np.sqrt(max(per ** 2 - 16 * a, 0))) / 4)       # the short side of a rectangle with this area and perimeter
    inside |= Path(q).contains_points(pts)
on = log['on'] == 1
out['application_map'] = dict(polygons=len(polys), total_area_ha=float(np.sum(area) / 1e4), median_width_m=float(np.median(width)),
                              table_spray_on_fixes=int(on.sum()), share_of_on_fixes_inside=float(inside[on].mean()), share_of_off_fixes_inside=float(inside[~on].mean()),
                              table_on_distance_times_median_width_ha=float(out['tables']['WPR24FA201_AT802']['spray_on_distance_km'] * 1000 * np.median(width) / 1e4))
moving = [k for k, v in out['tables'].items() if v['speed_ratio_median'] is not None]
out['pass'] = dict(I1_counts=bool(all(v['all_counts_match'] for v in out['tables'].values()) and out['total_rows'] == 83849),
                   I2_speed={k: bool(abs(out['tables'][k]['speed_ratio_median'] - 1) <= 0.02) for k in moving},
                   I3_direction={k: bool(out['tables'][k]['direction_median_abs_diff_deg'] < 3) for k in moving if out['tables'][k]['direction_median_abs_diff_deg'] is not None})
json.dump(out, open(os.path.join(HERE, '..', 'water_release', 'chap28a_import_checks.json'), 'w'), indent=1)
for k, v in out['tables'].items():
    print(k, v['counts']['n_data_rows'], 'match', v['all_counts_match'], 'speed', v['speed_ratio_median'] and round(v['speed_ratio_median'], 3), v['speed_ratio_p05_p95'] and np.round(v['speed_ratio_p05_p95'], 3).tolist(),
          'dir', v['direction_median_abs_diff_deg'] and round(v['direction_median_abs_diff_deg'], 2), 'on rows', v['on_rows'], 'intervals', v['spray_on_intervals'], 'km', round(v['distance_km'], 1), v['spray_on_distance_km'] and round(v['spray_on_distance_km'], 1))
print('total', out['total_rows']); print(out['application_map']); print(out['pass'])

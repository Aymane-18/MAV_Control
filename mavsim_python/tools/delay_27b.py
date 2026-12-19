"""Chapter 27b: what the Thomson boundary passes say about the 0.41 s delay.

Uses only numbers already in the chapter 27 results and the digitised
paper data. Writes water_release/chap27b/delay_investigation.json.
"""
import json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
W = os.path.join(HERE, '..', 'water_release')
data = json.load(open(os.path.join(W, 'agri', 'thomson_at402b_variable_rate.json')))
res = json.load(open(os.path.join(W, 'chap27b', 'chap27_results.json')))

ew = np.array([-8, -4, -2, 0, 0, 2, 4, -18, 0, -12], float)
ns = np.array([6, -8, -2, -4, -6], float)
V = 67.9
lead = 0.5
c1 = res['C1_onset_without_calibration']
c2 = res['C2_onset_after_one_calibration']

# 1. total lag the measurements imply: the command leads by 0.5 s and the
#    spray still starts 3.8 m late
allp = np.concatenate([ew, ns])
total = lead - allp.mean() / V
# 2. what the model already contains (zero-latency case starts 22.4 m early)
modelled = lead - c1['zero_latency']['east_west_mean_m'] / V
# 3. direction test: the quoted latency differs by 12.4 m between headings
q = data['gps_latency_quoted']
quoted_diff = q['north_south_m'] - q['east_west_m']
model_diff = c1['east_west']['model_mean_m'] - c1['north_south']['model_mean_m']
meas_diff = ew.mean() - ns.mean()
se = float(np.sqrt(ew.var(ddof=1) / len(ew) + ns.var(ddof=1) / len(ns)))
out = {
    'ground_speed_m_s': V, 'lead_s': lead,
    'measured_mean_onset_m': {'east_west': ew.mean(), 'north_south': ns.mean(), 'all': allp.mean()},
    'total_lag_implied_s': total,
    'lag_already_in_model_s': modelled,
    'unattributed_s': total - modelled,
    'fitted_in_chapter_27_s': c2['system_delay_s'],
    'direction_test': {
        'quoted_latency_difference_m': quoted_diff,
        'model_difference_with_quoted_latency_m': model_diff,
        'measured_difference_m': meas_diff,
        'standard_error_m': se,
        'gap_in_standard_errors': abs(model_diff - meas_diff) / se,
        'reverse_sign_gap_in_standard_errors': abs(-model_diff - meas_diff) / se,
    },
    'where_it_can_sit': 'The flow traces are timed against the logged command and show 0.01 to 0.1 s, '
                        'so the unattributed part lies between true position and the logged command: '
                        'receiver latency and controller processing. The papers give no position '
                        'against time, so it cannot be split further.',
}
out = json.loads(json.dumps(out, default=float))
json.dump(out, open(os.path.join(W, 'chap27b', 'delay_investigation.json'), 'w'), indent=1)
print(json.dumps(out, indent=1))

"""The verdicts of chapters 24f to 28b as they stand, frozen (chapter 28c).

A verdict here changes only through a plan committed beforehand and a report.
If a result file is rewritten and a verdict moves, in either direction, these
tests fail: a failed mark may not quietly become a pass, nor a pass a failure.
Run with  python -m pytest tests/test_standing_marks.py  from mavsim_python."""
import json, os, sys
from pathlib import Path
W = Path(__file__).resolve().parents[1] / 'water_release'
J = lambda *p: json.load(open(W.joinpath(*p)))


def test_24f_wake_model_four_of_seven():
    p = J('chap27b', 'chap24f_results.json')['variants']['decay']['pass']
    assert p == dict(fritz_downwind=True, fritz_tower=True, sdtf_fine=True, sdtf_height=False, sdtf_level=True, thrush_r=False, thrush_20=False)


def test_24g_stoneville():
    d = J('chap27b', 'chap24g_results.json')
    assert d['trial_2009']['pass_mark']['four_of_five'] is False          # deposit markers beyond the field edge: 3 of 5
    assert d['trial_2008']['pass_mark'] is True                           # card diameters: 8 of 9


def test_24h_against_agdisp_two_of_four():
    d = J('chap27b', 'chap24h_results.json')
    assert d['at802']['pass_marks'] == dict(downwind_level=False, boom_effect=False)
    assert d['fritz']['pass_marks'] == dict(downwind_level=True, reduction=True)
    for case in ('reference', 'DRT'):                                     # the accounting of 27b: no negative share
        assert d['fritz']['model'][case]['airborne'] > 0


def test_25_mixed_boom_four_of_four():
    d = J('chap27b', 'chap25_results.json')
    assert all(d[k]['passed'] for k in ('A_flow_shares', 'B_composite', 'C_field', 'D_shape'))


def test_26_swath_three_of_three_and_no_crosswind_artefact():
    d = J('chap27b', 'chap26_results.json')
    assert all(d[k]['passed'] for k in ('A_algorithm', 'B_survey', 'C_boom'))
    for c in d['what_if_at802a']['crosswind'].values():                   # back and forth equals racetrack in a steady crosswind
        assert abs(c['back_and_forth'] - c['racetrack']) <= 1.5


def test_27_variable_rate_two_of_five():
    d = J('chap27c', 'chap27_results.json')
    got = {k: d[k]['passed'] for k in ('A_flow_response', 'B_rate_timing', 'C1_onset_without_calibration', 'C2_onset_after_one_calibration', 'D_zones_2008')}
    assert got == dict(A_flow_response=False, B_rate_timing=False, C1_onset_without_calibration=False, C2_onset_after_one_calibration=True, D_zones_2008=True)


def test_28b_flow_three_of_four():
    assert J('chap28b_results.json')['pass'] == dict(P1_beats_baselines=True, P2_transfers=False, P3_volume=True, P4_steady=True)


def test_28a_replay_checks():
    p = J('chap28a_replay_checks.json')['pass']
    assert p['R1_reconstruction'] == dict(at802=False, at402b=True, at502b=True) and p['R2_lane_spacing_at802'] is True


def test_28c_rotary_atomizers_four_of_five():
    assert J('chap28c_results.json')['pass'] == dict(S1_width=False, S2_two_aircraft=True, S3_displacement=True, S4_shape=True, S5_uniformity=True)

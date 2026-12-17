"""
trajectory_to_ground
    - chapter 23.4: fly the chapter 21 release scenarios and land their water,
      from the aircraft's own simulated path (A), from the keep-the-water path
      with the same release (B), and from straight level flight (C).
      Plan: water_release/chap23d_trajectory_plan.json. A simulation study:
      nothing here is validated against measurements.
      Writes water_release/chap23d_trajectory.json and chap23_trajectory.png.

    usage: python tools/trajectory_to_ground.py
"""
import os, sys, json, copy
from pathlib import Path
import numpy as np
import warnings; warnings.filterwarnings('ignore')
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, os.fspath(ROOT))
from flight_data.idfds import load_lap
import parameters.ranger2400_parameters as P
from water_release.coupled import run
from water_release.jet_release import land, straight_from, with_release_of, pattern_stats, overlap
from water_release.parallel import run_cases

WR = ROOT / 'water_release'
DATA = os.fspath(ROOT.parent / 'data' / 'IDF_DS' / 'Speedybee DataSet')
LAP, LEG, REL, DUR = 90, 3, 20.0, 50.0
SC = [('keep the water', dict(release=False), {}),
      ('jet down (4 mm, 0.2 MPa)', dict(), dict(outlet_diameter=0.004, direction=(0.0, 0.0, 1.0))),
      ('gravity dump (3 cm door)', dict(mode='gravity', outlet_diameter=0.03), dict(outlet_diameter=0.03, direction=(0.0, 0.0, 1.0))),
      ('jet aft (4 mm, 0.2 MPa)', dict(direction=(-1.0, 0.0, 0.0)), dict(outlet_diameter=0.004, direction=(-1.0, 0.0, 0.0)))]
KEYS = ('t', 'north', 'east', 'alt', 'vn', 've', 'vd', 'phi', 'theta', 'psi', 'mdot')
N = 60000


def case(traj, emit, wind, size_factor, seed):
    r = land(traj, wind_ne=wind, n_drops=N, size_factor=size_factor, seed=seed, **emit)
    r.pop('frames', None); r.pop('t_rel', None)
    return r


def main():
    rec = load_lap(DATA, LAP)
    s = rec.streams['telemetry']
    t0 = s.t[np.argmax(s['waypoint'] == LEG)] + 2.0
    i0 = int(np.searchsorted(s.t, t0))
    wind = tuple(float(v) for v in np.nan_to_num([s['wind_north'][i0], s['wind_east'][i0]]))
    r = run(rec, P.load_identified()['coefficients'], t0, DUR, REL, [copy.deepcopy(a) for _, a, _ in SC])
    traj = [{k: np.asarray(r[k][:, j], float) for k in KEYS} for j in range(len(SC))]
    k_rel = int(np.searchsorted(traj[0]['t'], REL))
    print('wind (north, east) %.1f, %.1f m/s; release from %.0f m at %.1f m/s' % (*wind, traj[0]['alt'][k_rel], r['Va'][k_rel, 0]))
    jobs, labels = [], []
    for j in (1, 2, 3):
        emit = SC[j][2]
        variants = dict(A=traj[j], B=with_release_of(traj[0], traj[j]), C=straight_from(traj[j], k_rel))
        for sf in (0.5, 0.25, 1.0):
            for v, tr in variants.items():
                jobs.append(dict(traj=tr, emit=emit, wind=wind, size_factor=sf, seed=1)); labels.append((j, sf, v))
        jobs.append(dict(traj=traj[j], emit=emit, wind=wind, size_factor=0.5, seed=2)); labels.append((j, 0.5, 'A2'))
    res = dict(zip(labels, run_cases(case, jobs)))
    out = dict(plan='water_release/chap23d_trajectory_plan.json', wind_north_east=wind, release_altitude_m=float(traj[0]['alt'][k_rel]),
               airspeed=float(r['Va'][k_rel, 0]), scenarios=[])
    fig, axs = plt.subplots(3, 1, figsize=(13, 11))
    for ax, j in zip(axs, (1, 2, 3)):
        on = traj[j]['mdot'] > 1e-4
        climb = float(traj[j]['alt'][on].max() - traj[j]['alt'][on].min())
        dev = float(np.max(np.hypot(traj[j]['north'][on] - traj[0]['north'][on], traj[j]['east'][on] - traj[0]['east'][on])))
        row = dict(name=SC[j][0], release_s=float(traj[j]['t'][on].max() - traj[j]['t'][on].min()),
                   altitude_change_during_release_m=climb, path_departure_m=dev, by_size={})
        for sf in (0.5, 0.25, 1.0):
            A, B, C = res[(j, sf, 'A')], res[(j, sf, 'B')], res[(j, sf, 'C')]
            sa, sb, sc_ = pattern_stats(A), pattern_stats(B), pattern_stats(C)
            row['by_size'][str(sf)] = dict(
                drop_mm=A.get('volume_mean_diameter_mm'), landed=dict(A=A['landed'], B=B['landed'], C=C['landed']),
                length90=dict(A=sa['length90'], B=sb['length90'], C=sc_['length90']),
                shift_A_from_B_m=float(np.hypot(sa['centroid'][0] - sb['centroid'][0], sa['centroid'][1] - sb['centroid'][1])),
                shift_A_from_C_m=float(np.hypot(sa['centroid'][0] - sc_['centroid'][0], sa['centroid'][1] - sc_['centroid'][1])),
                overlap_AB=overlap(A, B), overlap_AC=overlap(A, C),
                overlap_seeds=overlap(A, res[(j, 0.5, 'A2')]) if sf == 0.5 else None)
        b = row['by_size']['0.5']
        row['matters_vs_no_reaction'] = bool(b['overlap_AB'] < 0.8 and b['overlap_seeds'] > 0.9)
        row['matters_vs_straight'] = bool(b['overlap_AC'] < 0.8 and b['overlap_seeds'] > 0.9)
        out['scenarios'].append(row)
        print(f"{SC[j][0]:28s} climb {climb:5.1f} m  shift A-B {b['shift_A_from_B_m']:6.1f} m  A-C {b['shift_A_from_C_m']:6.1f} m  "
              f"overlap AB {b['overlap_AB']:.2f} AC {b['overlap_AC']:.2f} seeds {b['overlap_seeds']:.2f}  "
              f"length {b['length90']['A']:.0f} m  landed {100 * b['landed']['A']:.0f} %", flush=True)
        # picture: along and across the course the aircraft held when the valve opened
        e = np.array([traj[j]['ve'][k_rel], traj[j]['vn'][k_rel]]); e /= np.linalg.norm(e)
        rt = np.array([e[1], -e[0]])                                   # to the right of the course
        o = np.array([traj[j]['east'][k_rel], traj[j]['north'][k_rel]])
        to_track = lambda x, y: ((x - o[0]) * e[0] + (y - o[1]) * e[1], (x - o[0]) * rt[0] + (y - o[1]) * rt[1])
        for v, col, lab in (('C', 'tab:gray', 'from straight, level flight (chapter 23 assumption)'),
                            ('B', 'tab:orange', 'from the keep-the-water flight (no reaction)'),
                            ('A', 'tab:blue', "from the aircraft's own flight (chapter 21)")):
            q = res[(j, 0.5, v)]
            sub = np.random.default_rng(0).choice(len(q['x']), min(5000, len(q['x'])), replace=False, p=q['w'] / q['w'].sum())
            al, cr = to_track(q['x'][sub], q['y'][sub])
            ax.plot(al, cr, '.', ms=2, color=col, alpha=.35)
            ax.plot([], [], 'o', color=col, label=lab)
        al, cr = to_track(traj[j]['east'][on], traj[j]['north'][on])
        ax.plot(al, cr, 'k-', lw=2, label='flight path while releasing (85 m up)')
        ax.set_xlabel('along the course at valve opening (m)'); ax.set_ylabel('to the right of it (m)'); ax.grid(alpha=.3)
        ax.set_title(f"{SC[j][0]}\nshift from the no-reaction case {b['shift_A_from_B_m']:.1f} m (overlap {b['overlap_AB']:.2f}); "
                     f"from straight flight {b['shift_A_from_C_m']:.1f} m ({b['overlap_AC']:.2f})", fontsize=9)
    axs[0].legend(fontsize=7, loc='best')
    fig.suptitle('Chapter 23.4: where the water of the chapter 21 releases lands (simulation study, not validated; note the stretched vertical scale)')
    fig.tight_layout(); fig.savefig(WR / 'chap23_trajectory.png', dpi=110)
    json.dump(out, open(WR / 'chap23d_trajectory.json', 'w'), indent=1)


if __name__ == '__main__':
    main()

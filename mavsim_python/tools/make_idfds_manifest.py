"""
make_idfds_manifest
    - chapter 18: build the manifest and data-quality report of the IDF_DS
      SpeedyBee dataset: source and checksums of every file, what each lap
      contains, the acceptance checks of every lap, and a repeatability check
      (each lap is imported twice and must give the same fingerprint).

    usage: python tools/make_idfds_manifest.py "<path to Speedybee DataSet>" [archive.zip]
"""
import os, sys, json, datetime
from pathlib import Path
sys.path.insert(0, os.fspath(Path(__file__).parents[1]))
import numpy as np
from flight_data.idfds import find_laps, load_lap, sha256, CHANNELS
from flight_data.checks import run_checks

ARCHIVE = {'name': 'Speedybee DataSet.zip', 'size': 580834225, 'md5': 'fa6210078d8f615118027a5310dfc99c'}


def main(data_dir, archive=None):
    out_dir = Path(__file__).parents[1] / 'flight_data'
    laps = find_laps(data_dir)
    manifest = {
        'dataset': 'Fixed-Wing UAS Telemetry Benchmark (IDF_DS), SpeedyBee F405 / INAV subset',
        'doi': '10.5281/zenodo.16992976',
        'record': 'https://zenodo.org/records/16992976',
        'paper': 'https://doi.org/10.1038/s41597-026-06716-3',
        'license': 'CC-BY-4.0',
        'authors': 'Garcia Gascon, C. et al., Universitat Politecnica de Valencia',
        'archive': ARCHIVE,
        'manifest_created': datetime.date.today().isoformat(),
        'firmware': 'INAV 7.1.1 (SPEEDYBEEF405WING), log header: acc_1G 2048, motorOutput 1042-1850 us, looptime 1000 us',
        'channels': {k: {'source': v[0], 'unit': v[2], 'established_by': v[3]} for k, v in CHANNELS.items()},
        'laps': {},
    }
    if archive:
        manifest['archive']['md5_verified'] = _md5(archive) == ARCHIVE['md5']
    lines = ['# IDF_DS SpeedyBee subset: data-quality report', '',
             f'{len(laps)} laps with telemetry. Laps 1-120 are listed in the dataset readme; '
             f'not in this archive: {[k for k in range(1, 121) if k not in laps]}.', '',
             '| lap | duration (s) | GPS | checks | fingerprint | notes |', '|---|---|---|---|---|---|']
    n_pass = 0
    for k, (tfile, gfile) in laps.items():
        r1 = load_lap(data_dir, k)
        r2 = load_lap(data_dir, k)
        same = r1.fingerprint() == r2.fingerprint()
        checks = run_checks(r1)
        failed = [c[0] for c in checks if not c[2]]
        ok = not failed and same
        n_pass += ok
        g = r1.streams.get('gps')
        notes = [q[1] for q in r1.quality if q[0] != 'info'] + \
                [f'{q[0]}: {q[3]}' for q in r1.quality_flags if not q[2]]
        manifest['laps'][f'Lap{k:03d}'] = {
            'files': {name: {'path': p, 'sha256': h} for name, (p, h) in r1.provenance['files'].items()},
            'telemetry_samples': int(len(r1.streams['telemetry'].t)),
            'duration_s': round(float(r1.t1 - r1.t0), 2),
            'gps_fixes': int(len(g.t)) if g is not None else 0,
            'fingerprint': r1.fingerprint(),
            'repeatable': same,
            'checks': {c[0]: {'value': None if np.isnan(c[1]) else round(float(c[1]), 4), 'pass': c[2]} for c in checks},
            'quality': notes,
            'quality_flags': {q[0]: {'value': None if np.isnan(q[1]) else round(float(q[1]), 3), 'ok': q[2], 'note': q[3]}
                              for q in r1.quality_flags},
            'conventions_verified': ok,
            'wind_estimate_usable': bool(next((q[2] for q in r1.quality_flags if 'wind' in q[0]), False)),
        }
        lines.append(f'| {k} | {r1.t1 - r1.t0:.0f} | {len(g.t) if g is not None else 0} | '
                     f'{"conventions verified" if not failed else "FAIL: " + ", ".join(failed)}{"" if same else ", NOT repeatable"} | '
                     f'`{r1.fingerprint()[:12]}` | {"; ".join(notes)} |')
        print(f'Lap{k:03d}: {"ok" if ok else "FAIL " + str(failed)} {"; ".join(notes)}', flush=True)
    n_wind = sum(v['wind_estimate_usable'] for v in manifest['laps'].values())
    lines[3:3] = [f'{n_pass} of {len(laps)} laps pass every convention check (axes, units, frames, timing) and import repeatably.',
                  f'{n_wind} of {len(laps)} laps have a usable INAV wind estimate (needed for the derived airspeed).',
                  'Flags do not stop a lap from being used; they say what to be careful with.', '']
    manifest['summary'] = {'laps': len(laps), 'conventions_verified': n_pass, 'wind_estimate_usable': n_wind}
    with open(out_dir / 'idfds_manifest.json', 'w') as f:
        json.dump(manifest, f, indent=1)
    with open(out_dir / 'idfds_quality_report.md', 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print(f'{n_pass}/{len(laps)} laps pass; wrote flight_data/idfds_manifest.json and idfds_quality_report.md')


def _md5(path):
    import hashlib
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)

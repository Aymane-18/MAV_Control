"""
extract_gum_study
    - chapter 22e: read Appendix A (per-drop conditions and line lengths) of the
      USDA Forest Service NTDP 1351-2802 Gum-Thickener Study (2017) into
      water_release/gum_study_drops.json, labelling each drop as fit / test /
      seen / other per water_release/chap22e_drift_plan.json. Prints counts only.

    usage: python tools/extract_gum_study.py <gum study pdf>
"""
import sys, json, re, subprocess
from pathlib import Path

WR = Path(__file__).resolve().parents[1] / 'water_release'
num = lambda s: float(s.replace(',', ''))


def pages(pdf, a, b):
    return subprocess.run(['pdftotext', '-f', str(a), '-l', str(b), '-layout', pdf, '-'], capture_output=True, text=True).stdout


def main(pdf):
    cond, ll = {}, {}
    for line in pages(pdf, 35, 37).splitlines():
        w = line.split()
        if len(w) >= 15 and re.fullmatch(r'\d{3}', w[0]):
            # drop, chemical, dial, flow, volume, recovered, density, viscosity, refractometer (1 or 2 words), height, speed, wind, dir, T, RH
            tail = w[-6:]
            cond[int(w[0])] = dict(chemical=w[1], dial=int(w[2]), flow_gps=num(w[3]), volume_gal=num(w[4]), recovered_pct=num(w[5]),
                                   viscosity_cP=num(w[7]), height_ft=num(tail[0]), speed_kn=num(tail[1]), wind_mph=num(tail[2]),
                                   wind_dir_deg=num(tail[3]))
    for line in pages(pdf, 38, 40).splitlines():
        w = line.split()
        if len(w) >= 12 and re.fullmatch(r'\d{3}', w[0]):
            ll[int(w[0])] = {str(c): num(v) for c, v in zip([0.5, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10], w[1:12])}
            ll[int(w[0])]['source'] = 'Appendix A'
    # drops 133 and 134 fall in a page break of the line-length table:
    # 133 is in the unthickened dial-2 replicates table (per 100 gal, 0.5-3);
    # 134 (water, dial 4) only in Table 4 (line length at 0.5, matched on
    # height, recovery and wind)
    for line in pages(pdf, 51, 51).splitlines():
        w = line.split()
        if w and w[0] == '133' and 133 in cond:
            V = cond[133]['volume_gal']
            ll[133] = {str(c): round(num(v) * V / 100.0) for c, v in zip([0.5, 1, 2, 3], w[8:12])}
            ll[133]['source'] = 'replicates table (normalised x volume / 100)'
    if 134 in cond:
        c = cond[134]
        for line in pages(pdf, 14, 14).splitlines():
            w = line.split()
            if len(w) == 8 and w[0] == 'Water':
                rec, h, ws, wd = num(w[1]), num(w[3]), num(w[4]), num(w[5])
                if (rec, h, ws, wd) == (c['recovered_pct'], c['height_ft'], c['wind_mph'], c['wind_dir_deg']):
                    ll[134] = {'0.5': num(w[6]), 'source': 'Table 4 (0.5 level only)'}
    test = {101, 103, 134, 166, 183}
    drops = []
    for n in sorted(cond):
        if n not in ll:
            continue
        c = cond[n]
        chem = c['chemical'].lower()
        if chem == 'water' and c['dial'] == 4:
            s = 'test' if n in test else 'seen (drop 190, excluded)'
        elif chem == 'water' or chem.startswith('unthick'):
            s = 'fit'
        else:
            s = 'other (thickened)'
        drops.append(dict(drop=n, set=s, **c, line_length_ft=ll[n]))
    out = dict(source='USDA Forest Service NTDP 1351-2802, Gum-Thickener Study: Drop Test for Firefighting Operations, Marana, AZ (2017), Appendix A',
               url='https://www.fs.usda.gov/rm/fire/wfcs/documents/1351-2802_GumThickener_10-17-17b_150dpi.pdf',
               aircraft='CDF S-2T Tanker 93', wind_direction='degrees clockwise off the nose of the aircraft', drops=drops)
    json.dump(out, open(WR / 'gum_study_drops.json', 'w'), indent=1)
    from collections import Counter
    print(len(drops), 'drops with conditions and line lengths;', dict(Counter(d['set'] for d in drops)))
    print('conditions rows', len(cond), 'line-length rows', len(ll))


if __name__ == '__main__':
    main(sys.argv[1])

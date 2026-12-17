"""
ground_pattern
    - chapter 22: where released water lands, as the line length covered at
      or above a coverage level (the quantity measured in the USDA Forest
      Service airtanker drop tests).

    Model (the least complex that has the right ingredients):
      - the water leaves at a constant flow q for T = V / q seconds while the
        aircraft flies at U: a line of liquid of length l = U T along the
        track, holding lambda = q / U volume per unit length
      - the cloud spreads before it lands: each part of the line ends up as a
        Gaussian on the ground, across track sigma_y = (a + b h) (q / q_ref)^beta
        (wider from higher up; flow changes how the sheet breaks up), along
        track sigma_x = k sigma_y
      - coverage on the centre line: lambda / (sqrt(2 pi) sigma_y) times the
        along-track smoothing of the line
      - line length at coverage c: the length of track where that is >= c
    Not modelled: wind (it widens the pattern; not given per drop), the
    door opening and closing, evaporation, terrain, drop-size physics.

    Baseline: the water covers a strip of fixed width W evenly.

    Units as in the reports: feet, seconds, US gallons; coverage in gallons
    per 100 square feet.
"""
import numpy as np
from scipy.special import ndtr

KN = 1.68781          # ft/s per knot
Q_REF = 300.0          # gal/s


def centreline_coverage(x, U, V, q, sig_y, sig_x):
    """coverage (gal/100 sq ft) along the centre line at track positions x (ft)"""
    lam = q / U
    ell = U * V / q
    return 100.0 * lam / (np.sqrt(2 * np.pi) * sig_y) * (ndtr(x / sig_x) - ndtr((x - ell) / sig_x))


def line_length(c, U, V, q, h, params):
    """length (ft) of track covered at or above coverage c"""
    a, b, beta, k = params
    sig_y = max(a + b * h, 1.0) * (q / Q_REF) ** beta
    sig_x = k * sig_y
    ell = U * V / q
    x = np.linspace(-4 * sig_x, ell + 4 * sig_x, 4000)
    cov = centreline_coverage(x, U, V, q, sig_y, sig_x)
    return float((cov >= c).sum() * (x[1] - x[0]))


def uniform_strip_length(c, U, V, q, W):
    ell = U * V / q
    return ell if 100.0 * q / (U * W) >= c else 0.0


def _grid(v, n=5):
    if v is None:
        return None
    if isinstance(v, (list, tuple)):
        return np.linspace(v[0], v[1], n)
    return np.array([float(v)])


def predict_row(aircraft, row, params=None, W=None):
    """the longest predicted line over the conditions the report allows for this
    row (mirrors how the tables were built: the longest line among the drops)"""
    cols = aircraft['columns']
    r = dict(zip(cols, row))
    c = r['coverage']
    q = r.get('flow_gps', aircraft.get('flow_gps'))
    if r.get('height_ft') is not None:
        hs = _grid(r['height_ft'])
    elif isinstance(aircraft['height_ft'], list):
        hs = _grid(aircraft['height_ft'])
    else:
        hs = _grid(aircraft['height_range_ft'])
    Us = _grid(aircraft['airspeed_kn']) * KN
    Vs = _grid(aircraft['volume_gal'], 3)
    best = 0.0
    for U in Us:
        for V in Vs:
            if W is not None:
                best = max(best, uniform_strip_length(c, U, V, q, W))
                continue
            for h in hs:
                best = max(best, line_length(c, U, V, q, h, params))
    return best


def rows_of(data, names):
    out = []
    for nm in names:
        ac = data['aircraft'][nm]
        for row in ac['rows']:
            r = dict(zip(ac['columns'], row))
            out.append((nm, ac, row, r['coverage'], r['length_ft']))
    return out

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
    Us = _grid(r['airspeed_kn'] if r.get('airspeed_kn') is not None else aircraft['airspeed_kn']) * KN
    Vs = _grid(aircraft['volume_gal'], 3)
    qs = _grid(q, 3)
    best = 0.0
    for U in Us:
        for V in Vs:
            for qq in qs:
                if W is not None:
                    best = max(best, uniform_strip_length(c, U, V, qq, W))
                    continue
                for h in hs:
                    best = max(best, line_length(c, U, V, qq, h, params))
    return best


def rows_of(data, names):
    out = []
    for nm in names:
        ac = data['aircraft'][nm]
        for row in ac['rows']:
            r = dict(zip(ac['columns'], row))
            out.append((nm, ac, row, r['coverage'], r['length_ft']))
    return out


# ---------------------------------------------------------------- improved model family
U_REF = 200.0          # ft/s


def line_length_fast(c, U, V, q, h, p):
    """vectorised line length (ft) over arrays U, V, q, h for parameter dict p:
         a, b, beta, gamma : wide width sigma_w = (a + b h) (q/300)^beta (U/200)^gamma
         f, r              : fraction f of the water in a core r times narrower
         k                 : along-track spread = k sigma_w
    centre-line coverage = P (Phi(x/sx) - Phi((x - l)/sx)), P the cross-track peak"""
    U, V, q, h = np.broadcast_arrays(*(np.asarray(v, float) for v in (U, V, q, h)))
    sw = np.maximum(p['a'] + p['b'] * h, 1.0) * (q / Q_REF) ** p['beta'] * (U / U_REF) ** p.get('gamma', 0.0)
    f, r = p.get('f', 0.0), p.get('r', 1.0)
    lam = q / U
    P = 100.0 * lam / np.sqrt(2 * np.pi) * ((1 - f) / sw + f / (r * sw))
    sx = p['k'] * sw
    ell = U * V / q
    cmax = P * (2 * ndtr(ell / (2 * sx)) - 1)
    lo = -8 * sx; hi = ell / 2
    for _ in range(50):                                   # C(x) rises on (-inf, l/2]
        mid = 0.5 * (lo + hi)
        up = P * (ndtr(mid / sx) - ndtr((mid - ell) / sx)) >= c
        hi = np.where(up, mid, hi); lo = np.where(up, lo, mid)
    return np.where(c < cmax, ell - 2 * hi, 0.0)


def predict_row_fast(aircraft, row, p, n=5):
    r = dict(zip(aircraft['columns'], row))
    c = r['coverage']
    q = r.get('flow_gps', aircraft.get('flow_gps'))
    if r.get('height_ft') is not None:
        hs = _grid(r['height_ft'])
    elif isinstance(aircraft['height_ft'], list):
        hs = _grid(aircraft['height_ft'], n)
    else:
        hs = _grid(aircraft['height_range_ft'], n)
    Us = _grid(r['airspeed_kn'] if r.get('airspeed_kn') is not None else aircraft['airspeed_kn'], n) * KN
    Vs = _grid(aircraft['volume_gal'], 3)
    qs = _grid(q, 3)
    U, V, H, Q = np.meshgrid(Us, Vs, hs, qs, indexing='ij')
    return float(line_length_fast(c, U, V, Q, H, p).max())

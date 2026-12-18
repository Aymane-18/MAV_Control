"""
mixed_boom
    - chapter 25: a spray boom described nozzle by nozzle, so that nozzles of
      different sizes can sit side by side on it (a "mixed" boom).

    Each nozzle has a position across the track, an orifice diameter and a
    drop-size spectrum. Nozzles that share an orifice form a group. Every
    group is flown through the same air with spray_boom.spray and the results
    are put together, each drop remembering the group it came from.

    The share of the flow each group takes is either given (measured) or
    follows from the orifice areas at a common pressure.
"""
import numpy as np
from .spray_boom import spray, rosin_rammler, rr_volume_below


def layout(n_nozzles, boom_span_m, pattern):
    """nozzle positions evenly across the boom, with the orifices repeating in the
    given pattern from the left tip. Returns (y positions, orifice of each nozzle)."""
    y = (np.arange(n_nozzles) + 0.5) / n_nozzles * boom_span_m - boom_span_m / 2
    orifice = np.array([pattern[i % len(pattern)] for i in range(n_nozzles)], float)
    return y, orifice


def area_flow_shares(orifice):
    """share of the boom flow through each orifice size, flow taken as proportional
    to orifice area (same pressure and discharge coefficient). Returns {orifice: share}."""
    sizes = np.unique(orifice)
    a = np.array([(orifice == s).sum() * s ** 2 for s in sizes])
    return {float(s): float(v) for s, v in zip(sizes, a / a.sum())}


def composite(groups, shares):
    """percentiles of the flow-weighted mixture of the groups' spectra.
    groups: {key: spectrum dict}; shares: {key: share of the flow}. Diameters in m."""
    d = np.geomspace(5e-6, 3e-3, 4000)
    F = sum(shares[k] * np.array([rr_volume_below(groups[k], x) for x in d]) for k in groups)
    pick = lambda f: float(np.interp(f, F, d))
    return dict(Dv10=pick(0.1), Dv50=pick(0.5), Dv90=pick(0.9), below_100um=float(np.interp(100e-6, d, F)))


def spray_mixed(nozzle_y, orifice, spectra, flow_m3s, shares=None, n_drops=200000, seed=1, **kw):
    """one pass of a mixed boom. spectra: {orifice: spectrum}; shares: {orifice: share
    of the flow}, from the orifice areas when not given. Other arguments go to
    spray_boom.spray. Returns the merged landed drops with 'group' (orifice of the
    nozzle each came from), and the per-group results under 'groups'."""
    nozzle_y, orifice = np.asarray(nozzle_y, float), np.asarray(orifice, float)
    shares = area_flow_shares(orifice) if shares is None else {float(k): float(v) for k, v in shares.items()}
    span = float(nozzle_y.max() - nozzle_y.min())
    parts = {}
    for j, (o, share) in enumerate(sorted(shares.items())):
        sel = np.isclose(orifice, o)
        parts[o] = spray(n_nozzles=int(sel.sum()), span_m=span, nozzle_y=nozzle_y[sel], spectrum=spectra[o],
                         flow_m3s=flow_m3s * share, n_drops=max(2000, int(round(n_drops * share))), seed=seed + j, **kw)
    cat = lambda key: np.concatenate([parts[o][key] for o in parts])
    applied = sum(p['applied_m3'] for p in parts.values())
    return dict(x=cat('x'), y=cat('y'), w=cat('w'), w_tracer=cat('w_tracer'), d_land=cat('d_land'), x_release=cat('x_release'),
                x_release_all=cat('x_release_all'), landed=cat('landed'), y_end=cat('y_end'), x_end=cat('x_end'), w_start=cat('w_start'),
                group=np.concatenate([np.full(len(parts[o]['x']), o) for o in parts]),
                applied_m3=applied, shares=shares, groups=parts,
                fate={k: float(sum(parts[o]['fate'][k] * parts[o]['applied_m3'] for o in parts) / applied) for k in ('landed', 'left_downwind', 'still_airborne')})

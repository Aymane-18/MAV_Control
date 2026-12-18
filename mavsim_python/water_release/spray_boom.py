"""
spray_boom
    - chapter 24: an agricultural spray boom on an aircraft, and where its
      spray lands.

    The difference from an airtanker drop (chapters 22 and 23) is only the
    release. There is no load to deform and burst: liquid leaves a row of
    nozzles already atomised, and from there the drops fly to the ground with
    exactly the physics chapter 23 validated (cloud_model.fly: Clift-Gauvin
    drag, wind, an optional wing wake, wet-bulb evaporation).

    Release stage
      - each nozzle passes q = Cd A sqrt(2 P / rho) at gauge pressure P
        (Bernoulli through an orifice, the same hydraulics as chapter 20)
      - the jet leaves at v = sqrt(2 P / rho), pointed by the nozzle's
        deflection angle relative to the airflow
      - the liquid is already drops: their sizes come from the spectrum the
        caller supplies

    The drop-size spectrum is an INPUT, not a prediction. DEFAULT_SPECTRUM
    below is illustrative only. The field tests (tools/test_spray_field.py,
    tools/test_spray_field_b.py) use Rosin-Rammler distributions through
    measured percentiles; see water_release/chap24_report.md.
"""
import numpy as np

from .cloud_model import (fly, RHO_A, G, GAL, FT, KNOT, Wake,
                          coverage_grid as _coverage_grid)

# An illustrative spectrum: a gamma distribution of radius with a volume median
# near 200 um, in the general region of a "medium" agricultural spray. It is
# NOT from a standard or a measurement.
DEFAULT_SPECTRUM = dict(kind='gamma', k=4.0, r_mean=1.0e-4, placeholder=True)
HECTARE = 1.0e4             # m2


# The default orifice (1.9 mm) is chosen only so the demo applies a rate in
# the range aerial application normally uses (tens of L/ha); it is a nominal
# setting, not a particular nozzle.
def orifice_flow(P_pa, area_m2, Cd=0.8, rho_l=1000.0):
    """flow (m3/s) and jet speed (m/s) through one nozzle orifice"""
    v = np.sqrt(2 * P_pa / rho_l)
    return Cd * area_m2 * v, v


def rosin_rammler(Dv10, Dv90):
    """the Rosin-Rammler volume distribution through two measured percentiles (diameters, m)"""
    q = np.log(np.log(1 / 0.1) / np.log(1 / 0.9)) / np.log(Dv90 / Dv10)
    X = Dv90 / np.log(10.0) ** (1 / q)
    return dict(kind='rosin_rammler', X=float(X), q=float(q),
                Dv50=float(X * np.log(2.0) ** (1 / q)), Dv10=float(Dv10), Dv90=float(Dv90))


def rosin_rammler_points(d1, F1, d2, F2):
    """the Rosin-Rammler volume distribution through two points (diameter m, volume fraction below)"""
    q = np.log(np.log(1 / (1 - F1)) / np.log(1 / (1 - F2))) / np.log(d1 / d2)
    X = d1 / np.log(1 / (1 - F1)) ** (1 / q)
    return dict(kind='rosin_rammler', X=float(X), q=float(q), Dv50=float(X * np.log(2.0) ** (1 / q)))


def rr_volume_below(spec, d):
    return float(1 - np.exp(-(d / spec['X']) ** spec['q']))


def sample_spectrum(n, rng, spec=None):
    """drop radii (m) and the share of volume each carries"""
    spec = DEFAULT_SPECTRUM if spec is None else spec
    if spec.get('kind', 'gamma') == 'rosin_rammler':
        # diameters drawn from the VOLUME distribution 1 - exp(-(d/X)^q), so every
        # simulated drop carries the same share of the liquid (no heavy-tail noise)
        d = spec['X'] * (-np.log(1.0 - rng.random(n))) ** (1.0 / spec['q'])
        return np.maximum(d, 5e-6) / 2, np.full(n, 1.0 / n)
    if spec.get('kind', 'gamma') != 'gamma':
        raise ValueError('spectrum kind must be gamma or rosin_rammler')
    r = rng.gamma(spec['k'], spec['r_mean'] / spec['k'], n)
    w = r ** 3
    return r, w / w.sum()


def spray(U, height_m, n_nozzles=40, span_m=14.0, P_pa=2.0e5, orifice_m=1.9e-3, Cd=0.8,
          deflection_deg=0.0, pass_length_m=400.0, spectrum=None, rho_l=1000.0,
          wind=(0.0, 0.0), T_a=293.15, RH=0.5, n_drops=60000, dt=0.02, seed=1,
          evaporate=True, wake=None, dt_release=0.05, record=None, y_offset=0.0,
          record_points=2500, flow_m3s=None, crossing_y=None, solids=0.0, dt_late=None, y_stop=None, abl=None, nozzle_y=None, impact_interp=False):
    """one spray pass. The aircraft flies along +x at U, height_m above the crop.

    Returns the landed drops (x, y, mass share), the applied volume, and what
    fraction of it reached the ground."""
    rng = np.random.default_rng(seed)
    A = np.pi * orifice_m ** 2 / 4
    q1, v_jet = orifice_flow(P_pa, A, Cd, rho_l)
    q_total = q1 * n_nozzles if flow_m3s is None else flow_m3s   # m3/s off the whole boom
    T = pass_length_m / U
    volume = q_total * T
    n_steps = max(1, int(round(T / dt_release)))
    dt_release = T / n_steps                       # whole steps that span the pass exactly (chapter 27b)
    per_step = max(40, n_drops // n_steps)
    n = per_step * n_steps
    r, vshare = sample_spectrum(n, rng, spectrum)
    # nozzles evenly along the boom, the pass stepped along the track
    # flown on the aircraft's own centre line (the wake is centred there);
    # y_offset moves the finished pass sideways afterwards
    y = (rng.integers(0, n_nozzles, n) + 0.5) / n_nozzles * span_m - span_m / 2
    if nozzle_y is not None:                       # nozzles at given positions across the track (m)
        y = np.asarray(nozzle_y, float)[rng.integers(0, len(nozzle_y), n)] + rng.uniform(-0.1, 0.1, n)
    # release times spread evenly through each step, not bunched at its middle
    t_rel = (np.repeat(np.arange(n_steps), per_step) + rng.random(n)) * dt_release
    x = U * t_rel
    pos = np.column_stack((x, y, np.full(n, height_m)))
    # the jet leaves backwards and down relative to the aircraft, then the air
    # takes it; deflection turns the jet into the airflow
    th = np.radians(deflection_deg)
    vel = np.tile(np.array([U - v_jet * np.cos(th), 0.0, -v_jet * np.sin(th)]), (n, 1))
    w = np.empty(n)
    for i in range(n_steps):
        s_ = slice(i * per_step, (i + 1) * per_step)
        w[s_] = vshare[s_] / vshare[s_].sum() * (volume / n_steps)
    w_start = w.copy()                             # what each drop carried at the nozzle (the tracer)
    frames = [] if record else None
    crossing = dict(y=crossing_y) if crossing_y is not None else None
    pos, vel, r, w, keep, _ = fly(pos, vel, r, w, rho_l=rho_l, wind=wind, wake=wake, crossing=crossing, abl=abl, impact_interp=impact_interp, max_steps=max(20000, int(600.0 / (dt_late or dt))),
                                  height_m=height_m, dt=dt, evaporate=evaporate, T_a=T_a, RH=RH,
                                  record=record, frames=frames, x_rel=x.copy(),
                                  record_points=record_points, solids=solids, dt_late=dt_late, y_stop=y_stop)
    pos[:, 1] += y_offset
    if frames:
        for f in frames:
            f['pos'][:, 1] += y_offset
    return dict(x=pos[keep, 0], y=pos[keep, 1], w=w[keep], applied_m3=volume,
                landed_m3=float(w[keep].sum()), on_ground=float(w[keep].sum() / volume),
                flow_m3s=q_total, jet_speed=float(v_jet), pass_s=float(T),
                rate_l_per_ha=float(1e3 * volume / (pass_length_m * span_m / HECTARE)),
                spectrum=DEFAULT_SPECTRUM if spectrum is None else spectrum, frames=frames,
                span_m=span_m, height_m=height_m, U=U, n_total=n, per_step=per_step,
                dt_release=dt_release, t_release=t_rel, crossing=crossing,
                x_release=x[keep],                    # where along the track each landed drop left the boom (m)
                # every released drop, landed or not, for accounting by release (chapter 27b)
                x_release_all=x, landed=keep, y_end=pos[:, 1] - y_offset, x_end=pos[:, 0],
                w_tracer=w_start[keep], w_start=w_start,
                d_land=2 * r[keep],                   # diameter of each landed drop (m)
                # where the tracer went, as shares of what was sprayed (they sum to 1)
                fate=dict(landed=float(w_start[keep].sum() / volume),
                          left_downwind=float(w_start[~keep & (pos[:, 1] - y_offset < (y_stop if y_stop is not None else -np.inf))].sum() / volume),
                          still_airborne=float(w_start[~keep & ~(pos[:, 1] - y_offset < (y_stop if y_stop is not None else -np.inf))].sum() / volume)))


def fate_by_release(res, x_band, y_edges):
    """where the tracer of the drops RELEASED inside x_band (m along the track)
    ended up, as shares of what those same drops carried at the nozzle:
    landed in each interval of y_edges (m across the track), landed elsewhere,
    and not landed. The shares sum to 1 and none can be negative, because the
    same drops are counted at release and at the end."""
    rel = (res['x_release_all'] >= x_band[0]) & (res['x_release_all'] < x_band[1])
    w, landed, y = res['w_start'][rel], res['landed'][rel], res['y_end'][rel]
    total = w.sum()
    y_edges = np.asarray(y_edges, float)
    inside = [float(w[landed & (y >= lo) & (y < hi)].sum() / total) for lo, hi in zip(y_edges[:-1], y_edges[1:])]
    elsewhere = float(w[landed & ((y < y_edges[0]) | (y >= y_edges[-1]))].sum() / total)
    return dict(landed_in=inside, landed_elsewhere=elsewhere, not_landed=float(w[~landed].sum() / total), released_m3=float(total))


def swath_profile(res, dy_m=1.0, trim_m=50.0):
    """deposition across the swath: y (m) and volume per unit area (L/ha).

    The ends of the pass are trimmed, so the profile is the steady part."""
    x, y, w = res['x'], res['y'], res['w']
    if len(x) == 0:
        return np.zeros(1), np.zeros(1)
    lo, hi = x.min() + trim_m, x.max() - trim_m
    m = (x >= lo) & (x <= hi)
    if m.sum() < 10:
        m = np.ones(len(x), bool); lo, hi = x.min(), x.max()
    length = max(hi - lo, 1e-6)
    edges = np.arange(y[m].min() - dy_m, y[m].max() + 2 * dy_m, dy_m)
    vol, _ = np.histogram(y[m], bins=edges, weights=w[m])
    area = length * dy_m                                    # m2 per strip
    return 0.5 * (edges[:-1] + edges[1:]), 1e3 * vol / (area / HECTARE)


def swath_metrics(res, dy_m=1.0, cv_target=0.5):
    """effective swath width and uniformity.

    The effective swath is the width over which deposition stays above
    cv_target x the mean of the central plateau; the CV is taken over it."""
    y, dep = swath_profile(res, dy_m)
    if dep.max() <= 0:
        return dict(effective_swath_m=0.0, cv=float('nan'), peak_l_per_ha=0.0, centre_m=0.0)
    peak = dep.max()
    inside = dep >= cv_target * peak
    width = inside.sum() * dy_m
    d = dep[inside]
    return dict(effective_swath_m=float(width), cv=float(d.std() / d.mean()) if len(d) else float('nan'),
                peak_l_per_ha=float(peak), centre_m=float(np.average(y, weights=dep)))


def downwind_fraction(res, edges_m=(0.0, 10.0, 25.0, 50.0, 100.0, 200.0, 400.0), span_m=14.0):
    """share of the applied volume landing in bands downwind of the swath edge.

    Downwind is -y here, matching a wind blowing that way."""
    y, w = res['y'], res['w']
    edge = -span_m / 2
    out = {}
    for a, b in zip(edges_m[:-1], edges_m[1:]):
        m = (y <= edge - a) & (y > edge - b)
        out[f'{a:.0f}-{b:.0f} m'] = float(w[m].sum() / res['applied_m3'])
    out[f'beyond {edges_m[-1]:.0f} m'] = float(w[y <= edge - edges_m[-1]].sum() / res['applied_m3'])
    out['never landed'] = float(1.0 - res['on_ground'])
    return out

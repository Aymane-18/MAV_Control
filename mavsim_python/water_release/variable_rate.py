"""
variable_rate
    - chapter 27: a variable-rate spray pass, from the aircraft's flight to the
      deposit on the ground.

    The chain, in the order things happen:
      flight      a point-mass aircraft (airspeed, climb angle, height) flown
                  at constant thrust with a height hold, through a wind that
                  may change along the track. It gives the position, ground
                  speed and height against time.                (fly_pass)
      receiver    position fixes at a fixed rate, each one late by a latency.
      controller  at each fix: look ahead by the lead time, read the
                  prescription there, and command
                  flow = rate x swath x ground speed.           (command)
      flow        the boom flow follows the command after a short delay with a
                  first-order lag; a zero command shuts it off. (boom_flow)
      spray       what leaves the boom lands some way along the track, by a
                  distribution taken from the spray model of chapters 24-25.
                                                                (deposit)

    Units: time s, distance m, flow L/min, application rate L/ha.
"""
import numpy as np

G = 9.81
L_HA_TO_L_M2 = 1e-4


# ---------------------------------------------------------------- flight
AT402B = dict(mass=3600.0, S=27.3, span=15.57, CD0=0.045, e=0.75, rho=1.2)   # from memory; a mid-load working weight


def fly_pass(V0, h0, duration, wind_along=None, dt=0.01, ac=AT402B, k_h=0.15, k_d=0.15):
    """point-mass flight along a straight track at constant thrust (trimmed for
    V0 in still air) with a height hold acting on the lift coefficient.
    wind_along(s, t) is the wind along the track (m/s, positive = tailwind).
    Returns dict of t, s (along track), h, V (airspeed), Vg (ground speed), gamma."""
    m, S, rho = ac['mass'], ac['S'], ac['rho']
    AR = ac['span'] ** 2 / S
    k = 1.0 / (np.pi * AR * ac['e'])
    q0 = 0.5 * rho * V0 ** 2
    CL0 = m * G / (q0 * S)
    thrust = q0 * S * (ac['CD0'] + k * CL0 ** 2)
    wind_along = wind_along or (lambda s, t: 0.0)
    n = int(round(duration / dt)) + 1
    out = {key: np.zeros(n) for key in ('t', 's', 'h', 'V', 'Vg', 'gamma', 'wind')}
    w_prev = wind_along(0.0, 0.0)
    V, gam, h, s = V0, 0.0, h0, 0.0               # airspeed V0, trimmed, in whatever wind is found at the start
    for i in range(n):
        t = i * dt
        w = wind_along(s, t)
        Vg = V * np.cos(gam) + w
        out['t'][i], out['s'][i], out['h'][i], out['V'][i], out['Vg'][i], out['gamma'][i], out['wind'][i] = t, s, h, V, Vg, gam, w
        hdot = V * np.sin(gam)
        CL = float(np.clip(CL0 + k_h * (h0 - h) - k_d * hdot, 0.0, 1.6))
        q = 0.5 * rho * V ** 2
        Lift, Drag = q * S * CL, q * S * (ac['CD0'] + k * CL ** 2)
        wdot = (w - w_prev) / dt                     # the air mass accelerating along the track is felt as a change of airspeed
        V += dt * ((thrust - Drag) / m - G * np.sin(gam) - wdot * np.cos(gam))
        gam += dt * ((Lift - m * G * np.cos(gam)) / (m * V) + wdot * np.sin(gam) / V)
        h += dt * hdot
        s += dt * Vg
        w_prev = w
    return out


def steady_pass(Vg, h0, duration, dt=0.01):
    """a pass at constant ground speed and height (what the published tests assume)"""
    t = np.arange(int(round(duration / dt)) + 1) * dt
    return dict(t=t, s=Vg * t, h=np.full(len(t), h0), V=np.full(len(t), Vg), Vg=np.full(len(t), Vg), gamma=np.zeros(len(t)), wind=np.zeros(len(t)))


# ---------------------------------------------------------------- prescription
class Prescription:
    """application rate (L/ha) along the track: edges (m, increasing) and one rate per interval; zero outside"""

    def __init__(self, edges, rates):
        self.edges, self.rates = np.asarray(edges, float), np.asarray(rates, float)
        assert len(self.edges) == len(self.rates) + 1

    def rate(self, s):
        i = np.searchsorted(self.edges, s, side='right') - 1
        ok = (i >= 0) & (i < len(self.rates))
        return np.where(ok, self.rates[np.clip(i, 0, len(self.rates) - 1)], 0.0)


def required_flow(rate_L_ha, swath_m, Vg):
    """boom flow (L/min) that lays rate_L_ha on a swath at ground speed Vg"""
    return rate_L_ha * L_HA_TO_L_M2 * swath_m * Vg * 60.0


# ---------------------------------------------------------------- receiver and controller
def command(flight, presc, swath_m, lead_s=0.5, gps_hz=5.0, latency_s=0.0, phase=0.0, interpolate=False):
    """commanded flow (L/min) against time. At each position fix (every 1/gps_hz,
    first one at `phase`) the controller knows where the aircraft was latency_s
    ago and its ground speed then, looks ahead lead_s at that speed, reads the
    prescription there and holds the flow until the next fix.
    interpolate=True: between fixes the controller dead-reckons, carrying the last
    reported position forward at the last reported speed (it acts every step but
    knows nothing newer than the last fix)."""
    t, s, Vg = flight['t'], flight['s'], flight['Vg']
    dt = t[1] - t[0]
    tf = np.arange(phase, t[-1] + 1e-9, 1.0 / gps_hz)            # fix times
    k = np.searchsorted(tf, t + 1e-9, side='right') - 1          # latest fix at each time (-1: none yet)
    kf = np.round(tf[np.clip(k, 0, None)] / dt).astype(int)      # its time step
    j = np.clip(kf - int(round(latency_s / dt)), 0, len(t) - 1)  # what that fix reports
    s_seen, v_seen = s[j], Vg[j]
    if interpolate:                                              # carried forward from the fix at its speed; nothing newer is read
        s_seen = s_seen + v_seen * (t - tf[np.clip(k, 0, None)])
    cmd = required_flow(presc.rate(s_seen + v_seen * lead_s), swath_m, v_seen)
    return np.where(k >= 0, cmd, 0.0)


# ---------------------------------------------------------------- boom flow
def boom_flow(cmd, dt, tau, delay=0.0):
    """boom flow following the command: a pure delay, then a first-order lag.
    A zero command shuts the flow off (after the delay) without a tail."""
    n = int(round(delay / dt))
    c = np.concatenate((np.zeros(n), cmd))[:len(cmd)] if n > 0 else np.concatenate((cmd[-n:], np.full(-n, cmd[-1]))) if n < 0 else cmd
    q = np.zeros(len(c))
    a = 1.0 - np.exp(-dt / tau) if tau > 0 else 1.0
    for i in range(1, len(c)):
        q[i] = 0.0 if c[i] <= 0 else q[i - 1] + a * (c[i] - q[i - 1])
    return q


def fit_lag(t_meas, cmd_meas, act_meas, dt=0.01):
    """delay and time constant that best reproduce a measured flow trace
    (least squares, the model sampled at the measurement times). The logged
    command is held between samples. Returns (tau, delay, rms)."""
    t = np.arange(0.0, t_meas[-1] + dt / 2, dt)
    cmd = cmd_meas[np.clip(np.searchsorted(t_meas, t + 1e-9, side='right') - 1, 0, None)]
    idx = np.round(t_meas / dt).astype(int)
    best = None
    for delay in np.arange(-0.10, 0.2001, 0.01):
        for tau in np.arange(0.01, 0.4001, 0.005):
            e = boom_flow(cmd, dt, tau, delay)[idx] - act_meas
            r = float(np.sqrt(np.mean(e ** 2)))
            if best is None or r < best[2]:
                best = (float(tau), float(delay), r)
    return best


def predict_trace(t_meas, cmd_meas, tau, delay, dt=0.01):
    t = np.arange(0.0, t_meas[-1] + dt / 2, dt)
    cmd = cmd_meas[np.clip(np.searchsorted(t_meas, t + 1e-9, side='right') - 1, 0, None)]
    return boom_flow(cmd, dt, tau, delay)[np.round(t_meas / dt).astype(int)]


# ---------------------------------------------------------------- spray to ground
def throw_kernel(res, half_width_m, pass_length_m, bin_m=0.5, span=(-40.0, 80.0), trim_m=20.0):
    """distribution of (landing position - release position) along the track,
    for the tracer landing within half_width_m of the middle of the deposit.
    res: a spray result with x_release. Drops released near the ends of the
    simulated pass are left out. Returns (offsets, share per bin summing to the
    landed share of what those drops carried)."""
    x0, x1 = trim_m, pass_length_m - trim_m
    yc = np.average(res['y'], weights=res['w_tracer'])
    sel = (res['x_release'] >= x0) & (res['x_release'] <= x1)
    near = sel & (np.abs(res['y'] - yc) <= half_width_m)
    edges = np.arange(span[0] - bin_m / 2, span[1] + bin_m, bin_m)   # cells centred on whole multiples of the cell
    hist, _ = np.histogram((res['x'] - res['x_release'])[near], bins=edges, weights=res['w_tracer'][near])
    released = res['applied_m3'] * (x1 - x0) / pass_length_m
    return 0.5 * (edges[1:] + edges[:-1]), hist / released


def deposit(flight, flow_L_min, kernel, swath_m, ds=0.5, s_range=None):
    """application rate laid on the ground (L/ha) along the track, averaged over
    the kernel's band taken as one swath wide: every bit of flow is spread
    along the track by the throw kernel from where it left the boom."""
    off, share = kernel
    t, s = flight['t'], flight['s']
    step = np.diff(t)                                             # each step's own length: recorder clocks are uneven
    lo, hi = s_range or (s[0] + off[0], s[-1] + off[-1])
    grid = np.arange(lo, hi + ds / 2, ds)
    # litres released per cell: the running total against distance, read at the cell edges
    # (dropping each time step whole into one cell leaves a ripple when a step covers more than a cell)
    total = np.concatenate(([0.0], np.cumsum(0.5 * (flow_L_min[1:] + flow_L_min[:-1]) / 60.0 * step)))
    rel = np.diff(np.interp(np.append(grid - ds / 2, grid[-1] + ds / 2), s, total))
    kb = off[1] - off[0]
    assert abs(kb - ds) < 1e-9, 'kernel bin and ds must match'
    n0 = int(np.floor(off[0] / ds + 0.5))
    frac = off[0] - n0 * ds                                       # part of a cell by which the kernel sits off the grid
    full = np.convolve(rel, share)                                # index i + j  ->  position grid[i] + off[j]
    land = np.zeros(len(grid))
    a = max(0, -n0); b = min(len(full), len(grid) - n0)
    land[a + n0:b + n0] = full[a:b]                               # land[k] belongs at grid[k] + frac
    if abs(frac) > 1e-9:                                          # put it where it belongs, keeping the total
        cum = np.concatenate(([0.0], np.cumsum(land)))
        edges = np.append(grid - ds / 2, grid[-1] + ds / 2)
        land = np.diff(np.interp(edges, edges + frac, cum, left=0.0, right=cum[-1]))
    return grid, land / (ds * swath_m) / L_HA_TO_L_M2


def onset_position(grid, dep, full_rate, threshold=0.1, card_m=2.0, origin=0.0):
    """where cards laid every card_m would first show spray: the first card, in
    the direction of travel, at which the deposit reaches threshold x the full rate"""
    cards = np.arange(origin + card_m * np.ceil((grid[0] - origin) / card_m), grid[-1], card_m)
    d = np.interp(cards, grid, dep)
    hit = np.where(d >= threshold * full_rate)[0]
    return float(cards[hit[0]]) if len(hit) else float('nan')


def zone_accuracy(grid, dep, presc, tol=0.10):
    """share of the prescribed length (rate > 0) on which the deposit is within tol of the prescription"""
    r = presc.rate(grid)
    on = r > 0
    return float(np.mean(np.abs(dep[on] / r[on] - 1) <= tol)) if on.any() else float('nan')

"""
cloud_model
    - chapter 22g: predict the cloud a released load forms, and the pattern it
      leaves on the ground, from first principles. Every constant comes from
      the literature (see water_release/chap23_cloud_plan.json, frozen in
      commit 99d5196); none is fitted to drop-test data.

    Stages, in order:
      1. release    the load leaves the tank at the flow the record gives, as a
                    run of liquid masses, one per time slice
      2. intact     each mass is decelerated by drag (C_D 2.5, Simpkins & Bales
                    1972) and flattens; it breaks at the Bond-number time
                    t* = 65 B^-1/4 of the same work
      3. breakup    the mass becomes drops drawn from the gamma distributions
                    Legendre (2024) measured for ligament, bag-rim and bag-film
                    breakup (via Denner 2026)
      4. flight     the drops fall with Clift-Gauvin drag and the Liu
                    deformation factor, in wind, losing mass by evaporation
                    (Beard-Pruppacher Sherwood number, wet-bulb temperature)
      5. ground     the landed mass becomes coverage on a grid

    mass='slice' follows the frozen plan (each 0.05 s slice is a mass the size
    of the discharge area); mass='load' is variant B of amendment 2 (the whole
    load deforms as one mass and widens tenfold before breaking).

    Units are SI inside; the helpers at the end convert to the feet and gallons
    per 100 square feet the drop tests use.
"""
import numpy as np

# ---- constants (all from the cited literature, none fitted here)
G = 9.80665                 # m/s2
RHO_A = 1.20                # kg/m3, air at 20 C
MU_A = 1.81e-5              # Pa s
D_V = 2.5e-5                # m2/s, water vapour in air
SC = 0.6                    # Schmidt number
CD_MASS = 2.5               # drag of the intact liquid mass (Simpkins & Bales 1972)
T_STAR_BREAK = 65.0         # t* = 65 B^-1/4 (Simpkins & Bales 1972)
FLATTEN = 9.0               # R(t) = r0 (1 + 9 (t/t_b)^2): about tenfold at breakup (Honeywell 1973)
TANK_HEAD_M = 1.0           # m, exit head (Swanson et al., via Amorim 2011)
# Legendre (2024) gamma distributions of drop radius, via Denner (2026)
MODES = (('ligament', 4.7, 339e-6), ('bag rim', 4.0, 669e-6), ('bag film', 11.0, 319e-6))

FT = 0.3048                 # m per foot
GAL = 3.785411784e-3        # m3 per US gallon
KNOT = 0.514444             # m/s


def exit_speed(head_m=TANK_HEAD_M):
    """Bernoulli exit speed (m/s) for a tank head"""
    return np.sqrt(2 * G * head_m)


def mass_radius(q, w_e):
    """radius (m) of the liquid mass leaving the tank, from the effective discharge area"""
    return np.sqrt(q / (np.pi * w_e))


def breakup_time(U, r0, sigma, rho_l):
    """time (s) from release to breakup of an intact mass (Simpkins & Bales 1972)"""
    We = RHO_A * U ** 2 * r0 / sigma
    B = 0.375 * CD_MASS * We
    t_star = T_STAR_BREAK * B ** -0.25
    return t_star * r0 / (U * np.sqrt(RHO_A / rho_l)), We, B


def sample_radii(n, rng, modes=None):
    """drop radii (m) and the share of VOLUME each drop carries.

    modes is a sequence of (name, k, mean radius in m) or
    (name, k, mean radius, volume fraction). Without fractions the modes split
    the volume equally, as in chapter 23.1; chapter 23.3 sweeps both."""
    modes = MODES if modes is None else modes
    fr = np.array([(m[3] if len(m) > 3 else 1.0 / len(modes)) for m in modes], float)
    fr = fr / fr.sum()
    radii, weight = [], []
    for i, m in enumerate(modes):
        k, r_mean = m[1], m[2]
        cnt = max(1, n // len(modes) + (1 if i < n % len(modes) else 0))
        r = rng.gamma(k, r_mean / k, cnt)
        radii.append(r)
        w = r ** 3                                  # within a mode, volume goes as r^3
        weight.append(fr[i] * w / w.sum())          # between modes, as the given fractions
    r = np.concatenate(radii); w = np.concatenate(weight)
    # shuffle: run() hands each release slice a contiguous block of this array,
    # so without this every slice would draw from one mode only
    perm = rng.permutation(len(r))
    return r[perm], w[perm]


def drag_coeff(Re):
    """Clift & Gauvin (1971) sphere drag.

    The Liu et al. (1993) deformation factor that Denner (2026) adds is left
    out: it is calibrated for high-Weber spray just after breakup and fails the
    plan's terminal-speed check in free fall (21 % low over 0.5-3 mm against
    Gunn & Kinzer). Sphere drag alone is within 3 % on average, 11 % at 3 mm."""
    Re = np.maximum(Re, 1e-6)
    return 24.0 / Re * (1 + 0.15 * Re ** 0.687 + 0.0175 * Re / (1 + 42500 * Re ** -1.16))


def p_sat(T):
    """saturation vapour pressure (Pa), Tetens, T in K"""
    Tc = T - 273.15
    return 610.78 * np.exp(17.27 * Tc / (Tc + 237.3))


def rho_vs(T):
    """saturation vapour density (kg/m3)"""
    return p_sat(T) * 0.018015 / (8.314462 * T)


def wet_bulb(T_a, RH):
    """Stull (2011) wet-bulb temperature (K); T_a in K, RH as a fraction"""
    th = T_a - 273.15; phi = 100.0 * RH
    return 273.15 + (th * np.arctan(0.151977 * np.sqrt(phi + 8.313659)) + np.arctan(th + phi)
                     - np.arctan(phi - 1.676331) + 0.00391838 * phi ** 1.5 * np.arctan(0.023101 * phi) - 4.686035)


def sherwood(Re):
    x = np.sqrt(np.maximum(Re, 0.0)) * SC ** (1 / 3)
    # Beard & Pruppacher (1971): Sh = 2 f_v, f_v = 1 + 0.108 x^2 (x < 1.4), 0.78 + 0.308 x above
    return np.where(x < 1.4, 2 + 0.216 * x ** 2, 1.56 + 0.616 * x)


class Wake:
    """the trailing vortex pair of an elliptically loaded wing (classical
    lifting-line theory; chapter 23, water_release/chap23_wake_plan.json).

    The pair shed as the aircraft passes a point sinks under its own induction
    and drags the air, and the cloud, down with it. Nothing here is fitted."""

    def __init__(self, span_m, mass_kg, U, rho_a=RHO_A, core_frac=0.05, decay_s=None,
                 ground_effect=False, crosswind=0.0, decay_b=None, prop=None, turb_frac=0.0):
        # chapter 24f options (chap24f_plan.json), all off by default, all need ground_effect:
        #   decay_b    m/s; circulation = gamma0 exp(-decay_b age / semispan)
        #   prop       dict(R, omega, z_off, tau): solid-body swirl of the propeller slipstream
        #   turb_frac  turbulence inside the wake, as a fraction of the local wake speed (see fly)
        self.decay_b = decay_b; self.prop = prop; self.turb_frac = turb_frac
        self.b = span_m; self.U = U
        self.bp = np.pi / 4 * span_m                       # spacing of the rolled-up pair
        self.r_c = core_frac * span_m
        self.gamma0 = 4 * mass_kg * G / (np.pi * rho_a * U * span_m)
        self.w0 = self.gamma0 / (2 * np.pi * self.bp)      # descent speed of the pair
        self.decay_s = decay_s
        # ground_effect: the pair starts at the release height and moves with
        # its two mirror images below the ground (chap24d_plan.json); the
        # whole system drifts sideways at the crosswind speed (m/s along +y)
        self.ground_effect = ground_effect
        self.crosswind = crosswind
        self._paths = {}

    def _path(self, height_m, t_max=200.0, dt=0.02):
        """half-spacing and height of the pair against age, in ground effect (RK4)"""
        key = round(float(height_m), 4)
        if key not in self._paths:
            k = self.gamma0 / (4 * np.pi)

            def f(s_):
                a, z = s_
                d = a * a + z * z
                return np.array([k * a * a / (z * d), -k * z * z / (a * d)])
            n = int(t_max / dt) + 1
            out = np.empty((n, 2)); s_ = np.array([self.bp / 2, max(float(height_m), 0.2)])
            for i in range(n):
                out[i] = s_
                k1 = f(s_); k2 = f(s_ + 0.5 * dt * k1); k3 = f(s_ + 0.5 * dt * k2); k4 = f(s_ + dt * k3)
                s_ = s_ + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            # the slipstream axis: a marker on the centreline carried down by the four vortices
            zs = np.empty(n); zc = max(float(height_m) + (self.prop or {}).get('z_off', 0.0), 0.3)
            for i in range(n):
                zs[i] = zc
                a, z = out[i]
                wz = -2 * k * a * (1 / (a * a + (zc - z) ** 2) - 1 / (a * a + (zc + z) ** 2)) * 2
                zc = max(zc + wz * dt, 0.3)
            self._paths[key] = (np.arange(n) * dt, out[:, 0], out[:, 1], zs)
        return self._paths[key]

    def agdisp_turbulence(self, x, y, z, t, height_m, x_rel=None):
        """what the AGDISP turbulence closure needs from the wake (chapter 24f, second part):
        the distance to the nearest of the two vortices, and the turbulence the
        propeller jet adds, q2 = 0.2034 u_axial^2 (MOD 6.0 Eqs. 23-32; 8.29 Agbkg).
        self.jet = dict(R, dU) switches the jet on."""
        age = np.maximum(t - (x - (0.0 if x_rel is None else x_rel)) / self.U, 0.0)
        ta, aa, za, zs = self._path(height_m)
        tau = age
        if self.decay_b:
            s_ = self.b / 2
            tau = s_ / self.decay_b * (1 - np.exp(-self.decay_b * age / s_))
        a = np.interp(tau, ta, aa); z_v = np.interp(tau, ta, za); yc = self.crosswind * age
        r_v = np.minimum(np.hypot(y - (yc + a), z - z_v), np.hypot(y - (yc - a), z - z_v))
        q2 = np.zeros(len(r_v))
        jet = getattr(self, 'jet', None)
        if jet:
            xj = 11.785 * jet['R'] + self.U * age
            e = 15.174 * np.hypot(y - yc, z - np.interp(tau, ta, zs)) / xj
            q2 = 0.2034 * (11.785 * jet['R'] * jet['dU'] / xj / (1 + 0.25 * e * e) ** 2) ** 2
        return r_v, q2

    def velocity(self, x, y, z, t, height_m, x_rel=None):
        """air velocity (m/s) induced at points (x, y, z), t seconds after release.

        The vortex pair at a point was shed when the aircraft passed it. A drop
        released at x_rel has since moved to x, so the pair it now sits in is
        t - (x - x_rel) / U old. (Without x_rel the old convention applies:
        everything released at t = 0 from x = 0.)"""
        age = np.maximum(t - (x - (0.0 if x_rel is None else x_rel)) / self.U, 0.0)
        g = self.gamma0 if self.decay_s is None else self.gamma0 * np.exp(-age / self.decay_s)
        v = np.zeros((len(np.atleast_1d(x)), 3))
        if self.ground_effect:
            ta, aa, za, zs = self._path(height_m)
            tau = age
            if self.decay_b:
                # a weakening pair follows the same path more slowly: its clock is the
                # integral of the decay factor
                s_ = self.b / 2
                fac = np.exp(-self.decay_b * age / s_)
                g = self.gamma0 * fac
                tau = s_ / self.decay_b * (1 - fac)
            a = np.interp(tau, ta, aa); z_v = np.interp(tau, ta, za)
            yc = self.crosswind * age
            if self.prop:
                pr = self.prop
                dy = y - yc; dz = z - np.interp(tau, ta, zs)
                if 'v_tip' in pr:
                    # AGDISP MOD 6.0 Eq. 33 and the 8.29 code: solid-body swirl out to a disc
                    # that widens with the jet, tip speed falling as the square of the radius
                    Rn = (11.785 * pr['R'] + self.U * age) / 11.785
                    om = pr['v_tip'] * (pr['R'] / Rn) ** 2 / Rn * ((dy ** 2 + dz ** 2) <= Rn ** 2)
                else:
                    om = pr['omega'] * np.exp(-age / pr['tau']) * np.exp(-((dy ** 2 + dz ** 2) / pr['R'] ** 2) ** 3)
                v[:, 1] += -om * dz                         # clockwise seen from behind
                v[:, 2] += om * dy
            for sign in (+1.0, -1.0):
                for img in (+1.0, -1.0):                   # the vortex, then its mirror image
                    dy = y - (yc + sign * a); dz = z - img * z_v
                    r2 = dy ** 2 + dz ** 2 + 1e-9
                    swirl = (sign * img * g) / (2 * np.pi) * (1 - np.exp(-1.256 * r2 / self.r_c ** 2)) / r2
                    v[:, 1] += -swirl * dz
                    v[:, 2] += swirl * dy
            return v
        z_v = np.maximum(height_m - self.w0 * age, self.bp / 2)   # stops descending in ground effect
        for sign in (+1.0, -1.0):
            dy = y - sign * self.bp / 2; dz = z - z_v
            r2 = dy ** 2 + dz ** 2 + 1e-9
            swirl = (sign * g) / (2 * np.pi) * (1 - np.exp(-1.256 * r2 / self.r_c ** 2)) / r2
            v[:, 1] += -swirl * dz                         # counter-rotating: down between the pair
            v[:, 2] += swirl * dy
        return v


def fly(pos, vel, r, w, rho_l=1000.0, wind=(0.0, 0.0), wake=None, height_m=0.0, dt=0.02,
        evaporate=True, T_a=293.15, RH=0.3, t0=0.0, max_steps=20000, record=None, frames=None,
        x_rel=None, record_points=2500, crossing=None, solids=0.0, dt_late=None, y_stop=None, abl=None,
        impact_interp=False):
    """fly drops to the ground: drag, wind, an optional wake, and evaporation.

    Shared by the airtanker release (run) and the spray boom (spray_boom), so
    both use exactly the same drop physics. Arrays are modified in place.
    abl (optional) switches on the atmospheric surface layer: a dict with
    z_ref (height the wind was measured at, m) and z0 (roughness length, m).
    The wind then follows a log profile and each drop feels turbulence
    (chap24c_plan.json). Without it the wind is uniform and steady.
    impact_interp places a drop that reaches the ground, or passes the
    crossing plane, where its path cut that surface inside the step, instead
    of at the end of the step (chapter 24e).
    Returns pos, vel, r, w, a mask of the drops that landed, and the clock."""
    n = len(r)
    wind3 = np.array([wind[0], wind[1], 0.0])
    w_ref = float(np.hypot(wind[0], wind[1]))
    turb = abl is not None and w_ref > 1e-6
    if turb:
        z0, z_ref = abl['z0'], abl['z_ref']
        ln_ref = np.log((z_ref + z0) / z0)
        u_star = 0.4 * w_ref / ln_ref
        e_a = wind3 / w_ref; e_c = np.array([-e_a[1], e_a[0], 0.0])
        sig = u_star * np.array(abl.get('sigma_over_ustar', (2.4, 1.9, 1.25)))
        rng_t = np.random.default_rng(abl.get('seed', 7))
        fl = rng_t.standard_normal((n, 3)) * sig          # fluctuation along wind, across, vertical
        agd = abl.get('model') == 'agdisp'
        if agd:
            q2_amb = 0.845 * (w_ref / np.log(z_ref / z0)) ** 2
            fl = rng_t.standard_normal((n, 3)) * np.sqrt(q2_amb / 3.0)
    wturb = wake is not None and getattr(wake, 'turb_frac', 0.0) > 0
    if wturb:
        rng_w = np.random.default_rng(11); fw = np.zeros((n, 3))
    T_wb = wet_bulb(T_a, RH)
    if crossing is not None:
        # where and with how much liquid each drop first passes the plane
        # y = crossing['y'] (going towards -y): what a drift tower would catch
        crossing['x'] = np.full(n, np.nan); crossing['z'] = np.full(n, np.nan); crossing['w'] = np.zeros(n)
    alive = np.ones(n, bool)
    steps = 0
    t_fly = float(t0)
    dt0 = dt
    # a drop carrying a non-volatile fraction (solids, by volume) cannot shrink
    # below its residue; such drops are never removed for being small
    r_core = r * solids ** (1.0 / 3.0) if solids > 0 else None
    r_dead = 0.0 if solids > 0 else 2e-5
    while alive.any() and steps < max_steps:
        if dt_late is not None and t_fly - t0 > 5.0:
            dt = dt_late
        idx = np.flatnonzero(alive)
        if turb and agd:
            # AGDISP closure as a random walk: q2 = ambient + propeller jet, each component
            # q2/3, eddy scale min(0.65 z, 0.6 r to a vortex), time scale half of
            # scale / (slip + 0.375 q)  (MOD 6.0 Eqs. 12-15, 27, 39; 8.29 Agbkg)
            zz = np.maximum(pos[idx, 2], 0.0)
            air = wind3[None, :] * (np.log((zz + z0) / z0) / ln_ref)[:, None]
            lam = 0.65 * np.maximum(zz, 0.1); q2 = np.full(len(idx), q2_amb)
            if wake is not None and wake.ground_effect:
                r_v, q2p = wake.agdisp_turbulence(pos[idx, 0], pos[idx, 1], pos[idx, 2], t_fly, height_m, None if x_rel is None else x_rel[idx])
                lam = np.minimum(lam, np.maximum(0.6 * r_v, 0.05)); q2 = q2 + q2p
            qq = np.sqrt(q2)
            a_ = np.exp(-dt * 2 * (np.linalg.norm(vel[idx] - air, axis=1) + 0.375 * qq) / lam)[:, None]
            fl[idx] = a_ * fl[idx] + (np.sqrt(1 - a_[:, 0] ** 2) * qq / np.sqrt(3.0))[:, None] * rng_t.standard_normal((len(idx), 3))
            air = air + fl[idx]
        elif turb:
            zz = np.maximum(pos[idx, 2], 0.0)
            air = wind3[None, :] * (np.log((zz + z0) / z0) / ln_ref)[:, None]
            slip = np.linalg.norm(vel[idx] - air, axis=1)
            TL = 0.5 * np.maximum(zz, 0.1) / sig[2] / np.sqrt(1 + (1.5 * slip / sig[2]) ** 2)
            a_ = np.exp(-dt / TL)[:, None]
            fl[idx] = a_ * fl[idx] + np.sqrt(1 - a_ ** 2) * sig * rng_t.standard_normal((len(idx), 3))
            air = air + fl[idx, 0:1] * e_a + fl[idx, 1:2] * e_c
            air[:, 2] += fl[idx, 2]
        else:
            air = np.broadcast_to(wind3, (len(idx), 3))
        if wake is not None:
            vw = wake.velocity(pos[idx, 0], pos[idx, 1], pos[idx, 2], t_fly, height_m,
                               None if x_rel is None else x_rel[idx])
            air = air + vw
            if wturb:
                # turbulence inside the wake (24f): an Ornstein-Uhlenbeck fluctuation whose
                # strength follows the local wake speed, eddy size the vortex core radius
                sw = wake.turb_frac * np.linalg.norm(vw, axis=1)
                aw = np.exp(-dt * np.maximum(sw, 1e-3) / wake.r_c)[:, None]
                fw[idx] = aw * fw[idx] + (np.sqrt(1 - aw[:, 0] ** 2) * sw)[:, None] * rng_w.standard_normal((len(idx), 3))
                air = air + fw[idx]
        u_rel = vel[idx] - air
        sp = np.linalg.norm(u_rel, axis=1)
        Re = 2 * r[idx] * RHO_A * sp / MU_A
        kk = 3 * drag_coeff(Re) * RHO_A * sp / (8 * rho_l * r[idx])
        vel[idx] = (vel[idx] - np.array([0, 0, G]) * dt + (kk * dt)[:, None] * air) / (1 + kk * dt)[:, None]
        y_before = pos[idx, 1].copy()
        pos[idx] += vel[idx] * dt
        t_fly += dt
        if crossing is not None:
            hit = (y_before > crossing['y']) & (pos[idx, 1] <= crossing['y']) & (pos[idx, 2] > 0)
            if hit.any():
                j = idx[hit]
                crossing['x'][j] = pos[j, 0]; crossing['z'][j] = pos[j, 2]; crossing['w'][j] = w[j]
                if impact_interp:                  # back along the step to the plane itself
                    back = (pos[j, 1] - crossing['y']) / np.minimum(vel[j, 1], -1e-9)
                    crossing['x'][j] = pos[j, 0] - vel[j, 0] * back
                    crossing['z'][j] = pos[j, 2] - vel[j, 2] * back
        if evaporate:
            # dm/dt = pi d D Sh (rho_surface - rho_air), Sh on the diameter (2 in still air)
            dm = np.pi * (2 * r[idx]) * D_V * sherwood(Re) * (rho_vs(T_wb) - RH * rho_vs(T_a))
            m = 4 / 3 * np.pi * r[idx] ** 3 * rho_l - np.maximum(dm, 0.0) * dt
            new_r = np.cbrt(np.maximum(m, 0.0) * 3 / (4 * np.pi * rho_l))
            if r_core is not None:
                new_r = np.maximum(new_r, r_core[idx])
            w[idx] *= (new_r / np.maximum(r[idx], 1e-12)) ** 3
            r[idx] = new_r
        if impact_interp:
            under = pos[idx, 2] < 0
            if under.any():                        # back along the step to the ground itself
                j = idx[under]
                back = pos[j, 2] / np.minimum(vel[j, 2], -1e-9)
                pos[j] -= vel[j] * back[:, None]
                pos[j, 2] = 0.0
        gone = (pos[idx, 2] <= 0) | (r[idx] < r_dead)
        if y_stop is not None:
            gone |= pos[idx, 1] < y_stop
        alive[idx[gone]] = False
        steps += 1
        if record and frames is not None and steps % record == 0 and len(frames) < 2000:
            sub = np.arange(0, n, max(1, n // record_points))
            frames.append(dict(t=float(t_fly), phase='drops', pos=pos[sub].copy(),
                               r=r[sub].copy(), alive=alive[sub].copy(), index=sub))
    dt = dt0
    return pos, vel, r, w, (r >= r_dead) & (pos[:, 2] <= 0), t_fly


def run(volume_m3, q_m3s, U, height_m, rho_l=1000.0, sigma=0.072, wind=(0.0, 0.0),
        T_a=293.15, RH=0.3, n_drops=4000, slice_s=0.05, dt=0.02, seed=1, evaporate=True,
        head_m=TANK_HEAD_M, history=False, mass='slice', wake=None, record=None, modes=None,
        record_points=2500, abl=None, impact_interp=False):
    """one drop, from the tank to the ground.

    The aircraft flies along +x at U (m/s); wind is (x, y) m/s; height is the
    release height above the ground. Returns the landed drops and a summary.
    """
    rng = np.random.default_rng(seed)
    w_e = exit_speed(head_m)
    r0 = mass_radius(q_m3s, w_e)
    T = volume_m3 / q_m3s
    n_slices = max(1, int(round(T / slice_s)))
    vol_slice = volume_m3 / n_slices
    per_slice = max(60, n_drops // n_slices)
    T_wb = wet_bulb(T_a, RH)
    # --- stage 2: the intact mass. Every slice sees the same history, so it is
    # computed once; the slices differ only by where the aircraft was.
    t_b, We0, B = breakup_time(max(U, 1.0), r0, sigma, rho_l)
    p = np.array([0.0, 0.0, height_m]); v = np.array([U, 0.0, -w_e])
    t = 0.0
    frames = [] if record else None
    while t < t_b and p[2] > 0:
        if record and len(frames) % 1 == 0:
            frames.append(dict(t=float(t), phase='mass', mass_pos=p.copy(),
                               mass_radius=float(r0 * (1 + FLATTEN * (t / t_b) ** 2))))
        R = r0 * (1 + FLATTEN * (t / t_b) ** 2)
        air = np.array([wind[0], wind[1], 0.0])
        if wake is not None:
            air = air + wake.velocity(np.array([p[0]]), np.array([p[1]]), np.array([p[2]]), t, height_m)[0]
        u_rel = v - air
        sp = np.linalg.norm(u_rel)
        k = 3 * CD_MASS * RHO_A * sp * R ** 2 / (8 * rho_l * r0 ** 3)
        v = (v - np.array([0, 0, G]) * dt + k * dt * air) / (1 + k * dt)
        p = p + v * dt
        t += dt
    if mass == 'load':
        # the whole load deforms as one mass and widens about tenfold before it
        # breaks (Honeywell 1973, B-17 2000-gal drop photographs)
        R_b = (1 + FLATTEN) * (3 * volume_m3 / (4 * np.pi)) ** (1 / 3)
    else:
        R_b = r0 * (1 + FLATTEN)
    dRdt = 2 * (R_b - r0) / t_b
    if record:
        hist_frames = frames
    hist = dict(breakup_s=float(t), breakup_height_m=float(p[2]), mass_radius_m=float(r0),
                radius_at_breakup_m=float(R_b), We=float(We0), Bond=float(B),
                reached_ground_intact=bool(p[2] <= 0))
    if p[2] <= 0:
        x = np.array([U * (i + 0.5) * T / n_slices + p[0] for i in range(n_slices)])
        return dict(x=x, y=np.zeros(n_slices), w=np.full(n_slices, vol_slice), volume_m3=volume_m3,
                    landed_m3=volume_m3, recovered=1.0, r0_m=float(r0), exit_speed=float(w_e),
                    release_s=float(T), history=hist, frames=frames)
    # --- stage 3: drops, all slices at once
    n = per_slice * n_slices
    r, vshare = sample_radii(n, rng, modes)
    y = (rng.random(n) * 2 - 1) * R_b
    x_off = np.repeat(U * (np.arange(n_slices) + 0.5) * T / n_slices, per_slice)
    w = np.empty(n)
    for i in range(n_slices):
        s_ = slice(i * per_slice, (i + 1) * per_slice)
        w[s_] = vshare[s_] / vshare[s_].sum() * vol_slice
    pos = np.column_stack((p[0] + x_off, p[1] + y, np.full(n, p[2])))
    vel = np.tile(v, (n, 1)); vel[:, 1] += (y / R_b) * dRdt
    # --- stage 4: flight
    pos, vel, r, w, keep, t_fly = fly(pos, vel, r, w, rho_l=rho_l, wind=wind, wake=wake, height_m=height_m, abl=abl, impact_interp=impact_interp,
                                      dt=dt, evaporate=evaporate, T_a=T_a, RH=RH, t0=float(t),
                                      record=record, frames=frames, x_rel=x_off,
                                      record_points=record_points)
    hist['evaporated_fraction'] = float(1 - w[keep].sum() / volume_m3)
    xs, ys, ws = pos[keep, 0], pos[keep, 1], w[keep]
    return dict(x=xs, y=ys, w=ws, volume_m3=volume_m3, landed_m3=float(ws.sum()),
                recovered=float(ws.sum() / volume_m3), r0_m=float(r0), exit_speed=float(w_e),
                release_s=float(T), history=hist, frames=frames, per_slice=per_slice, n_slices=n_slices)


def coverage_grid(res, dx_ft=5.0, dy_ft=5.0):
    """coverage (gal per 100 sq ft) on a grid; returns x (ft), y (ft), coverage"""
    x = res['x'] / FT; y = res['y'] / FT; g = res['w'] / GAL
    if len(x) == 0:
        return np.zeros(1), np.zeros(1), np.zeros((1, 1))
    xi = np.floor((x - x.min()) / dx_ft).astype(int); yi = np.floor((y - y.min()) / dy_ft).astype(int)
    nx, ny = xi.max() + 1, yi.max() + 1
    cov = np.zeros((ny, nx))
    np.add.at(cov, (yi, xi), g)
    return x.min() + np.arange(nx) * dx_ft, y.min() + np.arange(ny) * dy_ft, cov / (dx_ft * dy_ft) * 100.0


def line_lengths(res, levels, dx_ft=5.0, dy_ft=5.0):
    """total length (ft) covered at or above each level (the measure the drop tests use)"""
    xs, _, cov = coverage_grid(res, dx_ft, dy_ft)
    prof = cov.max(axis=0)
    return {float(c): float((prof >= c).sum() * dx_ft) for c in levels}

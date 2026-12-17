"""
hose_nozzle
    - chapter 20: steady flow and jet reaction force of a water-jet nozzle
      system fed through a hose, after Yamauchi et al. (2023), Front. Robot.
      AI 10:1273676 (the "Dragon Firefighter" flying hose).

    Water enters a hose at gauge pressure P and leaves through nozzle units.
    Each unit has four outlets, two "roll" (r) and two "pitch" (p) nozzles,
    so a unit passes 2 (Q_r + Q_p). Pressure losses follow the paper's
    equations 2-7 (Bernoulli with a hose friction factor and loss
    coefficients for the branch, elbow, swivel joint and nozzle, Table 1).
    Each jet pushes back on the nozzle with its momentum flux
        F = rho Q^2 / (Cc A_nzls)
    where Cc = 1 in the paper (Cc < 1 models a jet that contracts below the
    outlet area, which also lowers the flow for a given pressure).

    Only STEADY operation is modelled and compared with measurements;
    start-up and shut-down transients are not.

    Configurations
      'two_units'  the 4 m robot: root -> 2 m hose -> middle unit (2) ->
                   2 m hose -> head unit (1)
      'head_unit'  the 2 m force-test rig: root -> 2 m hose -> head unit
"""
import json
import os
import numpy as np
from scipy.optimize import fsolve

RHO = 1000.0
HERE = os.path.dirname(os.path.abspath(__file__))


class HoseNozzleSystem:
    def __init__(self, table1=None, outlet_diameter=0.006, Cc=1.0, eq2_as_printed=True):
        if table1 is None:
            table1 = json.load(open(os.path.join(HERE, 'dff_benchmark.json')))['rig']['table1']
        t = table1
        self.lam, self.L = t['lambda'], t['L_m']
        self.xi = dict(c=t['xi_c'], B=t['xi_B'], el=t['xi_el'], SW=t['xi_SW'], nz=t['xi_nzls'])
        self.A, self.Ac, self.AB = t['A_mm2'] * 1e-6, t['Ac_mm2'] * 1e-6, t['AB_mm2'] * 1e-6
        self.Ael, self.ASW = t['Ael_mm2'] * 1e-6, t['ASW_mm2'] * 1e-6
        self.An = np.pi * outlet_diameter ** 2 / 4
        self.Cc = Cc
        # equation 2 as printed carries Q1r + Q2p through the front hose; by
        # continuity it should be the head unit's Q1r + Q1p (changes flows < 0.5 %)
        self.eq2_as_printed = eq2_as_printed

    # ---------------------------------------------------------------- losses
    def _hose(self, Q):
        D = 2 * np.sqrt(self.A / np.pi)
        return self.lam / 2 * (Q / self.A) ** 2 * self.L / D

    def _outlet(self, q, elbow, branch_flow=None):
        """head per unit mass needed to push q through one outlet path"""
        xi, An = self.xi, self.An
        qb = q if branch_flow is None else branch_flow
        h = 0.5 * (q / (self.Cc * An)) ** 2 + 0.5 * xi['B'] * (qb / self.AB) ** 2 \
            + 0.5 * xi['SW'] * (q / self.ASW) ** 2 + 0.5 * xi['nz'] * (q / An) ** 2
        if elbow:
            h += 0.5 * xi['el'] * (q / self.Ael) ** 2
        return h

    # ---------------------------------------------------------------- solve
    def solve(self, P, configuration='head_unit'):
        """steady state at root gauge pressure P (Pa). Returns a dict with the
        flow of every outlet (m^3/s), unit flows and reaction forces (N)"""
        rho = RHO
        if configuration == 'head_unit':
            def f(z):
                P1, a, b = z
                return np.array([(P - P1) / rho - self._hose(2 * (a + b)),
                                 P1 / rho + 0.5 * (2 * a / self.Ac) ** 2 - self._outlet(a, elbow=True),
                                 P1 / rho + 0.5 * (2 * (a + b) / self.A) ** 2 - self._outlet(b, elbow=False)]) * 1e-2
            z, info, ok, msg = fsolve(f, [0.9 * P, 6e-4 * np.sqrt(P / 6e5), 6e-4 * np.sqrt(P / 6e5)], full_output=True)
            P1, a, b = z
            Q = dict(Q1r=a, Q1p=b)
            units = {'head': 2 * (a + b)}
            forces = {'head': 2 * rho * (a ** 2 + b ** 2) / (self.Cc * self.An)}
            pressures = dict(P1=P1)
        elif configuration == 'two_units':
            def f(z):
                P1, P2, a, b, c, d = z
                Qtot = 2 * (a + b + c + d)
                qf = 2 * (a + d) if self.eq2_as_printed else 2 * (a + b)
                return np.array([
                    (P2 - P1) / rho - (self._hose(qf) + 0.5 * self.xi['c'] * (qf / self.Ac) ** 2),
                    (P - P2) / rho - self._hose(Qtot),
                    P1 / rho + 0.5 * (2 * a / self.Ac) ** 2 - self._outlet(a, elbow=True),
                    P1 / rho + 0.5 * (2 * (a + b) / self.A) ** 2 - self._outlet(b, elbow=False),
                    P2 / rho + 0.5 * (2 * (a + b + c) / self.Ac) ** 2 - self._outlet(c, elbow=True, branch_flow=2 * (a + b + c)),
                    P2 / rho + 0.5 * (Qtot / self.A) ** 2 - self._outlet(d, elbow=False, branch_flow=Qtot)]) * 1e-2
            g = 6e-4 * np.sqrt(P / 6e5)
            z, info, ok, msg = fsolve(f, [0.8 * P, 0.9 * P, g, g, g, g], full_output=True)
            P1, P2, a, b, c, d = z
            Q = dict(Q1r=a, Q1p=b, Q2r=c, Q2p=d)
            units = {'head': 2 * (a + b), 'middle': 2 * (c + d)}
            forces = {'head': 2 * rho * (a ** 2 + b ** 2) / (self.Cc * self.An),
                      'middle': 2 * rho * (c ** 2 + d ** 2) / (self.Cc * self.An)}
            pressures = dict(P1=P1, P2=P2)
        else:
            raise ValueError(configuration)
        if ok != 1:
            raise RuntimeError(f'flow network did not converge at P = {P:.0f} Pa: {msg}')
        return dict(Q=Q, unit_flow=units, force=forces, pressure=pressures,
                    total_flow=sum(units.values()), residual=float(np.max(np.abs(info['fvec']))))

    # ---------------------------------------------------------------- release interface
    def release(self, P, directions, configuration='head_unit'):
        """interface for chapter 21: given root pressure P and the unit vector
        each outlet points along (dict outlet -> 3-vector in the mount frame,
        two outlets per name), return the water released per second (kg/s)
        and the force on the mount (N, mount frame; jets push back opposite
        to where they point). Steady state only."""
        s = self.solve(P, configuration)
        F = np.zeros(3)
        for name, q in s['Q'].items():
            d = np.asarray(directions[name], float)
            F -= 2 * RHO * q ** 2 / (self.Cc * self.An) * d / np.linalg.norm(d)
        return dict(mass_flow=RHO * s['total_flow'], force=F, flows=s['Q'])

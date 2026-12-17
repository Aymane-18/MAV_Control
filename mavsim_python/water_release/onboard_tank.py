"""
onboard_tank
    - chapter 21: a water tank carried by the aircraft, released either
      through a nozzle driven by compressed air in the tank ('pressurised') or
      through a door in the tank floor ('gravity').

    The release physics is the part tested in chapter 20 (steady state):
      flow       Q = A sqrt(2 dP / rho / (1 / Cc^2 + xi_nzls))
      jet force  F = rho Q^2 / (Cc A), pushing opposite to the jet
    with xi_nzls from Yamauchi et al. (2023) Table 1. Chapter 20 found this
    force about 20 % high on their rig, so runs are repeated with the force
    scaled by FORCE_SCALES to show that uncertainty.

    Not tested anywhere (assumptions, stated in the report):
      - the air in the tank expands polytropically, p V^n constant
        (n = 1 slow / isothermal, n = 1.4 fast / adiabatic)
      - the water's driving head uses the specific force the aircraft feels
        (so a pull-up pushes the water out faster; zero-g stops a gravity dump)
      - no slosh, no air ingestion until the tank is nearly empty, and the
        water sits on the centre of gravity (no centre-of-gravity shift)
      - the valve or door opens and closes instantly

    All quantities are arrays over simulated aircraft (n,).
"""
import json
import os
import numpy as np

RHO = 1000.0
P_ATM = 101325.0
_T1 = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dff_benchmark.json')))['rig']['table1']
XI_NZLS = _T1['xi_nzls']
FORCE_SCALES = (1.0, 0.8)       # published model; 20 % lower as measured in chapter 20


class OnboardTank:
    def __init__(self, n, mode='pressurised', water_kg=0.5, tank_volume=0.75e-3, air_gauge=2.0e5,
                 polytropic=1.0, outlet_diameter=0.004, Cc=1.0, direction=(0.0, 0.0, 1.0),
                 position=(0.0, 0.0, 0.06), tank_floor_area=0.0075, force_scale=1.0):
        """direction: where the water leaves (body frame, x forward, z down);
        position: outlet position relative to the centre of gravity (m);
        tank_floor_area: horizontal area of the tank (for the water height)"""
        bc = lambda v: np.broadcast_to(np.asarray(v, float), (n,)).copy()
        self.mode = np.array([mode] * n) if isinstance(mode, str) else np.asarray(mode)
        self.water = bc(water_kg)
        self.V_tank = bc(tank_volume)
        self.V_air0 = self.V_tank - self.water / RHO
        self.p0_abs = bc(air_gauge) + P_ATM
        self.n_poly = bc(polytropic)
        self.A = np.pi * bc(outlet_diameter) ** 2 / 4
        self.Cc = bc(Cc)
        self.dir = np.broadcast_to(np.asarray(direction, float).reshape(-1, 1) if np.ndim(direction) == 1
                                   else np.asarray(direction, float), (3, n)).copy()
        self.dir /= np.linalg.norm(self.dir, axis=0)
        self.pos = np.broadcast_to(np.asarray(position, float).reshape(-1, 1) if np.ndim(position) == 1
                                   else np.asarray(position, float), (3, n)).copy()
        self.floor = bc(tank_floor_area)
        self.force_scale = bc(force_scale)
        self.open = np.zeros(n, bool)
        self.released = np.zeros(n)          # kg let out so far (bookkeeping check)

    def driving_pressure(self, specific_force_z):
        """gauge pressure at the outlet (Pa). specific_force_z: body-z specific
        force (m/s^2; about -g in level flight), which sets the water's weight"""
        V_air = self.V_tank - self.water / RHO
        p_air = np.where(self.mode == 'pressurised',
                         self.p0_abs * (self.V_air0 / np.maximum(V_air, 1e-9)) ** self.n_poly - P_ATM, 0.0)
        head = RHO * np.maximum(-specific_force_z, 0.0) * (self.water / RHO) / self.floor
        return np.maximum(p_air + head, 0.0)

    def step(self, dt, specific_force_z):
        """advance by dt with the valves as set in self.open; returns the
        water mass flow (kg/s) and the force and moment on the aircraft (body
        frame, about the centre of gravity) averaged over the step"""
        dP = np.where(self.open & (self.water > 1e-6), self.driving_pressure(specific_force_z), 0.0)
        Q = self.A * np.sqrt(2 * dP / RHO / (1.0 / self.Cc ** 2 + XI_NZLS))
        mdot = np.minimum(RHO * Q, self.water / dt)
        Q = mdot / RHO
        Fmag = self.force_scale * RHO * Q ** 2 / (self.Cc * self.A)
        F = -Fmag * self.dir                          # the jet pushes the aircraft the other way
        M = np.cross(self.pos.T, F.T).T
        self.water = self.water - mdot * dt
        self.released += mdot * dt
        return mdot, F, M

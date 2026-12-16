'''
observer_full
    - full-state extended Kalman filter (the book's supplement "Full State
      Direct and Indirect Kalman Filter": estimating all states from all
      sensors works much better than the chapter 8 filters)
    - Beard & McLain, PUP, 2012

    state  x = [pn, pe, pd,  u, v, w,  phi, theta, psi,  bx, by, bz,  wn, we,  b_baro]
             position (NED), body velocity, Euler angles, gyro biases,
             horizontal wind, barometer bias (Pa)
    inputs u = [gyro_x, gyro_y, gyro_z, accel_x, accel_y, accel_z]

    model  p_dot     = R(Theta) v
           v_dot     = v x omega + a + R(Theta)^T [0, 0, g]     omega = gyro - bias
           Theta_dot = S(Theta) omega
           biases and wind constant (random walks)

    measurements
           barometer       -rho g h + b_baro     (same sign as the sensor model)
           airspeed        1/2 rho Va^2,  Va = |v - R^T w|
           sideslip        v_air = 0 (pseudo-measurement, the aircraft flies coordinated)
           GPS (5 Hz)      pn, pe, h, Vg, chi
           magnetometer    unit field vector in the body frame, R^T m_inertial
'''
import numpy as np
import parameters.simulation_parameters as SIM
import parameters.sensor_parameters as SENSOR
import parameters.aerosonde_parameters as MAV
from tools.rotations import euler_to_rotation
from tools.wrap import wrap
from message_types.msg_state import MsgState
from message_types.msg_sensors import MsgSensors
from estimators.filters import AlphaFilter, ExtendedKalmanFilterContinuousDiscrete


class Observer:
    def __init__(self, ts, initial_measurements: MsgSensors = MsgSensors()):
        self.Ts = ts
        N = 2
        # filters.py adds (Ts/N)^2 * (Q + G Qu G') per prediction step; the noise
        # densities below are per second, so scale them by N/Ts to get the
        # intended (Ts/N) * density per step
        k = N / ts
        self.ekf = ExtendedKalmanFilterContinuousDiscrete(
            f=self.f,
            Q=k * np.diag([
                0.01**2, 0.01**2, 0.01**2,                      # position
                0.05**2, 0.05**2, 0.05**2,                      # body velocity
                np.radians(0.01)**2, np.radians(0.01)**2, np.radians(0.01)**2,  # attitude
                np.radians(0.005)**2, np.radians(0.005)**2, np.radians(0.005)**2,  # gyro biases
                0.05**2, 0.05**2,                               # wind
                0.5**2,                                          # barometer bias
            ]),
            P0=np.diag([
                3**2, 3**2, 10**2,
                2**2, 2**2, 2**2,
                np.radians(5)**2, np.radians(5)**2, np.radians(20)**2,
                np.radians(6)**2, np.radians(6)**2, np.radians(6)**2,
                5**2, 5**2,
                200**2,
            ]),
            xhat0=np.array([[MAV.north0, MAV.east0, MAV.down0,
                             MAV.Va0, 0, 0,
                             MAV.phi0, MAV.theta0, MAV.psi0,
                             0, 0, 0,
                             0, 0,
                             0]]).T,
            Qu=k * np.diag([SENSOR.gyro_sigma**2] * 3 + [SENSOR.accel_sigma**2] * 3) * ts,
            Ts=ts,
            N=N,
        )
        self.R_analog = np.diag([SENSOR.abs_pres_sigma**2, (SENSOR.diff_pres_sigma + 3.0)**2, 0.02**2])
        self.R_gps = np.diag([SENSOR.gps_n_sigma**2 + 0.5**2, SENSOR.gps_e_sigma**2 + 0.5**2,
                              SENSOR.gps_h_sigma**2 + 1.0**2, SENSOR.gps_Vg_sigma**2 + 0.2**2,
                              SENSOR.gps_course_sigma**2 + np.radians(1)**2])
        self.R_mag = np.diag([np.radians(1.5)**2] * 3)
        decl, incl = SENSOR.mag_declination, SENSOR.mag_inclination
        self.m_inertial = np.array([[np.cos(incl) * np.cos(decl)], [np.cos(incl) * np.sin(decl)], [np.sin(incl)]])
        self.lpf_gyro_x = AlphaFilter(alpha=0.7, y0=initial_measurements.gyro_x)
        self.lpf_gyro_y = AlphaFilter(alpha=0.7, y0=initial_measurements.gyro_y)
        self.lpf_gyro_z = AlphaFilter(alpha=0.7, y0=initial_measurements.gyro_z)
        self.gps_old = None
        self.estimated_state = MsgState()

    # ------------------------------------------------------------------ update
    def update(self, measurement):
        u = np.array([[measurement.gyro_x, measurement.gyro_y, measurement.gyro_z,
                       measurement.accel_x, measurement.accel_y, measurement.accel_z]]).T
        self.ekf.propagate_model(u)
        self.ekf.xhat[8, 0] = wrap(self.ekf.xhat[8, 0], 0.)

        y_analog = np.array([[measurement.abs_pressure], [measurement.diff_pressure], [0.0]])
        self.ekf.measurement_update(y_analog, u, self.h_analog, self.R_analog)

        m_b = np.array([[measurement.mag_x], [measurement.mag_y], [measurement.mag_z]])
        if np.linalg.norm(m_b) > 0.1:
            self.ekf.measurement_update(m_b / np.linalg.norm(m_b), u, self.h_mag, self.R_mag)

        gps = (measurement.gps_n, measurement.gps_e, measurement.gps_h, measurement.gps_Vg, measurement.gps_course)
        if gps != self.gps_old:
            chi_hat = self.h_gps(self.ekf.xhat, u).item(4)
            y_gps = np.array([[measurement.gps_n], [measurement.gps_e], [measurement.gps_h],
                              [measurement.gps_Vg], [wrap(measurement.gps_course, chi_hat)]])
            self.ekf.measurement_update(y_gps, u, self.h_gps, self.R_gps)
            self.gps_old = gps

        xhat = self.ekf.xhat
        self.estimated_state = to_MsgState(xhat)
        self.estimated_state.p = self.lpf_gyro_x.update(measurement.gyro_x) - xhat.item(9)
        self.estimated_state.q = self.lpf_gyro_y.update(measurement.gyro_y) - xhat.item(10)
        self.estimated_state.r = self.lpf_gyro_z.update(measurement.gyro_z) - xhat.item(11)
        return self.estimated_state

    # ------------------------------------------------------------------ model
    def f(self, x, u):
        vel = x[3:6]
        phi, theta, psi = x.item(6), x.item(7), x.item(8)
        omega = u[0:3] - x[9:12]
        accel = u[3:6]
        R = euler_to_rotation(phi, theta, psi)
        pos_dot = R @ vel
        g_body = R.T @ np.array([[0.], [0.], [MAV.gravity]])
        vel_dot = np.cross(vel.flatten(), omega.flatten()).reshape(3, 1) + accel + g_body
        Theta_dot = S(phi, theta) @ omega
        return np.concatenate((pos_dot, vel_dot, Theta_dot, np.zeros((3, 1)), np.zeros((2, 1)), np.zeros((1, 1))))

    def _air_velocity(self, x):
        R = euler_to_rotation(x.item(6), x.item(7), x.item(8))
        wind_i = np.array([[x.item(12)], [x.item(13)], [0.]])
        return x[3:6] - R.T @ wind_i

    def h_analog(self, x, u):
        abs_pres = MAV.rho * MAV.gravity * x.item(2) + x.item(14)        # sensor: -rho g h + bias
        v_air = self._air_velocity(x)
        Va = max(np.linalg.norm(v_air), 1.0)
        diff_pres = 0.5 * MAV.rho * Va**2
        return np.array([[abs_pres], [diff_pres], [v_air.item(1) / Va]])

    def h_mag(self, x, u):
        R = euler_to_rotation(x.item(6), x.item(7), x.item(8))
        return R.T @ self.m_inertial

    def h_gps(self, x, u):
        R = euler_to_rotation(x.item(6), x.item(7), x.item(8))
        v_i = R @ x[3:6]
        return np.array([[x.item(0)], [x.item(1)], [-x.item(2)],
                         [np.hypot(v_i.item(0), v_i.item(1))], [np.arctan2(v_i.item(1), v_i.item(0))]])


def to_MsgState(x):
    state = MsgState()
    state.north, state.east, state.altitude = x.item(0), x.item(1), -x.item(2)
    state.phi, state.theta, state.psi = x.item(6), x.item(7), x.item(8)
    state.bx, state.by, state.bz = x.item(9), x.item(10), x.item(11)
    state.wn, state.we = x.item(12), x.item(13)
    R = euler_to_rotation(state.phi, state.theta, state.psi)
    vel = x[3:6]
    v_i = R @ vel
    v_air = vel - R.T @ np.array([[state.wn], [state.we], [0.]])
    state.Va = np.linalg.norm(v_air)
    state.alpha = np.arctan2(v_air.item(2), v_air.item(0))
    state.beta = np.arcsin(np.clip(v_air.item(1) / max(state.Va, 1e-3), -1, 1))
    state.Vg = np.linalg.norm(v_i)
    state.gamma = np.arcsin(np.clip(-v_i.item(2) / max(state.Vg, 1e-3), -1, 1))  # climb positive
    state.chi = np.arctan2(v_i.item(1), v_i.item(0))
    return state


def S(phi, theta):
    return np.array([[1, np.sin(phi) * np.tan(theta), np.cos(phi) * np.tan(theta)],
                     [0, np.cos(phi), -np.sin(phi)],
                     [0, np.sin(phi) / np.cos(theta), np.cos(phi) / np.cos(theta)]])

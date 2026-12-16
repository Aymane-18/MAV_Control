"""
mavDynamics 
    - this file implements the dynamic equations of motion for MAV
    - use unit quaternion for the attitude state
    
mavsim_python
    - Beard & McLain, PUP, 2012
    - Update history:  
        2/24/2020 - RWB
"""
import numpy as np
from message_types.msg_sensors import MsgSensors
import parameters.aerosonde_parameters as MAV
import parameters.sensor_parameters as SENSOR
import parameters.camera_parameters as CAM
from models.mav_dynamics_control import MavDynamics as MavDynamicsNoSensors
from tools.rotations import quaternion_to_rotation, quaternion_to_euler, euler_to_rotation

class MavDynamics(MavDynamicsNoSensors):
    def __init__(self, Ts):
        super().__init__(Ts)
        # initialize the sensors message
        self._sensors = MsgSensors()
        # random walk parameters for GPS
        self._gps_eta_n = 0.
        self._gps_eta_e = 0.
        self._gps_eta_h = 0.
        # timer so that gps only updates every ts_gps seconds
        self._t_gps = 999.  # large value ensures gps updates at initial time.
        # gimbal azimuth and elevation (states 13 and 14) start pointing down
        self._state[13, 0] = CAM.az0
        self._state[14, 0] = CAM.el0
        self._update_true_state()

    def update(self, delta, wind):
        # gimbal angles follow the commanded rates: azdot = az_gain*u_az, eldot = el_gain*u_el
        self._state[13, 0] = np.clip(self._state[13, 0] + self._ts_simulation * CAM.az_gain * delta.gimbal_az,
                                     -CAM.az_limit, CAM.az_limit)
        self._state[14, 0] = np.clip(self._state[14, 0] + self._ts_simulation * CAM.el_gain * delta.gimbal_el,
                                     -CAM.el_limit, CAM.el_limit)
        super().update(delta, wind)

    def sensors(self):
        "Return value of sensors on MAV: gyros, accels, absolute_pressure, dynamic_pressure, GPS"
       
        # simulate rate gyros(units are rad / sec)
        self._sensors.gyro_x = 0
        self._sensors.gyro_y = 0
        self._sensors.gyro_z = 0

        # simulate accelerometers(units of g)
        self._sensors.accel_x = 0
        self._sensors.accel_y = 0
        self._sensors.accel_z = 0

        # simulate magnetometers
        # magnetic field in provo has magnetic declination of 12.5 degrees
        # and magnetic inclination of 66 degrees
        self._sensors.mag_x = 0
        self._sensors.mag_y = 0
        self._sensors.mag_z = 0

        # simulate pressure sensors
        self._sensors.abs_pressure = 0
        self._sensors.diff_pressure = 0
        
        # simulate GPS sensor
        if self._t_gps >= SENSOR.ts_gps:
            self._gps_eta_n = 0
            self._gps_eta_e = 0
            self._gps_eta_h = 0
            self._sensors.gps_n = 0
            self._sensors.gps_e = 0
            self._sensors.gps_h = 0
            self._sensors.gps_Vg = 0
            self._sensors.gps_course = 0
            self._t_gps = 0.
        else:
            self._t_gps += self._ts_simulation
        return self._sensors

    def external_set_state(self, new_state):
        self._state = new_state

    def _update_true_state(self):
        # update the class structure for the true state:
        #   [pn, pe, h, Va, alpha, beta, phi, theta, chi, p, q, r, Vg, wn, we, psi, gyro_bx, gyro_by, gyro_bz]
        phi, theta, psi = quaternion_to_euler(self._state[6:10])
        pdot = quaternion_to_rotation(self._state[6:10]) @ self._state[3:6]
        self.true_state.north = self._state.item(0)
        self.true_state.east = self._state.item(1)
        self.true_state.altitude = -self._state.item(2)
        self.true_state.Va = self._Va
        self.true_state.alpha = self._alpha
        self.true_state.beta = self._beta
        self.true_state.phi = phi
        self.true_state.theta = theta
        self.true_state.psi = psi
        self.true_state.Vg = np.linalg.norm(pdot)
        self.true_state.gamma = np.arcsin(-pdot.item(2) / self.true_state.Vg)  # climb positive
        self.true_state.chi = np.arctan2(pdot.item(1), pdot.item(0))
        self.true_state.p = self._state.item(10)
        self.true_state.q = self._state.item(11)
        self.true_state.r = self._state.item(12)
        self.true_state.wn = self._wind.item(0)
        self.true_state.we = self._wind.item(1)
        self.true_state.bx = SENSOR.gyro_x_bias
        self.true_state.by = SENSOR.gyro_y_bias
        self.true_state.bz = SENSOR.gyro_z_bias
        self.true_state.camera_az = self._state.item(13)
        self.true_state.camera_el = self._state.item(14)
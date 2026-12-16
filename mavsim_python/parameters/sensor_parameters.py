import numpy as np

#-------- Accelerometer --------
accel_sigma = 0.0025*9.81  # standard deviation of accelerometers in m/s^2

#-------- Rate Gyro --------
gyro_x_bias = np.radians(0.5*np.random.uniform(-1, 1))  # bias on x_gyro (calibrated: up to 0.5 deg/s)
gyro_y_bias = np.radians(0.5*np.random.uniform(-1, 1))  # bias on y_gyro (calibrated: up to 0.5 deg/s)
gyro_z_bias = np.radians(0.5*np.random.uniform(-1, 1))  # bias on z_gyro (calibrated: up to 0.5 deg/s)
gyro_sigma = np.radians(0.13)  # standard deviation of gyros in rad/sec

#-------- Pressure Sensor(Altitude) --------
abs_pres_sigma = 0.01*1000  # standard deviation in Pascals
abs_pres_bias = 0.125*1000
#-------- Pressure Sensor (Airspeed) --------
diff_pres_sigma = 0.002*1000  # standard deviation in Pascals
diff_pres_bias = 0.020*1000

#-------- Magnetometer --------
mag_beta = np.radians(1.0)      # heading bias of the magnetometer
mag_sigma = np.radians(0.03)    # noise on each axis of the unit field vector
mag_declination = np.radians(12.5)   # Provo, Utah
mag_inclination = np.radians(66.0)

# #-------- GPS --------
# ts_gps = 1.0
# gps_k = 1. / 1100.  # 1 / s
# gps_n_sigma = 0.21
# gps_e_sigma = 0.21
# gps_h_sigma = 0.40
# gps_Vg_sigma = 0.05
# gps_course_sigma = gps_Vg_sigma / 10

#-------- 2017 GPS --------
ts_gps = 0.2
gps_k = 1. / 1100.  # 1 / s
gps_n_sigma = 0.01
gps_e_sigma = 0.01
gps_h_sigma = 0.03
gps_Vg_sigma = 0.005
gps_course_sigma = gps_Vg_sigma / 20

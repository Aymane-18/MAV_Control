"""
cooperative_geolocation
    - one shared Kalman filter for the target, fed by the cameras of all
      aircraft (chapter 16)
    - state x = [pn, pe, vn, ve]; constant-velocity model whose process
      noise allows the target to turn at intersections
    - each sighting is turned into a ground position by intersecting the
      pixel's line of sight with flat ground; its noise grows with range
      and with how shallow the line of sight is
"""
import numpy as np


class CooperativeGeolocation:
    def __init__(self, q_accel=2.0, lost_after=8.0):
        self.x = None
        self.P = None
        self.q_accel = q_accel        # target acceleration noise (m/s^2)
        self.lost_after = lost_after  # seconds without a sighting before the target is "lost"
        self.t_last_seen = -np.inf
        self.n_sightings = 0

    @property
    def initialized(self):
        return self.x is not None

    def predict(self, dt):
        if self.x is None:
            return
        F = np.eye(4); F[0, 2] = F[1, 3] = dt
        G = np.array([[dt**2 / 2, 0], [0, dt**2 / 2], [dt, 0], [0, dt]])
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + self.q_accel**2 * G @ G.T

    def update(self, ground_point, slant_range, depression, f_pixels, sigma_pixel, t):
        """ground_point: NED 3x1 from SearchCamera.ground_point"""
        # angular noise of one pixel, stretched on the ground by 1/sin(depression)
        sigma = 0.5 + slant_range * (sigma_pixel / f_pixels) / max(np.sin(depression), 0.1)
        z = ground_point[0:2, :]
        if self.x is None:
            self.x = np.vstack((z, np.zeros((2, 1))))
            self.P = np.diag([sigma**2, sigma**2, 15.**2, 15.**2])
        else:
            H = np.hstack((np.eye(2), np.zeros((2, 2))))
            R = sigma**2 * np.eye(2)
            S = H @ self.P @ H.T + R
            K = self.P @ H.T @ np.linalg.inv(S)
            self.x = self.x + K @ (z - H @ self.x)
            self.P = (np.eye(4) - K @ H) @ self.P
        self.t_last_seen = t
        self.n_sightings += 1

    def lost(self, t):
        return self.x is None or t - self.t_last_seen > self.lost_after

    def position(self):
        return np.array([[self.x.item(0)], [self.x.item(1)], [0.0]])

    def velocity(self):
        return np.array([[self.x.item(2)], [self.x.item(3)], [0.0]])

    def sigma_position(self):
        return float(np.sqrt(max(self.P[0, 0], self.P[1, 1])))

"""
search_camera
    - wide field-of-view gimballed camera for chapter 16
    - the target is seen only if it is inside the image, closer than the
      maximum detection range, and not hidden behind a building
    - same frame conventions as models/camera.py: body->inertial from the
      Euler angles, gimbal->body = euler_to_rotation(0, el, az), and the
      camera axes (x right, y down, z along the line of sight)
"""
import numpy as np
from tools.rotations import euler_to_rotation

R_GIMBAL_TO_CAMERA = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]])


class SearchCamera:
    def __init__(self, fov_deg=50., pix=640, sigma_pixel=1.5, max_range=1400., rng=None):
        self.fov = np.radians(fov_deg)
        self.pix = pix
        self.f = (pix / 2) / np.tan(self.fov / 2)   # focal length in pixels
        self.sigma_pixel = sigma_pixel
        self.max_range = max_range
        self.rng = rng if rng is not None else np.random.default_rng()

    @staticmethod
    def rotation(state):
        # camera -> inertial
        R_b_i = euler_to_rotation(state.phi, state.theta, state.psi)
        R_g_b = euler_to_rotation(0, state.camera_el, state.camera_az)
        return R_b_i @ R_g_b @ R_GIMBAL_TO_CAMERA.T

    def observe(self, state, target_position, city):
        """returns (visible, pixel_x, pixel_y)"""
        p_mav = np.array([[state.north], [state.east], [-state.altitude]])
        los_i = target_position - p_mav
        rng_ = np.linalg.norm(los_i)
        los_c = self.rotation(state).T @ los_i
        if los_c.item(2) <= 0 or rng_ > self.max_range:
            return False, np.nan, np.nan
        px = self.f * los_c.item(0) / los_c.item(2)
        py = self.f * los_c.item(1) / los_c.item(2)
        if abs(px) > self.pix / 2 or abs(py) > self.pix / 2:
            return False, px, py
        # line of sight hidden by a building? (target taken 1.5 m above the road)
        tgt = target_position.flatten() + np.array([0, 0, -1.5])
        if city.segment_hits(p_mav.flatten(), tgt):
            return False, px, py
        return (True,
                px + self.rng.normal(0, self.sigma_pixel),
                py + self.rng.normal(0, self.sigma_pixel))

    def ground_point(self, state, px, py):
        """intersect the line of sight through pixel (px, py) with flat ground;
        returns (point NED 3x1, range) or (None, None) if it points above the horizon"""
        ell_c = np.array([[px], [py], [self.f]])
        ell_i = self.rotation(state) @ (ell_c / np.linalg.norm(ell_c))
        if ell_i.item(2) <= 1e-3:
            return None, None
        L = state.altitude / ell_i.item(2)
        p_mav = np.array([[state.north], [state.east], [-state.altitude]])
        return p_mav + L * ell_i, L

    def footprint(self, state):
        """ground points (N x 2, north-east) of the four image corners; corners above
        the horizon are cut off at 2.5 km"""
        h = self.pix / 2
        pts = []
        R = self.rotation(state)
        p = np.array([state.north, state.east])
        for cx, cy in ((h, h), (h, -h), (-h, -h), (-h, h)):
            ell = R @ np.array([[cx], [cy], [self.f]])
            ell = ell / np.linalg.norm(ell)
            if ell.item(2) > 0.05:
                d = state.altitude / ell.item(2)
                d = min(d, 2500.)
            else:
                d = 2500.
            pts.append(p + d * ell[0:2, 0])
        return np.array(pts)

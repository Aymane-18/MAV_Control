"""
dubins_airplane
    - 3D Dubins paths for a fixed-wing aircraft with a bounded flight-path angle
      (the "Dubins airplane" supplement to chapter 12; Owen, Beard & McLain 2014)

    The horizontal path is the ordinary Dubins path (turn - straight - turn).
    The altitude changes at a constant flight-path angle gamma along the whole
    path, so the altitude is a linear function of the horizontal distance flown.

    Three altitude cases:
      low     |dh| <= L tan(gamma_max): climb/descend along the 2D path at
              gamma = atan(dh / L)
      medium,
      high    the 2D path is too short to change altitude at gamma_max: add
              whole helical turns on the start circle (a climbing or descending
              spiral) until it is long enough. The flight-path angle is then
              reduced slightly so the path ends exactly at the goal altitude
              (the paper instead enlarges the turn radius; adding turns keeps
              every turn at the minimum radius the planner checked)
"""
import numpy as np
from planners.dubins_parameters import DubinsParameters, mod


class DubinsAirplane:
    def __init__(self, gamma_max=np.radians(8.0)):
        self.gamma_max = gamma_max
        self.dubins = DubinsParameters()
        self.length = np.inf       # 3D length of the path
        self.length_2d = np.inf    # horizontal length (with helix turns)
        self.gamma = 0.0           # flight-path angle, climb positive
        self.num_turns = 0         # extra full turns on the start circle
        self.case = 'low'

    def update(self, ps, chis, pe, chie, R):
        """ps, pe: NED positions (3x1); chis, chie: courses; R: turn radius"""
        self.p_s, self.p_e = ps.reshape(3, 1).astype(float), pe.reshape(3, 1).astype(float)
        self.chi_s, self.chi_e, self.radius = chis, chie, R
        # horizontal Dubins path between the two poses, at the start altitude
        flat_e = self.p_e.copy()
        flat_e[2, 0] = self.p_s[2, 0]
        with np.errstate(all='ignore'):
            self.dubins.update(self.p_s, chis, flat_e, chie, R)
        d = self.dubins
        L = d.length
        if not np.isfinite(L):
            self.length = self.length_2d = np.inf
            return
        # arc angles of the two turns
        self.arc_s = _arc(self.p_s, d.r1, d.center_s, d.dir_s)
        self.arc_e = _arc(d.r2, flat_e, d.center_e, d.dir_e)
        self.line_length = np.linalg.norm(d.r2[0:2] - d.r1[0:2])
        dh = -(self.p_e.item(2) - self.p_s.item(2))       # altitude change, climb positive
        tan_max = np.tan(self.gamma_max)
        if abs(dh) <= L * tan_max:
            self.case, self.num_turns = 'low', 0
        else:
            need = abs(dh) / tan_max - L                   # extra horizontal distance needed
            self.num_turns = int(np.ceil(need / (2 * np.pi * R)))
            self.case = 'medium' if self.num_turns == 1 else 'high'
        self.length_2d = L + 2 * np.pi * R * self.num_turns
        self.gamma = np.arctan2(dh, self.length_2d)
        self.length = self.length_2d / np.cos(self.gamma)
        # switching points with their altitudes
        h_s = -self.p_s.item(2)
        s1 = R * (self.arc_s + 2 * np.pi * self.num_turns)     # end of start helix
        s2 = s1 + self.line_length                             # end of straight line
        self.s1, self.s2 = s1, s2
        self.r1 = d.r1.copy(); self.r1[2, 0] = -(h_s + s1 * np.tan(self.gamma))
        self.r2 = d.r2.copy(); self.r2[2, 0] = -(h_s + s2 * np.tan(self.gamma))
        self.r3 = self.p_e.copy()
        q = d.r2[0:2] - d.r1[0:2]
        q_h = q / max(np.linalg.norm(q), 1e-9) if np.linalg.norm(q) > 1e-6 else d.n1[0:2]
        self.q1 = np.vstack((q_h * np.cos(self.gamma), [[-np.sin(self.gamma)]]))  # 3D line direction
        self.n1 = np.vstack((d.n1[0:2], [[0.]]))
        self.n3 = np.vstack((d.n3[0:2], [[0.]]))
        self.center_s, self.dir_s = d.center_s.copy(), d.dir_s
        self.center_e, self.dir_e = d.center_e.copy(), d.dir_e

    def altitude_at(self, s):
        """desired altitude after flying a horizontal distance s along the path"""
        s = min(max(s, 0.0), self.length_2d)
        return -self.p_s.item(2) + s * np.tan(self.gamma)

    def compute_points(self, step=2.0):
        """points (N x 3, NED) along the 3D path, about `step` meters apart"""
        R, pts = self.radius, []
        h_s = -self.p_s.item(2)
        # start helix (including the extra full turns)
        th0 = np.arctan2(self.p_s.item(1) - self.center_s.item(1), self.p_s.item(0) - self.center_s.item(0))
        total = self.arc_s + 2 * np.pi * self.num_turns
        for a in np.linspace(0, total, max(2, int(R * total / step))):
            th = th0 + self.dir_s * a
            pts.append([self.center_s.item(0) + R * np.cos(th), self.center_s.item(1) + R * np.sin(th),
                        -(h_s + R * a * np.tan(self.gamma))])
        # straight line
        for sig in np.linspace(0, 1, max(2, int(self.line_length / step))):
            p = (1 - sig) * self.r1 + sig * self.r2
            pts.append([p.item(0), p.item(1), p.item(2)])
        # end turn
        th0 = np.arctan2(self.r2.item(1) - self.center_e.item(1), self.r2.item(0) - self.center_e.item(0))
        for a in np.linspace(0, self.arc_e, max(2, int(R * self.arc_e / step))):
            th = th0 + self.dir_e * a
            pts.append([self.center_e.item(0) + R * np.cos(th), self.center_e.item(1) + R * np.sin(th),
                        -(h_s + (self.s2 + R * a) * np.tan(self.gamma))])
        return np.array(pts)


def _arc(p_from, p_to, center, direction):
    """angle turned going from p_from to p_to around center (direction 1 = CW, -1 = CCW)"""
    a0 = np.arctan2(p_from.item(1) - center.item(1), p_from.item(0) - center.item(0))
    a1 = np.arctan2(p_to.item(1) - center.item(1), p_to.item(0) - center.item(0))
    return mod(direction * (a1 - a0))

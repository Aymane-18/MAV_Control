"""
mavsim_python: drawing tools
    - Beard & McLain, PUP, 2012
    - Update history:
        4/15/2019 - RWB
        3/30/2022 - RWB
        4/1/2022 - RWB
"""

import numpy as np
from message_types.msg_path import MsgPath


class PathManager:
    def __init__(self):
        # message sent to path follower
        self.path = MsgPath()
        self.manager_requests_waypoints = True

    def update(self, target_position, target_velocity=None):
        self.path.type = 'orbit'
        self.path.airspeed = 25
        self.path.orbit_center = np.array([[target_position.item(0)],
                                           [target_position.item(1)],
                                           [-200.]])
        # moving the orbit with the target lets the follower hold the radius
        self.path.orbit_velocity = np.zeros((3, 1)) if target_velocity is None \
            else np.array([[target_velocity.item(0)], [target_velocity.item(1)], [0.]])
        # circling a moving target, the speed relative to it reaches
        # Va + |v_target| on the side flying against it; a circle tighter than
        # (Va + |v_target|)^2 / (g tan(phi)) needs more bank than the autopilot
        # allows (30 deg; 25 deg used here to leave margin)
        v_t = 0. if target_velocity is None else np.hypot(target_velocity.item(0), target_velocity.item(1))
        R_flyable = (self.path.airspeed + v_t)**2 / (9.81 * np.tan(np.radians(25)))
        self.path.orbit_radius = max(150., R_flyable)
        self.path.orbit_direction = 'CW'
        self.path.plot_updated = False  # the orbit moves with the target: redraw it
        return self.path

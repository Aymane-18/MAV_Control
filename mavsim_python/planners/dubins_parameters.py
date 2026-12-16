import numpy as np

class DubinsParameters:
    '''
    Class that contains parameters for a Dubin's car path
    '''
    def __init__(self):
        self.p_s = np.zeros((3,1))
        self.chi_s = 0.0
        self.p_e = np.zeros((3,1))
        self.chi_e = 0.0
        self.radius = 0.0
        self.center_s = np.zeros((3,1))
        self.dir_s = 1
        self.center_e = np.zeros((3,1))
        self.dir_e = 1
        self.length = 0.0
        self.r1 = np.zeros((3,1))
        self.n1 = np.zeros((3,1))
        self.r2 = np.zeros((3,1))
        self.r3 = np.zeros((3,1))
        self.n3 = np.zeros((3,1))

    def update(self, 
               ps: np.ndarray, # (3x1) 
               chis: float, 
               pe: np.ndarray, # (3x1)
               chie: float, 
               R: float):
         self.p_s = ps
         self.chi_s = chis
         self.p_e = pe
         self.chi_e = chie
         self.radius = R
         self.compute_parameters()

    def compute_parameters(self):
        ps = self.p_s
        pe = self.p_e
        chis = self.chi_s
        chie = self.chi_e
        R = self.radius
        ell = np.linalg.norm(pe[0:2] - ps[0:2])
        e1 = np.array([[1.], [0.], [0.]])

        if ell < 2 * R:
            print('Error in Dubins Parameters: Distance between nodes must be larger than 2R.')
            self.length = np.inf
            return

        # circle centers: right (r) and left (l) at the start (s) and end (e)
        crs = ps + R * rotz(np.pi/2) @ np.array([[np.cos(chis)], [np.sin(chis)], [0]])
        cls = ps + R * rotz(-np.pi/2) @ np.array([[np.cos(chis)], [np.sin(chis)], [0]])
        cre = pe + R * rotz(np.pi/2) @ np.array([[np.cos(chie)], [np.sin(chie)], [0]])
        cle = pe + R * rotz(-np.pi/2) @ np.array([[np.cos(chie)], [np.sin(chie)], [0]])

        # Case 1: RSR
        theta = angle(cre - crs)
        L1 = np.linalg.norm(crs[0:2] - cre[0:2]) \
            + R * mod(2*np.pi + mod(theta - np.pi/2) - mod(chis - np.pi/2)) \
            + R * mod(2*np.pi + mod(chie - np.pi/2) - mod(theta - np.pi/2))

        # Case 2: RSL
        ell = np.linalg.norm(cle[0:2] - crs[0:2])
        if ell < 2 * R:
            L2 = np.inf
        else:
            theta = angle(cle - crs)
            theta2 = theta - np.pi/2 + np.arcsin(2*R/ell)
            L2 = np.sqrt(ell**2 - 4*R**2) \
                + R * mod(2*np.pi + mod(theta2) - mod(chis - np.pi/2)) \
                + R * mod(2*np.pi + mod(theta2 + np.pi) - mod(chie + np.pi/2))

        # Case 3: LSR
        ell = np.linalg.norm(cre[0:2] - cls[0:2])
        if ell < 2 * R:
            L3 = np.inf
        else:
            theta = angle(cre - cls)
            theta2 = np.arccos(2*R/ell)
            L3 = np.sqrt(ell**2 - 4*R**2) \
                + R * mod(2*np.pi + mod(chis + np.pi/2) - mod(theta + theta2)) \
                + R * mod(2*np.pi + mod(chie - np.pi/2) - mod(theta + theta2 - np.pi))

        # Case 4: LSL
        theta = angle(cle - cls)
        L4 = np.linalg.norm(cls[0:2] - cle[0:2]) \
            + R * mod(2*np.pi + mod(chis + np.pi/2) - mod(theta + np.pi/2)) \
            + R * mod(2*np.pi + mod(theta + np.pi/2) - mod(chie + np.pi/2))

        # pick the shortest path and compute its switching surfaces
        Ls = [L1, L2, L3, L4]
        idx = int(np.argmin(Ls))
        self.length = Ls[idx]
        if idx == 0:  # RSR
            self.center_s, self.dir_s = crs, 1
            self.center_e, self.dir_e = cre, 1
            q1 = (cre - crs) / np.linalg.norm(cre - crs)
            self.r1 = crs + R * rotz(-np.pi/2) @ q1
            self.r2 = cre + R * rotz(-np.pi/2) @ q1
        elif idx == 1:  # RSL
            self.center_s, self.dir_s = crs, 1
            self.center_e, self.dir_e = cle, -1
            ell = np.linalg.norm(cle[0:2] - crs[0:2])
            theta2 = angle(cle - crs) - np.pi/2 + np.arcsin(2*R/ell)
            q1 = rotz(theta2 + np.pi/2) @ e1
            self.r1 = crs + R * rotz(theta2) @ e1
            self.r2 = cle + R * rotz(theta2 + np.pi) @ e1
        elif idx == 2:  # LSR
            self.center_s, self.dir_s = cls, -1
            self.center_e, self.dir_e = cre, 1
            ell = np.linalg.norm(cre[0:2] - cls[0:2])
            theta = angle(cre - cls)
            theta2 = np.arccos(2*R/ell)
            q1 = rotz(theta + theta2 - np.pi/2) @ e1
            self.r1 = cls + R * rotz(theta + theta2) @ e1
            self.r2 = cre + R * rotz(theta + theta2 - np.pi) @ e1
        else:  # LSL
            self.center_s, self.dir_s = cls, -1
            self.center_e, self.dir_e = cle, -1
            q1 = (cle - cls) / np.linalg.norm(cle - cls)
            self.r1 = cls + R * rotz(np.pi/2) @ q1
            self.r2 = cle + R * rotz(np.pi/2) @ q1
        self.n1 = q1
        self.r3 = pe
        self.n3 = rotz(chie) @ e1

    def compute_points(self):
        Del = 0.1  # distance between point

        # points along start circle
        th1 = np.arctan2(self.p_s.item(1) - self.center_s.item(1),
                         self.p_s.item(0) - self.center_s.item(0))
        th1 = mod(th1)
        th2 = np.arctan2(self.r1.item(1) - self.center_s.item(1),
                         self.r1.item(0) - self.center_s.item(0))
        th2 = mod(th2)
        th = th1
        theta_list = [th]
        if self.dir_s > 0:
            if th1 >= th2:
                while th < th2 + 2*np.pi - Del:
                    th += Del
                    theta_list.append(th)
            else:
                while th < th2 - Del:
                    th += Del
                    theta_list.append(th)
        else:
            if th1 <= th2:
                while th > th2 - 2*np.pi + Del:
                    th -= Del
                    theta_list.append(th)
            else:
                while th > th2 + Del:
                    th -= Del
                    theta_list.append(th)

        points = np.array([[self.center_s.item(0) + self.radius * np.cos(theta_list[0]),
                            self.center_s.item(1) + self.radius * np.sin(theta_list[0]),
                            self.center_s.item(2)]])
        for angle in theta_list:
            new_point = np.array([[self.center_s.item(0) + self.radius * np.cos(angle),
                                   self.center_s.item(1) + self.radius * np.sin(angle),
                                   self.center_s.item(2)]])
            points = np.concatenate((points, new_point), axis=0)

        # points along straight line
        sig = 0
        while sig <= 1:
            new_point = np.array([[(1 - sig) * self.r1.item(0) + sig * self.r2.item(0),
                                   (1 - sig) * self.r1.item(1) + sig * self.r2.item(1),
                                   (1 - sig) * self.r1.item(2) + sig * self.r2.item(2)]])
            points = np.concatenate((points, new_point), axis=0)
            sig += Del

        # points along end circle
        th2 = np.arctan2(self.p_e.item(1) - self.center_e.item(1),
                         self.p_e.item(0) - self.center_e.item(0))
        th2 = mod(th2)
        th1 = np.arctan2(self.r2.item(1) - self.center_e.item(1),
                         self.r2.item(0) - self.center_e.item(0))
        th1 = mod(th1)
        th = th1
        theta_list = [th]
        if self.dir_e > 0:
            if th1 >= th2:
                while th < th2 + 2*np.pi - Del:
                    th += Del
                    theta_list.append(th)
            else:
                while th < th2 - Del:
                    th += Del
                    theta_list.append(th)
        else:
            if th1 <= th2:
                while th > th2 - 2*np.pi + Del:
                    th -= Del
                    theta_list.append(th)
            else:
                while th > th2 + Del:
                    th -= Del
                    theta_list.append(th)
        for angle in theta_list:
            new_point = np.array([[self.center_e.item(0) + self.radius * np.cos(angle),
                                   self.center_e.item(1) + self.radius * np.sin(angle),
                                   self.center_e.item(2)]])
            points = np.concatenate((points, new_point), axis=0)
        return points

def angle(v: np.ndarray):
    '''
    heading angle of the north-east part of v
    '''
    return np.arctan2(v.item(1), v.item(0))

def rotz(theta: float):
    '''
    returns rotation matrix for right handed passive rotation about z-axis
    '''
    return np.array([[np.cos(theta), -np.sin(theta), 0],
                     [np.sin(theta), np.cos(theta), 0],
                     [0, 0, 1]])

def mod(x: float):
    '''
    wrap x to be between 0 and 2*pi
    '''
    while x < 0:
        x += 2*np.pi
    while x > 2*np.pi:
        x -= 2*np.pi
    return x
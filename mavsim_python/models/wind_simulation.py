"""
Class to determine wind velocity at any given moment,
calculates a steady wind speed and uses a stochastic
process to represent wind gusts. (Follows section 4.4 in uav book)
"""
from tools.transfer_function import TransferFunction
import numpy as np


class WindSimulation:
    def __init__(self, Ts, gust_flag=True, steady_state=np.array([[0., 0., 0.]]).T):
        self._steady_state = steady_state
        self._Ts = Ts
        self._gust_flag = gust_flag

        # Dryden model parameters for 50m, light turbulence
        Lu = Lv = 200.0
        Lw = 50.0
        sigma_u = sigma_v = 1.06
        sigma_w = 0.7
        Va = 25.0  # Nominal airspeed (same as Va_trim)

        # Transfer functions from white noise to gust (Dryden model)
        self.u_w = TransferFunction(
            num=np.array([[sigma_u * np.sqrt(2 * Va / Lu)]]),
            den=np.array([[1.0, Va / Lu]]),
            Ts=Ts
        )

        self.v_w = TransferFunction(
            num=np.array([[sigma_v * np.sqrt(3 * Va / Lv), sigma_v * np.sqrt(3 * Va / Lv) * Va / (np.sqrt(3) * Lv)]]),
            den=np.array([[1.0, 2 * Va / Lv, (Va / Lv)**2]]),
            Ts=Ts
        )

        self.w_w = TransferFunction(
            num=np.array([[sigma_w * np.sqrt(3 * Va / Lw), sigma_w * np.sqrt(3 * Va / Lw) * Va / (np.sqrt(3) * Lw)]]),
            den=np.array([[1.0, 2 * Va / Lw, (Va / Lw)**2]]),
            Ts=Ts
        )

    def update(self):
        # returns a six vector.
        #   The first three elements are the steady state wind in the inertial frame
        #   The second three elements are the gust in the body frame
        if not self._gust_flag:
            return np.concatenate((self._steady_state, np.zeros((3, 1))))
        # continuous-time unit white noise sampled every Ts has variance 1/Ts;
        # without this scaling the gusts come out about 10x too weak
        scale = 1.0 / np.sqrt(self._Ts)
        gust = np.array([[self.u_w.update(scale * np.random.randn())],
                         [self.v_w.update(scale * np.random.randn())],
                         [self.w_w.update(scale * np.random.randn())]])
        return np.concatenate(( self._steady_state, gust ))

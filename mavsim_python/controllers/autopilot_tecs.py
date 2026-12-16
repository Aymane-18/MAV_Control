"""
autopilot block for mavsim_python - Total Energy Control System
    - Beard & McLain, PUP, 2012
    - Last Update:
        2/14/2020 - RWB
"""
import numpy as np
import parameters.control_parameters as AP
import parameters.aerosonde_parameters as MAV
from tools.transfer_function import TransferFunction
from tools.wrap import wrap
from controllers.pi_control import PIControl
from controllers.pd_control_with_rate import PDControlWithRate
from message_types.msg_state import MsgState
from message_types.msg_delta import MsgDelta


class Autopilot:
    def __init__(self, ts_control):
        # instantiate lateral controllers
        self.roll_from_aileron = PDControlWithRate(
                        kp=AP.roll_kp,
                        kd=AP.roll_kd,
                        limit=np.radians(45))
        self.course_from_roll = PIControl(
                        kp=AP.course_kp,
                        ki=AP.course_ki,
                        Ts=ts_control,
                        limit=np.radians(30))
        self.yaw_damper = TransferFunction(
                        num=np.array([[AP.yaw_damper_kr, 0]]),
                        den=np.array([[1, AP.yaw_damper_p_wo]]),
                        Ts=ts_control)

        # instantiate TECS controllers
        self.pitch_from_elevator = PDControlWithRate(
                        kp=AP.pitch_kp,
                        kd=AP.pitch_kd,
                        limit=np.radians(45))
        # Energies are divided by m*g, so they are in meters:
        #   potential  h,   kinetic  Va^2 / (2 g)
        # total energy error   E = (h_c - h) + (Va_c^2 - Va^2) / (2 g)  -> throttle
        # energy balance error B = (h_c - h) - (Va_c^2 - Va^2) / (2 g)  -> pitch
        self.E_kp = 0.02      # throttle per meter of total energy error
        self.E_ki = 0.008
        self.L_kp = 0.012     # pitch (rad) per meter of balance error
        self.L_ki = 0.004
        self.h_error_max = 15.0          # meters: altitude error used is limited to this
        self.theta_c_max = np.radians(25)
        self.delta_t_trim = 0.6
        self.E_integrator = 0.0
        self.L_integrator = 0.0
        self.Ts = ts_control
        self.commanded_state = MsgState()

    def update(self, cmd, state):
        # ---- lateral autopilot (same as the successive-loop autopilot)
        chi_c = wrap(cmd.course_command, state.chi)
        phi_c = self.saturate(cmd.phi_feedforward + self.course_from_roll.update(chi_c, state.chi),
                              -np.radians(30), np.radians(30))
        delta_a = self.roll_from_aileron.update(phi_c, state.phi, state.p)
        delta_r = self.yaw_damper.update(state.r)

        # ---- longitudinal: total energy control
        g = MAV.gravity
        h_error = self.saturate(cmd.altitude_command - state.altitude, -self.h_error_max, self.h_error_max)
        k_error = (cmd.airspeed_command**2 - state.Va**2) / (2 * g)
        E_error = h_error + k_error
        B_error = h_error - k_error

        delta_t_unsat = self.delta_t_trim + self.E_kp * E_error + self.E_ki * self.E_integrator
        delta_t = self.saturate(delta_t_unsat, 0.0, 1.0)
        if delta_t == delta_t_unsat:                  # anti-windup: integrate only when not saturated
            self.E_integrator += self.Ts * E_error

        theta_c_unsat = self.L_kp * B_error + self.L_ki * self.L_integrator
        theta_c = self.saturate(theta_c_unsat, -self.theta_c_max, self.theta_c_max)
        if theta_c == theta_c_unsat:
            self.L_integrator += self.Ts * B_error
        delta_e = self.pitch_from_elevator.update(theta_c, state.theta, state.q)

        delta = MsgDelta(elevator=delta_e, aileron=delta_a, rudder=delta_r, throttle=delta_t)
        self.commanded_state.altitude = cmd.altitude_command
        self.commanded_state.Va = cmd.airspeed_command
        self.commanded_state.phi = phi_c
        self.commanded_state.theta = theta_c
        self.commanded_state.chi = chi_c
        return delta, self.commanded_state

    def saturate(self, input, low_limit, up_limit):
        if input <= low_limit:
            output = low_limit
        elif input >= up_limit:
            output = up_limit
        else:
            output = input
        return output

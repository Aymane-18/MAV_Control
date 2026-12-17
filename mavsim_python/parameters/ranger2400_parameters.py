"""
ranger2400_parameters
    - chapter 19: the aircraft of the IDF_DS SpeedyBee flights, a Volantex
      Ranger 2400. Every value says where it comes from:
        paper     - Garcia Gascon et al., Scientific Data 13:364 (2026), Methods
        geometry  - estimated here from the published geometry (not measured)
        assumed   - a typical value for this kind of aircraft, not identified
      The aerodynamic and propulsion coefficients are identified from the
      development laps (flight_data/identification.py) and stored in
      ranger2400_identified.json; nothing here is tuned to the evaluation laps.
"""
import json
import os
import numpy as np

gravity = 9.81
rho = 1.17            # geometry: ~270 m above sea level (GPS), ~21 C (barometer board): 98.1 kPa / (287 * 294 K)

# ---- mass and geometry (paper)
mass = 1.590 + 0.590  # paper: SpeedyBee configuration without battery + "4S 10000 mAh: 590 g"
b = 2.40              # paper: wingspan
S_wing = 0.435        # paper: "approximate wing area 42-45 dm^2" (middle)
c = 0.19              # paper: "estimated mean chord 180-200 mm" (middle)
AR = b ** 2 / S_wing  # 13.2

# ---- inertia (geometry): wing 0.45 kg spread over the span, 1.5 kg of fuselage,
# battery and electronics near the centre line, 0.15 kg of tail 0.75 m aft.
# Uncertain by perhaps +-40 %. Flight data identify moment coefficient / inertia
# ratios, so an error here is absorbed by the identified moment coefficients.
Jx = 0.25
Jy = 0.20
Jz = 0.43
Jxz = 0.01

# ---- lift and drag shape (assumed): Clark Y-like airfoil, finite wing
e = 0.80              # assumed Oswald efficiency
M = 50.0              # assumed stall blending sharpness (as the book's Aerosonde)
alpha0 = 0.22         # assumed stall angle (rad), about 12.6 deg

# ---- inputs as logged (INAV servo PWM in us, motor command 0-1, battery volts)
# normalised surface commands: (PWM - 1500) / 500. The relation to surface
# angle is not published, so the control derivatives are per normalised unit.
PWM_CENTER = 1500.0
PWM_HALF_RANGE = 500.0
ELEVATOR_SERVO, AILERON_SERVO, RUDDER_SERVO = 'elevator_us', 'aileron_l_us', 'rudder_us'

IDENTIFIED_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ranger2400_identified.json')


def load_identified(path=IDENTIFIED_FILE):
    """coefficients identified from the development laps (dict), or None"""
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)

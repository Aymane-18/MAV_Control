"""
physics_config
    - the one place that says which physics options and numerical settings the
      chapter 23/24 simulations, demos and videos use (chapter 24e). Change a
      choice here and every script that imports it follows.

    The options themselves live in cloud_model and spray_boom, where the older
    behaviour stays available so that earlier published numbers can be
    reproduced (the test scripts take --legacy for that).
"""
from .cloud_model import Wake

WAKE_MODEL = 'ground_effect'     # pair at the boom height, mirror images, carried by the crosswind (24d)
IMPACT_INTERP = True             # land a drop where its path meets the ground, not at the end of the step (24e)
DT = 0.02                        # s, time step for the first 5 s of a drop's flight
DT_LATE = 0.1                    # s, time step afterwards
N_DROPS = 200000                 # simulated drops per spray pass


def make_wake(span_m, mass_kg, U, wind=(0.0, 0.0), legacy=False):
    """the wake every current simulation uses; wind is (along track, across track) in m/s"""
    if legacy:
        return Wake(span_m, mass_kg, U)
    return Wake(span_m, mass_kg, U, ground_effect=True, crosswind=wind[1])


def flight_kwargs(legacy=False):
    """numerical settings for spray_boom.spray"""
    return dict(dt=DT, dt_late=DT_LATE, impact_interp=IMPACT_INTERP and not legacy)

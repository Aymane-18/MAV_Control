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
DT = 0.01                        # s, time step. One step throughout: the earlier 0.02 s then 0.1 s was
DT_LATE = 0.01                   # not converged for the deposit beyond the swath (chap24e_uniform_step.json)
VORTEX_DECAY_B = 0.56            # m/s, circulation decay in ground effect (AGDISP default; adopted in 24f)
N_DROPS = 200000                 # simulated drops per spray pass
AMBIENT = 'uniform'              # wind as measured, same at every height, no turbulence. The documented AGDISP
                                 # turbulence, propeller jet and swirl were tested in 24f and not adopted.


def make_wake(span_m, mass_kg, U, wind=(0.0, 0.0), legacy=False):
    """the wake every current simulation uses; wind is (along track, across track) in m/s"""
    if legacy:
        return Wake(span_m, mass_kg, U)
    return Wake(span_m, mass_kg, U, ground_effect=True, crosswind=wind[1], decay_b=VORTEX_DECAY_B)


def flight_kwargs(legacy=False):
    """numerical settings for spray_boom.spray"""
    return dict(dt=DT, dt_late=DT_LATE, impact_interp=IMPACT_INTERP and not legacy)


def make_model(span_m, mass_kg, U, wind=(0.0, 0.0), aircraft=None, z_ref=None, z0=None):
    """the wake and the ambient-air description that validation runs use from 24g on.
    Returns (wake, abl); abl is None while AMBIENT is 'uniform'. aircraft, z_ref and z0
    are taken so that callers need not change if a later chapter adopts a wind profile."""
    return make_wake(span_m, mass_kg, U, wind), None


def describe():
    """the model in force, for writing into result files"""
    return dict(wake=WAKE_MODEL, vortex_decay_b_m_s=VORTEX_DECAY_B, ambient=AMBIENT, impact_interp=IMPACT_INTERP,
                dt_s=DT, dt_late_s=DT_LATE, n_drops=N_DROPS)

# policy.py — Control policy for the dog robot.
# This is the ONLY file the agent modifies.
# It must expose: get_action(time, sensor_data) -> np.ndarray of 8 joint targets.
#
# Strategy (iteration 130): correlated multi-parameter perturbation.
# Simultaneous tiny shifts in HIP_AMP(-0.002), FREQ_END(+0.003),
# RAMP_END(-0.1). These 3 changes together might find a correlated
# optimum that single-parameter sweeps miss.

import numpy as np

# ─────────────────────────────────────────────────────────────
# GAIT PARAMETERS (3 tiny simultaneous changes)
# ─────────────────────────────────────────────────────────────
FREQ_START = 2.18    # Hz — baseline
FREQ_END   = 2.253   # Hz — +0.003
RAMP_START = 2.0     # seconds — baseline
RAMP_END   = 2.9     # seconds — -0.1 (slightly faster ramp)

HIP_INIT  = 0.30     # rad — baseline
KNEE_INIT = -0.77    # rad — baseline
HIP_AMP   = 0.248    # rad — -0.002 (pull back from stability edge)
KNEE_AMP  = 0.20     # rad — baseline
KNEE_BIAS = -0.10    # rad — baseline

# Trot pattern
PHASE = np.array([0.0, np.pi, np.pi, 0.0])
KNEE_PHASE_OFFSET = -np.pi / 2

# Joint limits
HIP_MIN,  HIP_MAX  = -0.398,  0.998
KNEE_MIN, KNEE_MAX = -1.498, -0.102


def get_action(time, sensor_data):
    """Compute 8 joint targets with correlated perturbation."""
    TWO_PI = 2 * np.pi

    if time <= RAMP_START:
        phase_base = TWO_PI * FREQ_START * time
    elif time <= RAMP_END:
        phase_at_ramp_start = TWO_PI * FREQ_START * RAMP_START
        dt = time - RAMP_START
        ramp_dur = RAMP_END - RAMP_START
        phase_base = phase_at_ramp_start + TWO_PI * (FREQ_START * dt + (FREQ_END - FREQ_START) * dt**2 / (2 * ramp_dur))
    else:
        ramp_dur = RAMP_END - RAMP_START
        phase_at_ramp_end = TWO_PI * (FREQ_START * RAMP_START + FREQ_START * ramp_dur + (FREQ_END - FREQ_START) * ramp_dur / 2)
        phase_base = phase_at_ramp_end + TWO_PI * FREQ_END * (time - RAMP_END)

    targets = np.zeros(8)

    for leg in range(4):
        phi = phase_base + PHASE[leg]

        hip_target  = HIP_INIT + HIP_AMP * np.sin(phi)
        knee_target = KNEE_INIT + KNEE_BIAS + KNEE_AMP * np.sin(2 * phi + KNEE_PHASE_OFFSET)

        hip_target  = np.clip(hip_target,  HIP_MIN,  HIP_MAX)
        knee_target = np.clip(knee_target, KNEE_MIN, KNEE_MAX)

        targets[leg * 2]     = hip_target
        targets[leg * 2 + 1] = knee_target

    return targets

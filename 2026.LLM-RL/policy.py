# policy.py — Control policy for the dog robot.
# This is the ONLY file the agent modifies.
# It must expose: get_action(time, sensor_data) -> np.ndarray of 8 joint targets.
#
# Strategy: best freq-ramped trot + dual-frequency knee.
# The knee uses both 2x (for thrust) and a small 1x component (for stability).
# From iteration 16, we know 1x knee gives superb stability.
# Adding a tiny 1x to the proven 2x should improve stability at high freq.

import numpy as np

# ─────────────────────────────────────────────────────────────
# GAIT PARAMETERS
# ─────────────────────────────────────────────────────────────
FREQ_START = 2.18   # Hz — starting frequency
FREQ_END   = 2.25   # Hz — final frequency
RAMP_START = 2.0    # seconds — when to start ramping
RAMP_END   = 3.0    # seconds — when ramp finishes

HIP_INIT  = 0.30    # rad — base hip angle
KNEE_INIT = -0.77   # rad — base knee angle
HIP_AMP   = 0.25    # rad — hip swing amplitude
KNEE_BIAS = -0.10   # rad — extra knee bend

# Dual-frequency knee: 2x component (thrust) + 1x component (stability)
KNEE_AMP_2X = 0.20  # rad — main knee oscillation at 2x hip frequency
KNEE_AMP_1X = 0.03  # rad — stability component at 1x hip frequency

PHASE = np.array([0.0, np.pi, np.pi, 0.0])
KNEE_PHASE_OFFSET_2X = -np.pi / 2     # phase of 2x component
KNEE_PHASE_OFFSET_1X = np.pi          # phase of 1x: flex during swing, extend during stance

HIP_MIN,  HIP_MAX  = -0.398,  0.998
KNEE_MIN, KNEE_MAX = -1.498, -0.102


def get_action(time, sensor_data):
    """Compute 8 joint targets with dual-frequency knee."""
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

        hip_target = HIP_INIT + HIP_AMP * np.sin(phi)

        # Dual-frequency knee
        knee_2x = KNEE_AMP_2X * np.sin(2 * phi + KNEE_PHASE_OFFSET_2X)
        knee_1x = KNEE_AMP_1X * np.sin(phi + KNEE_PHASE_OFFSET_1X)
        knee_target = KNEE_INIT + KNEE_BIAS + knee_2x + knee_1x

        hip_target  = np.clip(hip_target,  HIP_MIN,  HIP_MAX)
        knee_target = np.clip(knee_target, KNEE_MIN, KNEE_MAX)

        targets[leg * 2]     = hip_target
        targets[leg * 2 + 1] = knee_target

    return targets

# policy.py — Control policy for the dog robot.
# This is the ONLY file the agent modifies.
# It must expose: get_action(time, sensor_data) -> np.ndarray of 8 joint targets.
#
# Strategy (iteration 163): hip bump 0.105 + separate knee bump.
# Add a SEPARATE phase bump for the knee trajectory at ramp start.
# The knee's 2x frequency means a hip bump of 0.105 creates a knee
# bump of 0.21. What if the optimal knee bump is different?
# Try adding an extra +0.05 to the knee (total knee bump = 0.21 + 0.05 = 0.26).

import numpy as np

# ─────────────────────────────────────────────────────────────
# GAIT PARAMETERS (all baseline)
# ─────────────────────────────────────────────────────────────
FREQ_START = 2.18   # Hz
FREQ_END   = 2.25   # Hz
RAMP_START = 2.0    # seconds
RAMP_END   = 3.0    # seconds

HIP_INIT  = 0.30    # rad
KNEE_INIT = -0.77   # rad
HIP_AMP   = 0.25    # rad
KNEE_AMP  = 0.20    # rad
KNEE_BIAS = -0.10   # rad

# Phase bumps at ramp start
HIP_PHASE_BUMP  = 0.105  # rad — proven optimal for hip
KNEE_EXTRA_BUMP = 0.05   # rad — extra bump for knee (on top of 2x hip bump)

# Trot pattern
PHASE = np.array([0.0, np.pi, np.pi, 0.0])
KNEE_PHASE_OFFSET = -np.pi / 2

# Joint limits
HIP_MIN,  HIP_MAX  = -0.398,  0.998
KNEE_MIN, KNEE_MAX = -1.498, -0.102


def get_action(time, sensor_data):
    """Compute 8 joint targets with separate hip/knee phase bumps."""
    TWO_PI = 2 * np.pi

    if time <= RAMP_START:
        phase_base = TWO_PI * FREQ_START * time
        knee_bump = 0.0
    elif time <= RAMP_END:
        phase_at_ramp_start = TWO_PI * FREQ_START * RAMP_START + HIP_PHASE_BUMP
        dt = time - RAMP_START
        ramp_dur = RAMP_END - RAMP_START
        phase_base = phase_at_ramp_start + TWO_PI * (FREQ_START * dt + (FREQ_END - FREQ_START) * dt**2 / (2 * ramp_dur))
        knee_bump = KNEE_EXTRA_BUMP
    else:
        ramp_dur = RAMP_END - RAMP_START
        phase_at_ramp_end = TWO_PI * (FREQ_START * RAMP_START + FREQ_START * ramp_dur + (FREQ_END - FREQ_START) * ramp_dur / 2) + HIP_PHASE_BUMP
        phase_base = phase_at_ramp_end + TWO_PI * FREQ_END * (time - RAMP_END)
        knee_bump = KNEE_EXTRA_BUMP

    targets = np.zeros(8)

    for leg in range(4):
        phi = phase_base + PHASE[leg]

        hip_target  = HIP_INIT + HIP_AMP * np.sin(phi)
        # Knee gets 2x hip phase (standard) PLUS the extra knee bump
        knee_target = KNEE_INIT + KNEE_BIAS + KNEE_AMP * np.sin(2 * phi + KNEE_PHASE_OFFSET + knee_bump)

        hip_target  = np.clip(hip_target,  HIP_MIN,  HIP_MAX)
        knee_target = np.clip(knee_target, KNEE_MIN, KNEE_MAX)

        targets[leg * 2]     = hip_target
        targets[leg * 2 + 1] = knee_target

    return targets

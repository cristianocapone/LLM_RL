# policy.py — Control policy for the dog robot.
# This is the ONLY file the agent modifies.
# It must expose: get_action(time, sensor_data) -> np.ndarray of 8 joint targets.
#
# Strategy (iteration 139): smoothed phase bump at ramp transition.
# Iteration 131 got 1.0945 with an instant +0.05 phase bump at t=2.0.
# The discontinuity cost ~0.007 m. This version smoothly applies the
# phase offset over 0.2s (from t=1.9 to t=2.1) using a cosine fade.
# This eliminates the discontinuity while keeping the alignment benefit.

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

# Smooth phase bump parameters
PHASE_BUMP = 0.05         # rad — total phase offset to add
BUMP_START = 1.9          # seconds — when to start adding
BUMP_END   = 2.1          # seconds — when phase bump is fully applied

# Trot pattern
PHASE = np.array([0.0, np.pi, np.pi, 0.0])
KNEE_PHASE_OFFSET = -np.pi / 2

# Joint limits
HIP_MIN,  HIP_MAX  = -0.398,  0.998
KNEE_MIN, KNEE_MAX = -1.498, -0.102


def get_action(time, sensor_data):
    """Compute 8 joint targets with smoothed phase bump."""
    TWO_PI = 2 * np.pi

    # Compute smooth phase bump (0 before BUMP_START, full after BUMP_END)
    if time < BUMP_START:
        bump = 0.0
    elif time < BUMP_END:
        # Cosine fade for smooth transition
        frac = (time - BUMP_START) / (BUMP_END - BUMP_START)
        bump = PHASE_BUMP * (1.0 - np.cos(np.pi * frac)) / 2.0
    else:
        bump = PHASE_BUMP

    # Phase computation with bump
    if time <= RAMP_START:
        phase_base = TWO_PI * FREQ_START * time + bump
    elif time <= RAMP_END:
        phase_at_ramp_start = TWO_PI * FREQ_START * RAMP_START + bump
        dt = time - RAMP_START
        ramp_dur = RAMP_END - RAMP_START
        phase_base = phase_at_ramp_start + TWO_PI * (FREQ_START * dt + (FREQ_END - FREQ_START) * dt**2 / (2 * ramp_dur))
    else:
        ramp_dur = RAMP_END - RAMP_START
        phase_at_ramp_end = TWO_PI * (FREQ_START * RAMP_START + FREQ_START * ramp_dur + (FREQ_END - FREQ_START) * ramp_dur / 2) + bump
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

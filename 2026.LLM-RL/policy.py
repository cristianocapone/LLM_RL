# policy.py — Control policy for the dog robot.
# This is the ONLY file the agent modifies.
# It must expose: get_action(time, sensor_data) -> np.ndarray of 8 joint targets.
#
# Strategy (iteration 167): hip-only phase bump (knee stays un-bumped).
# Currently the bump in phase_base affects BOTH hip (via sin(phi)) and
# knee (via sin(2*phi)). The knee effectively gets 2×bump = 0.21.
# Test: compute separate knee phase WITHOUT the bump. Only the hip
# benefits from the 0.105 shift; knee stays at baseline phase.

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

# Phase bump for hip only
HIP_BUMP = 0.105    # rad — applied to hip phase only

# Trot pattern
PHASE = np.array([0.0, np.pi, np.pi, 0.0])
KNEE_PHASE_OFFSET = -np.pi / 2

# Joint limits
HIP_MIN,  HIP_MAX  = -0.398,  0.998
KNEE_MIN, KNEE_MAX = -1.498, -0.102


def get_action(time, sensor_data):
    """Compute 8 joint targets with hip-only phase bump."""
    TWO_PI = 2 * np.pi

    # Compute base phase WITHOUT bump (for knee)
    if time <= RAMP_START:
        phase_nobump = TWO_PI * FREQ_START * time
    elif time <= RAMP_END:
        phase_at_rs = TWO_PI * FREQ_START * RAMP_START
        dt = time - RAMP_START
        ramp_dur = RAMP_END - RAMP_START
        phase_nobump = phase_at_rs + TWO_PI * (FREQ_START * dt + (FREQ_END - FREQ_START) * dt**2 / (2 * ramp_dur))
    else:
        ramp_dur = RAMP_END - RAMP_START
        phase_at_re = TWO_PI * (FREQ_START * RAMP_START + FREQ_START * ramp_dur + (FREQ_END - FREQ_START) * ramp_dur / 2)
        phase_nobump = phase_at_re + TWO_PI * FREQ_END * (time - RAMP_END)

    # Hip phase = base phase + bump (after ramp start)
    if time <= RAMP_START:
        hip_bump = 0.0
    else:
        hip_bump = HIP_BUMP

    targets = np.zeros(8)

    for leg in range(4):
        phi_hip  = phase_nobump + PHASE[leg] + hip_bump   # hip gets bump
        phi_knee = phase_nobump + PHASE[leg]               # knee stays unbumped

        hip_target  = HIP_INIT + HIP_AMP * np.sin(phi_hip)
        knee_target = KNEE_INIT + KNEE_BIAS + KNEE_AMP * np.sin(2 * phi_knee + KNEE_PHASE_OFFSET)

        hip_target  = np.clip(hip_target,  HIP_MIN,  HIP_MAX)
        knee_target = np.clip(knee_target, KNEE_MIN, KNEE_MAX)

        targets[leg * 2]     = hip_target
        targets[leg * 2 + 1] = knee_target

    return targets

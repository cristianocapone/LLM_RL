# policy.py — Control policy for the dog robot.
# This is the ONLY file the agent modifies.
# It must expose: get_action(time, sensor_data) -> np.ndarray of 8 joint targets.
#
# Strategy (iteration 165): temporary phase shift during ramp only.
# Phase bump +0.105 at ramp start (t=2.0), then -0.105 at ramp end
# (t=3.0). Net effect: phase is shifted during the 1-second ramp
# period only, returning to baseline phase afterward.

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

# Phase bump: +0.105 at ramp start, cancelled by -0.105 at ramp end
RAMP_BUMP = 0.105   # rad — temporary shift during ramp only

# Trot pattern
PHASE = np.array([0.0, np.pi, np.pi, 0.0])
KNEE_PHASE_OFFSET = -np.pi / 2

# Joint limits
HIP_MIN,  HIP_MAX  = -0.398,  0.998
KNEE_MIN, KNEE_MAX = -1.498, -0.102


def get_action(time, sensor_data):
    """Compute 8 joint targets with temporary phase shift during ramp."""
    TWO_PI = 2 * np.pi

    if time <= RAMP_START:
        # Pre-ramp: no bump
        phase_base = TWO_PI * FREQ_START * time
    elif time <= RAMP_END:
        # During ramp: add bump
        phase_at_ramp_start = TWO_PI * FREQ_START * RAMP_START + RAMP_BUMP
        dt = time - RAMP_START
        ramp_dur = RAMP_END - RAMP_START
        phase_base = phase_at_ramp_start + TWO_PI * (FREQ_START * dt + (FREQ_END - FREQ_START) * dt**2 / (2 * ramp_dur))
    else:
        # Post-ramp: bump cancelled (net bump = +0.105 - 0.105 = 0)
        ramp_dur = RAMP_END - RAMP_START
        phase_at_ramp_end = TWO_PI * (FREQ_START * RAMP_START + FREQ_START * ramp_dur + (FREQ_END - FREQ_START) * ramp_dur / 2)
        # No bump here — back to baseline phase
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

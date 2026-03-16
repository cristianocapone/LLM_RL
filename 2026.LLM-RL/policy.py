# policy.py — Control policy for the dog robot.
# This is the ONLY file the agent modifies.
# It must expose: get_action(time, sensor_data) -> np.ndarray of 8 joint targets.
#
# Strategy: sinusoidal trot with single-frequency knee.
# The knee now operates at the same frequency as the hip (not double),
# with a phase offset of pi so it flexes during swing and extends during stance.
# This is more biomechanically natural than the 2x-frequency knee.

import numpy as np

# ─────────────────────────────────────────────────────────────
# GAIT PARAMETERS
# ─────────────────────────────────────────────────────────────
GAIT_FREQ = 2.15    # Hz — step frequency (optimized)
HIP_INIT  = 0.30    # rad — base hip angle
KNEE_INIT = -0.80   # rad — base knee angle
HIP_AMP   = 0.25    # rad — hip swing amplitude
KNEE_AMP  = 0.20    # rad — knee flex amplitude

# Trot pattern: diagonal legs in phase (FL+RR), opposite pair in antiphase (FR+RL)
PHASE = np.array([0.0, np.pi, np.pi, 0.0])  # per-leg hip phase offsets

# Knee phase offset: pi means knee flexes (bends more) during swing
# and extends (straightens) during stance for push-off
KNEE_PHASE_OFFSET = np.pi

# Joint limits (from dog.xml)
HIP_MIN,  HIP_MAX  = -0.398,  0.998
KNEE_MIN, KNEE_MAX = -1.498, -0.102


def get_action(time, sensor_data):
    """Compute 8 joint targets — single-frequency hip/knee with phase offset."""
    omega = 2 * np.pi * GAIT_FREQ
    targets = np.zeros(8)

    for leg in range(4):
        phi = omega * time + PHASE[leg]

        hip_target  = HIP_INIT + HIP_AMP * np.sin(phi)
        # Single-frequency knee (was 2*phi before — now just phi)
        knee_target = KNEE_INIT + KNEE_AMP * np.sin(phi + KNEE_PHASE_OFFSET)

        # Clip to joint limits
        hip_target  = np.clip(hip_target,  HIP_MIN,  HIP_MAX)
        knee_target = np.clip(knee_target, KNEE_MIN, KNEE_MAX)

        targets[leg * 2]     = hip_target
        targets[leg * 2 + 1] = knee_target

    return targets

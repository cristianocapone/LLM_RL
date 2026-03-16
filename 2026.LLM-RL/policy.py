# policy.py — Control policy for the dog robot.
# This is the ONLY file the agent modifies.
# It must expose: get_action(time, sensor_data) -> np.ndarray of 8 joint targets.
#
# Strategy: sinusoidal trot at 2.15 Hz with a small second harmonic on the hip.
# The term -k*sin(2*phi) creates asymmetric hip motion: the leg spends more
# time in the backward (push-off) position, adding net forward thrust.

import numpy as np

# ─────────────────────────────────────────────────────────────
# GAIT PARAMETERS
# ─────────────────────────────────────────────────────────────
GAIT_FREQ = 2.15    # Hz — step frequency (optimized)
HIP_INIT  = 0.30    # rad — base hip angle
KNEE_INIT = -0.80   # rad — base knee angle
HIP_AMP   = 0.25    # rad — hip swing amplitude
KNEE_AMP  = 0.20    # rad — knee flex amplitude
KNEE_BIAS = -0.10   # rad — extra knee bend during stance

# Second harmonic for asymmetric hip motion (spend more time pushing back)
HIP_ASYMMETRY = 0.05  # amplitude of sin(2*phi) subtracted from hip

# Trot pattern: diagonal legs in phase (FL+RR), opposite pair in antiphase (FR+RL)
PHASE = np.array([0.0, np.pi, np.pi, 0.0])  # per-leg hip phase offsets

# Knee peaks slightly after hip
KNEE_PHASE_OFFSET = -np.pi / 2

# Joint limits (from dog.xml)
HIP_MIN,  HIP_MAX  = -0.398,  0.998
KNEE_MIN, KNEE_MAX = -1.498, -0.102


def get_action(time, sensor_data):
    """Compute 8 joint targets with asymmetric hip motion."""
    omega = 2 * np.pi * GAIT_FREQ
    targets = np.zeros(8)

    for leg in range(4):
        phi = omega * time + PHASE[leg]

        # Asymmetric hip: main sine + second harmonic for longer push-off
        hip_target = HIP_INIT + HIP_AMP * (np.sin(phi) - HIP_ASYMMETRY * np.sin(2 * phi))
        knee_target = KNEE_INIT + KNEE_BIAS + KNEE_AMP * np.sin(2 * phi + KNEE_PHASE_OFFSET)

        # Clip to joint limits
        hip_target  = np.clip(hip_target,  HIP_MIN,  HIP_MAX)
        knee_target = np.clip(knee_target, KNEE_MIN, KNEE_MAX)

        targets[leg * 2]     = hip_target
        targets[leg * 2 + 1] = knee_target

    return targets

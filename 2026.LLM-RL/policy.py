# policy.py — Control policy for the dog robot.
# This is the ONLY file the agent modifies.
# It must expose: get_action(time, sensor_data) -> np.ndarray of 8 joint targets.
#
# Strategy (iteration 138): IK with corrected foot height.
# Previous IK attempt had foot too high (Z=-0.065, doesn't reach ground).
# Fix: Z_CENTER = -0.070 (nearly full extension, ensures ground contact).
# Also increase X_AMP for more push range.

import numpy as np

# ─────────────────────────────────────────────────────────────
# ROBOT GEOMETRY (from dog.xml)
# ─────────────────────────────────────────────────────────────
L1 = 0.030   # upper leg length (hip to knee)
L2 = 0.042   # lower leg length (knee to foot)

# ─────────────────────────────────────────────────────────────
# FOOT TRAJECTORY PARAMETERS
# ─────────────────────────────────────────────────────────────
FREQ = 2.18   # Hz — same as baseline

# Foot trajectory center (relative to hip joint)
X_CENTER = 0.008    # slightly forward of hip
Z_CENTER = -0.070   # FIXED: lower to reach ground (was -0.065)

# Foot trajectory amplitudes
X_AMP    = 0.025    # forward-backward swing (increased from 0.020)
Z_LIFT   = 0.010    # foot lift during swing (increased for clearance)

# Trot pattern: diagonal legs in phase
PHASE_OFFSET = np.array([0.0, np.pi, np.pi, 0.0])

# Joint limits
HIP_MIN,  HIP_MAX  = -0.398,  0.998
KNEE_MIN, KNEE_MAX = -1.498, -0.102


def ik_2link(x, z, L1, L2):
    """Solve 2-link planar IK for hip and knee angles.
    x = forward, z = downward (negative = below hip).
    """
    d_sq = x * x + z * z
    d = np.sqrt(d_sq)
    d = np.clip(d, abs(L1 - L2) + 0.001, L1 + L2 - 0.001)
    d_sq = d * d

    cos_knee = (d_sq - L1 * L1 - L2 * L2) / (2 * L1 * L2)
    cos_knee = np.clip(cos_knee, -1.0, 1.0)
    knee = -np.arccos(cos_knee)

    alpha = np.arctan2(x, -z)
    beta = np.arctan2(L2 * np.sin(knee), L1 + L2 * np.cos(knee))
    hip = alpha - beta

    return hip, knee


def get_action(time, sensor_data):
    """Compute 8 joint targets from Cartesian foot trajectory (corrected)."""
    TWO_PI = 2 * np.pi
    phase_base = TWO_PI * FREQ * time

    targets = np.zeros(8)

    for leg in range(4):
        phi = phase_base + PHASE_OFFSET[leg]
        sin_phi = np.sin(phi)

        # Foot x: forward during swing, backward during stance
        x_foot = X_CENTER + X_AMP * sin_phi

        # Foot z: on ground during stance, lifted during swing
        if sin_phi > 0:
            z_foot = Z_CENTER + Z_LIFT * sin_phi
        else:
            z_foot = Z_CENTER

        hip_target, knee_target = ik_2link(x_foot, z_foot, L1, L2)

        hip_target  = np.clip(hip_target,  HIP_MIN,  HIP_MAX)
        knee_target = np.clip(knee_target, KNEE_MIN, KNEE_MAX)

        targets[leg * 2]     = hip_target
        targets[leg * 2 + 1] = knee_target

    return targets

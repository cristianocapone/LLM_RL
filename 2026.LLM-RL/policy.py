# policy.py — Control policy for the dog robot.
# This is the ONLY file the agent modifies.
# It must expose: get_action(time, sensor_data) -> np.ndarray of 8 joint targets.
#
# Strategy (iteration 137): Cartesian foot trajectory with IK.
# Instead of separate hip/knee sinusoids, define a desired foot path
# in the sagittal plane and solve inverse kinematics for joint angles.
# Foot trajectory: backward slide during stance, elliptical lift during swing.
# This ensures the foot follows a purposeful path rather than an
# arbitrary joint-space oscillation.

import numpy as np

# ─────────────────────────────────────────────────────────────
# ROBOT GEOMETRY (from dog.xml)
# ─────────────────────────────────────────────────────────────
L1 = 0.030   # upper leg length (hip to knee)
L2 = 0.042   # lower leg length (knee to foot)

# ─────────────────────────────────────────────────────────────
# FOOT TRAJECTORY PARAMETERS
# ─────────────────────────────────────────────────────────────
FREQ = 2.20   # Hz — gait frequency

# Foot trajectory center (relative to hip joint, in sagittal plane)
X_CENTER = 0.005    # slightly forward of hip
Z_CENTER = -0.065   # foot height below hip during stance

# Foot trajectory amplitudes
X_AMP    = 0.020    # forward-backward swing range (±20mm)
Z_LIFT   = 0.008    # how high foot lifts during swing (8mm)

# Trot pattern: diagonal legs in phase
PHASE_OFFSET = np.array([0.0, np.pi, np.pi, 0.0])

# Joint limits
HIP_MIN,  HIP_MAX  = -0.398,  0.998
KNEE_MIN, KNEE_MAX = -1.498, -0.102


def ik_2link(x, z, L1, L2):
    """Solve 2-link planar IK for hip and knee angles.

    (x, z) is foot position relative to hip joint.
    x = forward, z = downward (negative = below hip).
    Returns (hip_angle, knee_angle).
    """
    d_sq = x * x + z * z
    d = np.sqrt(d_sq)

    # Clamp to reachable workspace
    d = np.clip(d, abs(L1 - L2) + 0.001, L1 + L2 - 0.001)
    d_sq = d * d

    # Knee angle (always negative for this robot)
    cos_knee = (d_sq - L1 * L1 - L2 * L2) / (2 * L1 * L2)
    cos_knee = np.clip(cos_knee, -1.0, 1.0)
    knee = -np.arccos(cos_knee)  # negative knee

    # Hip angle
    alpha = np.arctan2(x, -z)  # angle from vertical to foot direction
    beta = np.arctan2(L2 * np.sin(knee), L1 + L2 * np.cos(knee))
    hip = alpha - beta

    return hip, knee


def get_action(time, sensor_data):
    """Compute 8 joint targets from Cartesian foot trajectory."""
    TWO_PI = 2 * np.pi
    phase_base = TWO_PI * FREQ * time

    targets = np.zeros(8)

    for leg in range(4):
        phi = phase_base + PHASE_OFFSET[leg]
        sin_phi = np.sin(phi)

        # Foot trajectory in sagittal plane (x=forward, z=down)
        x_foot = X_CENTER + X_AMP * sin_phi

        # Foot height: stays at ground during stance, lifts during swing
        # sin(phi) > 0 = swing phase (lift foot)
        # sin(phi) < 0 = stance phase (foot on ground)
        if sin_phi > 0:
            z_foot = Z_CENTER + Z_LIFT * sin_phi  # lift up
        else:
            z_foot = Z_CENTER  # stay at ground level

        # Solve inverse kinematics
        hip_target, knee_target = ik_2link(x_foot, z_foot, L1, L2)

        # Clip to joint limits
        hip_target  = np.clip(hip_target,  HIP_MIN,  HIP_MAX)
        knee_target = np.clip(knee_target, KNEE_MIN, KNEE_MAX)

        targets[leg * 2]     = hip_target
        targets[leg * 2 + 1] = knee_target

    return targets

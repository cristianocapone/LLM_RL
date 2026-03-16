# policy.py — Control policy for the dog robot.
# This is the ONLY file the agent modifies.
# It must expose: get_action(time, sensor_data) -> np.ndarray of 8 joint targets.
#
# Baseline: sinusoidal trot gait with hand-tuned parameters.

import numpy as np

# ─────────────────────────────────────────────────────────────
# GAIT PARAMETERS
# ─────────────────────────────────────────────────────────────
GAIT_FREQ = 2.5     # Hz — step frequency (was 2.0)
HIP_INIT  = 0.30    # rad — base hip angle
KNEE_INIT = -0.80   # rad — base knee angle
HIP_AMP   = 0.35    # rad — hip swing amplitude (was 0.25)
KNEE_AMP  = 0.25    # rad — knee flex amplitude (was 0.20)
KNEE_BIAS = -0.10   # rad — extra knee bend during stance

# Trot pattern: diagonal legs in phase (FL+RR), opposite pair in antiphase (FR+RL)
PHASE = np.array([0.0, np.pi, np.pi, 0.0])  # per-leg hip phase offsets

# Knee peaks slightly after hip
KNEE_PHASE_OFFSET = -np.pi / 2

# Joint limits (from dog.xml)
HIP_MIN,  HIP_MAX  = -0.398,  0.998
KNEE_MIN, KNEE_MAX = -1.498, -0.102


def get_action(time, sensor_data):
    """Compute 8 joint targets given the current time and sensor readings.

    Args:
        time: seconds since walking started (0.0 at first call).
        sensor_data: dict with keys:
            imu_gyro      (3,) — angular velocity of trunk
            imu_accel     (3,) — linear acceleration of trunk
            joint_pos     (8,) — current joint positions
            joint_vel     (8,) — current joint velocities
            foot_contacts (4,) — contact forces [FL, FR, RL, RR]

    Returns:
        np.ndarray of shape (8,): target positions for
        [FL_hip, FL_knee, FR_hip, FR_knee, RL_hip, RL_knee, RR_hip, RR_knee]
    """
    omega = 2 * np.pi * GAIT_FREQ
    targets = np.zeros(8)

    for leg in range(4):
        phi = omega * time + PHASE[leg]

        hip_target  = HIP_INIT + HIP_AMP * np.sin(phi)
        knee_target = KNEE_INIT + KNEE_BIAS + KNEE_AMP * np.sin(2 * phi + KNEE_PHASE_OFFSET)

        # Clip to joint limits
        hip_target  = np.clip(hip_target,  HIP_MIN,  HIP_MAX)
        knee_target = np.clip(knee_target, KNEE_MIN, KNEE_MAX)

        targets[leg * 2]     = hip_target
        targets[leg * 2 + 1] = knee_target

    return targets

# policy.py — Control policy for the dog robot.
# This is the ONLY file the agent modifies.
# It must expose: get_action(time, sensor_data) -> np.ndarray of 8 joint targets.
#
# Strategy: baseline sinusoidal trot + IMU feedback for pitch/roll stabilization.
# The feedback uses gyro data to adjust hip angles and resist tipping.

import numpy as np

# ─────────────────────────────────────────────────────────────
# GAIT PARAMETERS (back to baseline values for stability)
# ─────────────────────────────────────────────────────────────
GAIT_FREQ = 2.0     # Hz — step frequency
HIP_INIT  = 0.30    # rad — base hip angle
KNEE_INIT = -0.80   # rad — base knee angle
HIP_AMP   = 0.25    # rad — hip swing amplitude
KNEE_AMP  = 0.20    # rad — knee flex amplitude
KNEE_BIAS = -0.10   # rad — extra knee bend during stance

# Trot pattern: diagonal legs in phase (FL+RR), opposite pair in antiphase (FR+RL)
PHASE = np.array([0.0, np.pi, np.pi, 0.0])  # per-leg hip phase offsets

# Knee peaks slightly after hip
KNEE_PHASE_OFFSET = -np.pi / 2

# Joint limits (from dog.xml)
HIP_MIN,  HIP_MAX  = -0.398,  0.998
KNEE_MIN, KNEE_MAX = -1.498, -0.102

# ─────────────────────────────────────────────────────────────
# FEEDBACK GAINS — uses IMU gyro to stabilize pitch and roll
# ─────────────────────────────────────────────────────────────
# Pitch correction: if the robot pitches forward (gyro_y > 0), push all hips
# backward (reduce hip angle) to resist the pitch.
PITCH_GAIN = 0.15   # rad per (rad/s) of pitch rate

# Roll correction: if the robot rolls right (gyro_x > 0), adjust left vs right
# hips differentially to resist the roll.
ROLL_GAIN  = 0.10   # rad per (rad/s) of roll rate


def get_action(time, sensor_data):
    """Compute 8 joint targets with sinusoidal gait + IMU feedback.

    The feedback loop reads gyroscope angular velocities and adjusts hip
    targets to counteract pitch and roll disturbances. This stabilizes
    the robot so we can later push the gait parameters harder.
    """
    omega = 2 * np.pi * GAIT_FREQ
    targets = np.zeros(8)

    # Read IMU gyro: [roll_rate, pitch_rate, yaw_rate]
    gyro = sensor_data["imu_gyro"]
    roll_rate  = gyro[0]
    pitch_rate = gyro[1]

    # Pitch correction: applied equally to all hips
    # Positive pitch_rate = nose going down → increase hip angle to push back
    pitch_correction = -PITCH_GAIN * pitch_rate

    # Roll correction: applied differentially (left vs right legs)
    # Positive roll_rate = falling right → left legs push more, right legs less
    roll_correction = -ROLL_GAIN * roll_rate

    for leg in range(4):
        phi = omega * time + PHASE[leg]

        hip_target  = HIP_INIT + HIP_AMP * np.sin(phi)
        knee_target = KNEE_INIT + KNEE_BIAS + KNEE_AMP * np.sin(2 * phi + KNEE_PHASE_OFFSET)

        # Apply pitch feedback to all hips
        hip_target += pitch_correction

        # Apply roll feedback differentially
        # Legs 0,1 = FL,FR; Legs 2,3 = RL,RR
        # Left legs (FL=0, RL=2): add correction; Right legs (FR=1, RR=3): subtract
        if leg in (0, 2):  # left side
            hip_target += roll_correction
        else:              # right side
            hip_target -= roll_correction

        # Clip to joint limits
        hip_target  = np.clip(hip_target,  HIP_MIN,  HIP_MAX)
        knee_target = np.clip(knee_target, KNEE_MIN, KNEE_MAX)

        targets[leg * 2]     = hip_target
        targets[leg * 2 + 1] = knee_target

    return targets

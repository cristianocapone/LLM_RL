# policy.py — Control policy for the dog robot.
# This is the ONLY file the agent modifies.
# It must expose: get_action(time, sensor_data) -> np.ndarray of 8 joint targets.
#
# Strategy: best freq-ramped sinusoidal trot + micro yaw correction.
# Uses IMU gyro yaw rate to differentially adjust left/right hips,
# keeping the robot walking straight. This should enable pushing to
# higher frequencies that were previously drift-limited.

import numpy as np

# ─────────────────────────────────────────────────────────────
# GAIT PARAMETERS (best known config: 1.1012 m)
# ─────────────────────────────────────────────────────────────
FREQ_START = 2.18   # Hz — starting frequency
FREQ_END   = 2.25   # Hz — final frequency
RAMP_START = 2.0    # seconds — when to start ramping
RAMP_END   = 3.0    # seconds — when ramp finishes

HIP_INIT  = 0.30    # rad — base hip angle
KNEE_INIT = -0.77   # rad — base knee angle
HIP_AMP   = 0.25    # rad — hip swing amplitude
KNEE_AMP  = 0.20    # rad — knee flex amplitude
KNEE_BIAS = -0.10   # rad — extra knee bend during stance

PHASE = np.array([0.0, np.pi, np.pi, 0.0])
KNEE_PHASE_OFFSET = -np.pi / 2

HIP_MIN,  HIP_MAX  = -0.398,  0.998
KNEE_MIN, KNEE_MAX = -1.498, -0.102

# Yaw correction: tiny differential hip adjustment
# imu_gyro[2] = yaw rate. Positive = turning left.
# To counter leftward yaw, increase left hip angle / decrease right hip angle.
YAW_GAIN = 0.002  # rad per (rad/s) — extremely gentle


def get_action(time, sensor_data):
    """Compute 8 joint targets with freq ramp + micro yaw correction."""
    TWO_PI = 2 * np.pi

    # Compute phase by integrating time-varying frequency
    if time <= RAMP_START:
        phase_base = TWO_PI * FREQ_START * time
    elif time <= RAMP_END:
        phase_at_ramp_start = TWO_PI * FREQ_START * RAMP_START
        dt = time - RAMP_START
        ramp_dur = RAMP_END - RAMP_START
        phase_base = phase_at_ramp_start + TWO_PI * (FREQ_START * dt + (FREQ_END - FREQ_START) * dt**2 / (2 * ramp_dur))
    else:
        ramp_dur = RAMP_END - RAMP_START
        phase_at_ramp_end = TWO_PI * (FREQ_START * RAMP_START + FREQ_START * ramp_dur + (FREQ_END - FREQ_START) * ramp_dur / 2)
        phase_base = phase_at_ramp_end + TWO_PI * FREQ_END * (time - RAMP_END)

    # Read yaw rate from IMU gyro
    yaw_rate = sensor_data["imu_gyro"][2]
    yaw_correction = -YAW_GAIN * yaw_rate

    targets = np.zeros(8)

    for leg in range(4):
        phi = phase_base + PHASE[leg]

        hip_target  = HIP_INIT + HIP_AMP * np.sin(phi)
        knee_target = KNEE_INIT + KNEE_BIAS + KNEE_AMP * np.sin(2 * phi + KNEE_PHASE_OFFSET)

        # Apply differential yaw correction to hips only
        # Left legs (0=FL, 2=RL): add correction
        # Right legs (1=FR, 3=RR): subtract correction
        if leg in (0, 2):
            hip_target += yaw_correction
        else:
            hip_target -= yaw_correction

        hip_target  = np.clip(hip_target,  HIP_MIN,  HIP_MAX)
        knee_target = np.clip(knee_target, KNEE_MIN, KNEE_MAX)

        targets[leg * 2]     = hip_target
        targets[leg * 2 + 1] = knee_target

    return targets

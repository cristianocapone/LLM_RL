# policy.py — Control policy for the dog robot.
# This is the ONLY file the agent modifies.
# It must expose: get_action(time, sensor_data) -> np.ndarray of 8 joint targets.
#
# Strategy (iteration 113): DIFFERENTIAL pitch damping (reduced gain).
# Analysis of best run shows huge forward-backward velocity oscillation
# (-0.18 to +0.38 m/s, mean only 0.14). The body rocks at 2x gait freq.
# Differential pitch damping applies OPPOSITE hip corrections to front
# vs rear legs based on pitch rate (gyro[1]):
#   - Nose pitching down (gyro[1]>0): front hips reduce, rear hips increase
#   - Nose pitching up (gyro[1]<0): front hips increase, rear hips reduce
# This reduces body rocking WITHOUT changing the gait pattern.
# Very small gain (0.015) to avoid destabilization.

import numpy as np

# ─────────────────────────────────────────────────────────────
# GAIT PARAMETERS (all at proven baseline)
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

# Trot pattern
PHASE = np.array([0.0, np.pi, np.pi, 0.0])
KNEE_PHASE_OFFSET = -np.pi / 2

# Joint limits
HIP_MIN,  HIP_MAX  = -0.398,  0.998
KNEE_MIN, KNEE_MAX = -1.498, -0.102

# ─────────────────────────────────────────────────────────────
# DIFFERENTIAL PITCH DAMPING
# ─────────────────────────────────────────────────────────────
# CORRECTED SIGN: previous attempt amplified oscillation, so sign was wrong.
# Flipped: front hips get +gain, rear get -gain when gyro[1] > 0.
PITCH_DAMP_GAIN = 0.005  # rad per (rad/s) — reduced (0.015 over-damped)

# Sign per leg: REVERSED from iteration 111 (which amplified instead of damped)
# Legs: [FL, FR, RL, RR]
PITCH_DAMP_SIGN = np.array([1.0, 1.0, -1.0, -1.0])


def get_action(time, sensor_data):
    """Compute 8 joint targets with differential pitch damping."""
    TWO_PI = 2 * np.pi

    # ── Phase computation (frequency ramp) ──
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

    # ── Read pitch rate from gyroscope ──
    pitch_rate = sensor_data['imu_gyro'][1]

    targets = np.zeros(8)

    for leg in range(4):
        phi = phase_base + PHASE[leg]

        # Base sinusoidal trot (identical to proven baseline)
        hip_target  = HIP_INIT + HIP_AMP * np.sin(phi)
        knee_target = KNEE_INIT + KNEE_BIAS + KNEE_AMP * np.sin(2 * phi + KNEE_PHASE_OFFSET)

        # Differential pitch damping on hip only
        # Front legs and rear legs get opposite corrections
        hip_target += PITCH_DAMP_GAIN * PITCH_DAMP_SIGN[leg] * pitch_rate

        # Clip to joint limits
        hip_target  = np.clip(hip_target,  HIP_MIN,  HIP_MAX)
        knee_target = np.clip(knee_target, KNEE_MIN, KNEE_MAX)

        targets[leg * 2]     = hip_target
        targets[leg * 2 + 1] = knee_target

    return targets

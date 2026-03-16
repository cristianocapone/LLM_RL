# policy.py — Control policy for the dog robot.
# This is the ONLY file the agent modifies.
# It must expose: get_action(time, sensor_data) -> np.ndarray of 8 joint targets.
#
# Strategy (iteration 91): sinusoidal trot with PITCH FEEDBACK.
# Uses gyroscope pitch rate to adjust hip angles in real time.
# If the robot pitches nose-down, hips extend to push forward harder.
# If the robot pitches nose-up, hips flex to prevent tipping backward.
# Also uses slightly more aggressive parameters enabled by the feedback stability.

import numpy as np

# ─────────────────────────────────────────────────────────────
# GAIT PARAMETERS
# ─────────────────────────────────────────────────────────────
FREQ_START = 2.20   # Hz — slightly higher starting frequency
FREQ_END   = 2.28   # Hz — slightly higher final frequency
RAMP_START = 1.5    # seconds — earlier ramp start
RAMP_END   = 3.0    # seconds — when frequency reaches FREQ_END

HIP_INIT  = 0.32    # rad — base hip angle (shifted forward for more push)
KNEE_INIT = -0.77   # rad — base knee angle (optimized)
HIP_AMP   = 0.26    # rad — hip swing amplitude (slightly larger)
KNEE_AMP  = 0.21    # rad — knee flex amplitude
KNEE_BIAS = -0.10   # rad — extra knee bend during stance

# Trot pattern: diagonal legs in phase (FL+RR), opposite pair in antiphase (FR+RL)
PHASE = np.array([0.0, np.pi, np.pi, 0.0])  # per-leg hip phase offsets

# Knee peaks slightly after hip
KNEE_PHASE_OFFSET = -np.pi / 2

# Joint limits (from dog.xml)
HIP_MIN,  HIP_MAX  = -0.398,  0.998
KNEE_MIN, KNEE_MAX = -1.498, -0.102

# ─────────────────────────────────────────────────────────────
# FEEDBACK GAINS
# ─────────────────────────────────────────────────────────────
# Pitch rate feedback: gyro[1] is pitch angular velocity (rad/s)
# Positive pitch rate = nose going down → extend hips (add positive offset)
# Negative pitch rate = nose going up → flex hips (add negative offset)
PITCH_RATE_GAIN = 0.05   # rad per (rad/s) — conservative to start


def get_action(time, sensor_data):
    """Compute 8 joint targets with frequency ramp + pitch feedback."""
    TWO_PI = 2 * np.pi

    # ── Phase computation (integrate time-varying frequency) ──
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

    # ── Pitch feedback from gyroscope ──
    # gyro[1] = pitch angular velocity (positive = nose down in MuJoCo convention)
    pitch_rate = sensor_data['imu_gyro'][1]
    hip_feedback = PITCH_RATE_GAIN * pitch_rate

    targets = np.zeros(8)

    for leg in range(4):
        phi = phase_base + PHASE[leg]

        # Base sinusoidal motion + pitch feedback on hips
        hip_target  = HIP_INIT + HIP_AMP * np.sin(phi) + hip_feedback
        knee_target = KNEE_INIT + KNEE_BIAS + KNEE_AMP * np.sin(2 * phi + KNEE_PHASE_OFFSET)

        # Clip to joint limits
        hip_target  = np.clip(hip_target,  HIP_MIN,  HIP_MAX)
        knee_target = np.clip(knee_target, KNEE_MIN, KNEE_MAX)

        targets[leg * 2]     = hip_target
        targets[leg * 2 + 1] = knee_target

    return targets

# policy.py — Control policy for the dog robot.
# This is the ONLY file the agent modifies.
# It must expose: get_action(time, sensor_data) -> np.ndarray of 8 joint targets.
#
# Strategy: feedback-stabilized high-amplitude trot.
# Base: proven best (exp 43) sinusoidal trot at 2.18-2.25 Hz.
# Bold changes: 20% bigger hip amplitude (0.30 rad) + IMU pitch/roll damping.
# The feedback lets us push harder without crashing.

import numpy as np

# ─────────────────────────────────────────────────────────────
# GAIT PARAMETERS
# ─────────────────────────────────────────────────────────────
FREQ_START = 2.18   # Hz — starting frequency (proven stable)
FREQ_END   = 2.25   # Hz — final frequency
RAMP_START = 2.0    # seconds — when to start ramping frequency
RAMP_END   = 3.0    # seconds — when frequency reaches FREQ_END

HIP_INIT  = 0.30    # rad — base hip angle
KNEE_INIT = -0.77   # rad — base knee angle (optimized)
HIP_AMP   = 0.30    # rad — hip swing amplitude (was 0.25 — 20% bigger strides)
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
# FEEDBACK GAINS (IMU-based stabilization)
# ─────────────────────────────────────────────────────────────
# IMU gyro gives angular velocity [wx, wy, wz] of the trunk.
# Pitch rate = wy (nose up/down). Roll rate = wx (side tilt).
# Negative gains = damping (oppose the rotation).
PITCH_GAIN = -0.003   # hip correction per unit pitch rate (conservative)
ROLL_GAIN  = -0.002   # hip correction per unit roll rate


def get_action(time, sensor_data):
    """Compute 8 joint targets: sinusoidal trot + IMU feedback stabilization."""
    # ── Compute phase via frequency integration ──────────────
    TWO_PI = 2 * np.pi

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

    # ── IMU feedback: pitch and roll damping ─────────────────
    gyro = sensor_data["imu_gyro"]  # [wx, wy, wz]
    pitch_rate = gyro[1]  # wy = pitch angular velocity
    roll_rate  = gyro[0]  # wx = roll angular velocity

    # Pitch correction: applied equally to all hips (damp nose-up/down)
    pitch_correction = PITCH_GAIN * pitch_rate
    # Roll correction: applied with opposite sign to left vs right legs
    roll_correction = ROLL_GAIN * roll_rate

    targets = np.zeros(8)

    for leg in range(4):
        phi = phase_base + PHASE[leg]

        hip_target  = HIP_INIT + HIP_AMP * np.sin(phi)
        knee_target = KNEE_INIT + KNEE_BIAS + KNEE_AMP * np.sin(2 * phi + KNEE_PHASE_OFFSET)

        # Apply pitch damping to all hips
        hip_target += pitch_correction

        # Apply roll damping: left legs (0=FL, 2=RL) get +correction,
        # right legs (1=FR, 3=RR) get -correction
        if leg in (0, 2):  # left legs
            hip_target += roll_correction
        else:              # right legs
            hip_target -= roll_correction

        # Clip to joint limits
        hip_target  = np.clip(hip_target,  HIP_MIN,  HIP_MAX)
        knee_target = np.clip(knee_target, KNEE_MIN, KNEE_MAX)

        targets[leg * 2]     = hip_target
        targets[leg * 2 + 1] = knee_target

    return targets

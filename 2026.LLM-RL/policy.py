# policy.py — Control policy for the dog robot.
# This is the ONLY file the agent modifies.
# It must expose: get_action(time, sensor_data) -> np.ndarray of 8 joint targets.
#
# Strategy: Proven sinusoidal trot + pitch rate damping from IMU.
# Only ONE innovation vs the best policy: use the gyroscope to resist
# forward/backward tipping. Everything else stays identical to exp 43 (best).

import numpy as np

# ─────────────────────────────────────────────────────────────
# GAIT PARAMETERS (identical to best — exp 43)
# ─────────────────────────────────────────────────────────────
FREQ_START = 2.18   # Hz — starting frequency
FREQ_END   = 2.25   # Hz — final frequency
RAMP_START = 2.0    # seconds — when to start ramping frequency
RAMP_END   = 3.0    # seconds — when frequency reaches FREQ_END

HIP_INIT  = 0.30    # rad — base hip angle
KNEE_INIT = -0.77   # rad — base knee angle
HIP_AMP   = 0.25    # rad — hip swing amplitude
KNEE_AMP  = 0.20    # rad — knee flex amplitude
KNEE_BIAS = -0.10   # rad — extra knee bend during stance

# Trot pattern: diagonal legs in phase (FL+RR), opposite pair in antiphase
PHASE = np.array([0.0, np.pi, np.pi, 0.0])

# Knee peaks slightly after hip
KNEE_PHASE_OFFSET = -np.pi / 2

# ─────────────────────────────────────────────────────────────
# PITCH RATE DAMPING (the one new thing)
# Use the IMU gyro pitch component to resist tipping.
# This should improve stability and allow pushing harder.
# Sign: positive pitch_rate = nose tilting up → increase hip (lean forward)
#        negative pitch_rate = nose tilting down → decrease hip (lean back)
# Starting with a small gain to test the sign convention.
# ─────────────────────────────────────────────────────────────
PITCH_GAIN = 0.02   # rad per (rad/s) — conservative to avoid crash

# Joint limits (from dog.xml)
HIP_MIN,  HIP_MAX  = -0.398,  0.998
KNEE_MIN, KNEE_MAX = -1.498, -0.102


def get_action(time, sensor_data):
    """Compute 8 joint targets with pitch rate damping."""
    TWO_PI = 2 * np.pi

    # ── Phase computation (same frequency ramp as best) ──────────
    if time <= RAMP_START:
        phase_base = TWO_PI * FREQ_START * time
    elif time <= RAMP_END:
        phase_at_ramp_start = TWO_PI * FREQ_START * RAMP_START
        dt = time - RAMP_START
        ramp_dur = RAMP_END - RAMP_START
        phase_base = phase_at_ramp_start + TWO_PI * (
            FREQ_START * dt + (FREQ_END - FREQ_START) * dt**2 / (2 * ramp_dur)
        )
    else:
        ramp_dur = RAMP_END - RAMP_START
        phase_at_ramp_end = TWO_PI * (
            FREQ_START * RAMP_START + FREQ_START * ramp_dur +
            (FREQ_END - FREQ_START) * ramp_dur / 2
        )
        phase_base = phase_at_ramp_end + TWO_PI * FREQ_END * (time - RAMP_END)

    # ── Pitch feedback ────────────────────────────────────────────
    pitch_rate = sensor_data['imu_gyro'][1]
    hip_correction = PITCH_GAIN * pitch_rate

    # ── Generate joint targets ────────────────────────────────────
    targets = np.zeros(8)

    for leg in range(4):
        phi = phase_base + PHASE[leg]

        hip_target  = HIP_INIT + HIP_AMP * np.sin(phi) + hip_correction
        knee_target = KNEE_INIT + KNEE_BIAS + KNEE_AMP * np.sin(
            2 * phi + KNEE_PHASE_OFFSET
        )

        # Clip to joint limits
        hip_target  = np.clip(hip_target,  HIP_MIN,  HIP_MAX)
        knee_target = np.clip(knee_target, KNEE_MIN, KNEE_MAX)

        targets[leg * 2]     = hip_target
        targets[leg * 2 + 1] = knee_target

    return targets

# policy.py — Control policy for the dog robot.
# This is the ONLY file the agent modifies.
# It must expose: get_action(time, sensor_data) -> np.ndarray of 8 joint targets.
#
# Strategy: Pitch-stabilized trot with bigger stride and asymmetric waveform.
# Building on exp 81's proven pitch damping (halved stability_rms to 8.35°),
# we spend that stability margin on:
#   - Bigger stride (HIP_AMP 0.27 vs 0.25)
#   - Higher target freq (2.28 Hz vs 2.25 Hz)
#   - Small hip asymmetry (0.08) for more thrust per cycle

import numpy as np

# ─────────────────────────────────────────────────────────────
# GAIT PARAMETERS — pushing harder thanks to pitch stabilization
# ─────────────────────────────────────────────────────────────
FREQ_START = 2.18   # Hz — starting frequency (proven)
FREQ_END   = 2.28   # Hz — slightly faster target (was 2.25)
RAMP_START = 2.0    # seconds — when to start ramping frequency
RAMP_END   = 3.0    # seconds — when frequency reaches FREQ_END

HIP_INIT  = 0.30    # rad — base hip angle
KNEE_INIT = -0.77   # rad — base knee angle
HIP_AMP   = 0.27    # rad — bigger stride (was 0.25, using stability margin)
KNEE_AMP  = 0.22    # rad — slightly more knee flex to match bigger hip
KNEE_BIAS = -0.10   # rad — extra knee bend during stance

# Small hip asymmetry: faster forward swing, slower backward push
HIP_ASYM = 0.08     # much smaller than exp 79's 0.20 that crashed

# Trot pattern: diagonal legs in phase (FL+RR), opposite pair in antiphase
PHASE = np.array([0.0, np.pi, np.pi, 0.0])

# Knee peaks slightly after hip
KNEE_PHASE_OFFSET = -np.pi / 2

# ─────────────────────────────────────────────────────────────
# PITCH RATE DAMPING (proven in exp 81: halved stability RMS)
# ─────────────────────────────────────────────────────────────
PITCH_GAIN = -0.005  # rad per (rad/s) — proven correct sign and magnitude

# Joint limits (from dog.xml)
HIP_MIN,  HIP_MAX  = -0.398,  0.998
KNEE_MIN, KNEE_MAX = -1.498, -0.102


def get_action(time, sensor_data):
    """Compute 8 joint targets: stabilized trot with bigger stride."""
    TWO_PI = 2 * np.pi

    # ── Phase computation ─────────────────────────────────────────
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

        # Asymmetric hip: sin + small 2nd harmonic for thrust bias
        hip_wave = np.sin(phi) + HIP_ASYM * np.sin(2 * phi)
        hip_target = HIP_INIT + HIP_AMP * hip_wave + hip_correction

        # Knee: 2x frequency (proven pattern)
        knee_target = KNEE_INIT + KNEE_BIAS + KNEE_AMP * np.sin(
            2 * phi + KNEE_PHASE_OFFSET
        )

        # Clip to joint limits
        hip_target  = np.clip(hip_target,  HIP_MIN,  HIP_MAX)
        knee_target = np.clip(knee_target, KNEE_MIN, KNEE_MAX)

        targets[leg * 2]     = hip_target
        targets[leg * 2 + 1] = knee_target

    return targets

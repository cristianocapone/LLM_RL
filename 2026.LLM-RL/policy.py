# policy.py — Control policy for the dog robot.
# This is the ONLY file the agent modifies.
# It must expose: get_action(time, sensor_data) -> np.ndarray of 8 joint targets.
#
# Strategy (iteration 95): amplitude ramp + frequency ramp.
# Start with smaller amplitudes and gradually increase over 3 seconds.
# This builds momentum smoothly, allowing higher peak amplitudes without crashing.
# Frequency ramp kept from proven baseline.

import numpy as np

# ─────────────────────────────────────────────────────────────
# GAIT PARAMETERS
# ─────────────────────────────────────────────────────────────
FREQ_START = 2.18   # Hz — starting frequency (proven)
FREQ_END   = 2.25   # Hz — final frequency (proven)
RAMP_START = 2.0    # seconds — when to start ramping frequency
RAMP_END   = 3.0    # seconds — when frequency reaches FREQ_END

HIP_INIT  = 0.30    # rad — base hip angle
KNEE_INIT = -0.77   # rad — base knee angle

# Amplitude ramp: start small, grow to full over AMP_RAMP_END seconds
HIP_AMP_START  = 0.18   # rad — initial hip swing (smaller for smooth start)
HIP_AMP_END    = 0.28   # rad — final hip swing (bigger for more push)
KNEE_AMP_START = 0.15   # rad — initial knee flex
KNEE_AMP_END   = 0.23   # rad — final knee flex
AMP_RAMP_END   = 3.0    # seconds — when amplitude reaches full

KNEE_BIAS = -0.10   # rad — extra knee bend during stance

# Trot pattern: diagonal legs in phase (FL+RR), opposite pair in antiphase (FR+RL)
PHASE = np.array([0.0, np.pi, np.pi, 0.0])

# Knee peaks slightly after hip
KNEE_PHASE_OFFSET = -np.pi / 2

# Joint limits (from dog.xml)
HIP_MIN,  HIP_MAX  = -0.398,  0.998
KNEE_MIN, KNEE_MAX = -1.498, -0.102


def get_action(time, sensor_data):
    """Compute 8 joint targets with amplitude + frequency ramp."""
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

    # ── Amplitude ramp (linear from start to end over AMP_RAMP_END seconds) ──
    amp_frac = min(time / AMP_RAMP_END, 1.0)
    hip_amp  = HIP_AMP_START  + (HIP_AMP_END  - HIP_AMP_START)  * amp_frac
    knee_amp = KNEE_AMP_START + (KNEE_AMP_END - KNEE_AMP_START) * amp_frac

    targets = np.zeros(8)

    for leg in range(4):
        phi = phase_base + PHASE[leg]

        hip_target  = HIP_INIT + hip_amp * np.sin(phi)
        knee_target = KNEE_INIT + KNEE_BIAS + knee_amp * np.sin(2 * phi + KNEE_PHASE_OFFSET)

        # Clip to joint limits
        hip_target  = np.clip(hip_target,  HIP_MIN,  HIP_MAX)
        knee_target = np.clip(knee_target, KNEE_MIN, KNEE_MAX)

        targets[leg * 2]     = hip_target
        targets[leg * 2 + 1] = knee_target

    return targets

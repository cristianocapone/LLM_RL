# policy.py — Control policy for the dog robot.
# This is the ONLY file the agent modifies.
# It must expose: get_action(time, sensor_data) -> np.ndarray of 8 joint targets.
#
# Strategy: TIME-VARYING AMPLITUDE trot. Pure open-loop, no feedback.
# Insight: the best policy (exp 43) uses constant amplitude throughout,
# but the robot has more momentum in later seconds. By ramping HIP_AMP
# from 0.22 (safe startup) to 0.28 (powerful cruise), we can push harder
# in the second half without risking early instability.
# Frequency ramp stays identical to the best.

import numpy as np

# ─────────────────────────────────────────────────────────────
# GAIT PARAMETERS
# ─────────────────────────────────────────────────────────────
FREQ_START = 2.18   # Hz — starting frequency (proven)
FREQ_END   = 2.25   # Hz — same as best (don't push freq AND amplitude)
RAMP_START = 2.0    # seconds — when to start ramping frequency
RAMP_END   = 3.0    # seconds — when frequency reaches FREQ_END

HIP_INIT  = 0.30    # rad — base hip angle (proven)
KNEE_INIT = -0.77   # rad — base knee angle (proven)
KNEE_BIAS = -0.10   # rad — extra knee bend during stance (proven)

# Amplitude ramp: start conservative, end powerful
HIP_AMP_START  = 0.22   # rad — smaller steps during acceleration
HIP_AMP_END    = 0.28   # rad — bigger steps once robot has momentum
KNEE_AMP_START = 0.18   # rad — matching knee flex
KNEE_AMP_END   = 0.22   # rad — matching knee flex
AMP_RAMP_START = 1.5    # seconds — start ramping amplitude
AMP_RAMP_END   = 3.5    # seconds — full amplitude by this time

# Trot pattern: diagonal legs in phase (FL+RR), opposite pair in antiphase
PHASE = np.array([0.0, np.pi, np.pi, 0.0])

# Knee peaks slightly after hip
KNEE_PHASE_OFFSET = -np.pi / 2

# Joint limits (from dog.xml)
HIP_MIN,  HIP_MAX  = -0.398,  0.998
KNEE_MIN, KNEE_MAX = -1.498, -0.102


def get_action(time, sensor_data):
    """Compute 8 joint targets with time-varying stride amplitude."""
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

    # ── Amplitude ramp: smooth transition from conservative to powerful ──
    if time <= AMP_RAMP_START:
        amp_frac = 0.0
    elif time <= AMP_RAMP_END:
        amp_frac = (time - AMP_RAMP_START) / (AMP_RAMP_END - AMP_RAMP_START)
    else:
        amp_frac = 1.0

    hip_amp  = HIP_AMP_START  + (HIP_AMP_END  - HIP_AMP_START)  * amp_frac
    knee_amp = KNEE_AMP_START + (KNEE_AMP_END - KNEE_AMP_START) * amp_frac

    # ── Generate joint targets ────────────────────────────────────
    targets = np.zeros(8)

    for leg in range(4):
        phi = phase_base + PHASE[leg]

        hip_target  = HIP_INIT + hip_amp * np.sin(phi)
        knee_target = KNEE_INIT + KNEE_BIAS + knee_amp * np.sin(
            2 * phi + KNEE_PHASE_OFFSET
        )

        # Clip to joint limits
        hip_target  = np.clip(hip_target,  HIP_MIN,  HIP_MAX)
        knee_target = np.clip(knee_target, KNEE_MIN, KNEE_MAX)

        targets[leg * 2]     = hip_target
        targets[leg * 2 + 1] = knee_target

    return targets

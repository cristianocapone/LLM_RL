# policy.py — Control policy for the dog robot.
# This is the ONLY file the agent modifies.
# It must expose: get_action(time, sensor_data) -> np.ndarray of 8 joint targets.
#
# Strategy (iteration 107): initial crouch launch + baseline trot.
# For the first 0.5s, hold a deeper knee bend (storing elastic energy).
# Smoothly transition to normal trot, releasing stored energy as a
# "sprinter's start" burst. All trot params at proven baseline.

import numpy as np

# ─────────────────────────────────────────────────────────────
# GAIT PARAMETERS
# ─────────────────────────────────────────────────────────────
FREQ_START = 2.18   # Hz — starting frequency (proven)
FREQ_END   = 2.25   # Hz — final frequency (proven)
RAMP_START = 2.0    # seconds — proven ramp timing
RAMP_END   = 3.0    # seconds — proven ramp timing

HIP_INIT  = 0.30    # rad — base hip angle (proven)
KNEE_INIT = -0.77   # rad — base knee angle (proven)
HIP_AMP   = 0.25    # rad — hip swing amplitude (proven)
KNEE_AMP  = 0.20    # rad — knee flex amplitude (proven)
KNEE_BIAS = -0.10   # rad — extra knee bend during stance

# Launch phase: deeper crouch that fades out smoothly
LAUNCH_DURATION = 0.5   # seconds of crouch phase
CROUCH_DEPTH    = -0.15  # rad — extra knee bend during crouch

# Trot pattern: diagonal legs in phase (FL+RR), opposite pair in antiphase (FR+RL)
PHASE = np.array([0.0, np.pi, np.pi, 0.0])

# Knee peaks slightly after hip
KNEE_PHASE_OFFSET = -np.pi / 2

# Joint limits (from dog.xml)
HIP_MIN,  HIP_MAX  = -0.398,  0.998
KNEE_MIN, KNEE_MAX = -1.498, -0.102


def get_action(time, sensor_data):
    """Compute 8 joint targets with initial crouch launch."""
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

    # Smooth crouch factor: 1.0 at t=0, fades to 0.0 at t=LAUNCH_DURATION
    # Uses cosine fade for smoothness: (1 + cos(pi * t / dur)) / 2
    if time < LAUNCH_DURATION:
        crouch_factor = (1.0 + np.cos(np.pi * time / LAUNCH_DURATION)) / 2.0
    else:
        crouch_factor = 0.0

    targets = np.zeros(8)

    for leg in range(4):
        phi = phase_base + PHASE[leg]

        hip_target  = HIP_INIT + HIP_AMP * np.sin(phi)
        knee_target = KNEE_INIT + KNEE_BIAS + KNEE_AMP * np.sin(2 * phi + KNEE_PHASE_OFFSET)

        # Add crouch depth (fading out smoothly)
        knee_target += CROUCH_DEPTH * crouch_factor

        hip_target  = np.clip(hip_target,  HIP_MIN,  HIP_MAX)
        knee_target = np.clip(knee_target, KNEE_MIN, KNEE_MAX)

        targets[leg * 2]     = hip_target
        targets[leg * 2 + 1] = knee_target

    return targets

# policy.py — Control policy for the dog robot.
# This is the ONLY file the agent modifies.
# It must expose: get_action(time, sensor_data) -> np.ndarray of 8 joint targets.
#
# Strategy: best freq-ramped sinusoidal trot with smooth start transition.
# The settle phase uses [0.30, -0.80] for all joints, but our gait targets
# at t=0 are different (especially knees at ~-1.07). This causes a big
# transient. We blend from the init pose to gait targets over 0.3s.

import numpy as np

# ─────────────────────────────────────────────────────────────
# GAIT PARAMETERS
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

# Settle pose (from prepare.py) — what the robot holds before walking starts
SETTLE_HIP  = 0.30
SETTLE_KNEE = -0.80

# Blend duration: smoothly transition from settle pose to gait targets
BLEND_DURATION = 0.1  # seconds (was 0.3, shorter to lose less distance)


def get_action(time, sensor_data):
    """Compute 8 joint targets with smooth start blend + freq ramp."""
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

    # Blend factor: 0 at t=0, 1 at t=BLEND_DURATION
    # Uses smoothstep for jerk-free transition
    if time < BLEND_DURATION:
        t_norm = time / BLEND_DURATION
        blend = t_norm * t_norm * (3.0 - 2.0 * t_norm)  # smoothstep
    else:
        blend = 1.0

    targets = np.zeros(8)

    for leg in range(4):
        phi = phase_base + PHASE[leg]

        # Compute gait targets
        hip_gait  = HIP_INIT + HIP_AMP * np.sin(phi)
        knee_gait = KNEE_INIT + KNEE_BIAS + KNEE_AMP * np.sin(2 * phi + KNEE_PHASE_OFFSET)

        # Blend from settle pose to gait targets
        hip_target  = SETTLE_HIP  + blend * (hip_gait  - SETTLE_HIP)
        knee_target = SETTLE_KNEE + blend * (knee_gait - SETTLE_KNEE)

        hip_target  = np.clip(hip_target,  HIP_MIN,  HIP_MAX)
        knee_target = np.clip(knee_target, KNEE_MIN, KNEE_MAX)

        targets[leg * 2]     = hip_target
        targets[leg * 2 + 1] = knee_target

    return targets

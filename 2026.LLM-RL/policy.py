# policy.py — Control policy for the dog robot.
# This is the ONLY file the agent modifies.
# It must expose: get_action(time, sensor_data) -> np.ndarray of 8 joint targets.
#
# Strategy: ASYMMETRIC REAR-DRIVE TROT
# Rear legs have larger hip amplitude to act as primary propulsion.
# Front legs have smaller amplitude for stability.
# Amplitude ramps up over 1 second to avoid early instability.

import numpy as np

# ─────────────────────────────────────────────────────────────
# GAIT PARAMETERS
# ─────────────────────────────────────────────────────────────
FREQ = 2.20       # Hz — constant frequency

HIP_INIT  = 0.30  # rad — base hip angle
KNEE_INIT = -0.77 # rad — base knee angle
KNEE_BIAS = -0.10 # rad — extra knee bend during stance

# Asymmetric amplitudes: rear legs push harder
FRONT_HIP_AMP  = 0.22  # rad — front hip swing (smaller, for stability)
REAR_HIP_AMP   = 0.30  # rad — rear hip swing (larger, primary propulsion)
FRONT_KNEE_AMP = 0.18  # rad — front knee flex
REAR_KNEE_AMP  = 0.22  # rad — rear knee flex

# Startup ramp: amplitude goes from 0 to full over RAMP_DURATION seconds
RAMP_DURATION = 0.8  # seconds

# Trot pattern: diagonal legs in phase
PHASE = np.array([0.0, np.pi, np.pi, 0.0])
KNEE_PHASE_OFFSET = -np.pi / 2

# Joint limits (from dog.xml)
HIP_MIN,  HIP_MAX  = -0.398,  0.998
KNEE_MIN, KNEE_MAX = -1.498, -0.102


def get_action(time, sensor_data):
    """Compute 8 joint targets: asymmetric rear-drive trot with startup ramp."""
    TWO_PI = 2 * np.pi
    phase_base = TWO_PI * FREQ * time

    # Amplitude ramp: smoothly go from 0 to 1 over RAMP_DURATION
    # Uses smoothstep for jerk-free transition
    if time < RAMP_DURATION:
        t_norm = time / RAMP_DURATION
        amp_scale = t_norm * t_norm * (3.0 - 2.0 * t_norm)  # smoothstep
    else:
        amp_scale = 1.0

    targets = np.zeros(8)

    for leg in range(4):
        phi = phase_base + PHASE[leg]

        # Select amplitude based on front (0,1) vs rear (2,3) leg
        if leg < 2:
            hip_amp  = FRONT_HIP_AMP
            knee_amp = FRONT_KNEE_AMP
        else:
            hip_amp  = REAR_HIP_AMP
            knee_amp = REAR_KNEE_AMP

        # Apply startup ramp to amplitudes
        hip_target  = HIP_INIT + amp_scale * hip_amp * np.sin(phi)
        knee_target = KNEE_INIT + KNEE_BIAS + amp_scale * knee_amp * np.sin(2 * phi + KNEE_PHASE_OFFSET)

        # Clip to joint limits
        hip_target  = np.clip(hip_target,  HIP_MIN,  HIP_MAX)
        knee_target = np.clip(knee_target, KNEE_MIN, KNEE_MAX)

        targets[leg * 2]     = hip_target
        targets[leg * 2 + 1] = knee_target

    return targets

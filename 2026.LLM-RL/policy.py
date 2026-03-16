# policy.py — Control policy for the dog robot.
# This is the ONLY file the agent modifies.
# It must expose: get_action(time, sensor_data) -> np.ndarray of 8 joint targets.
#
# Strategy: differential front/rear legs. Rear legs get slightly more
# aggressive knee action for propulsion while front legs stay conservative.
# Also adds a slow startup ramp to avoid initial transient instability.

import numpy as np

# ─────────────────────────────────────────────────────────────
# GAIT PARAMETERS
# ─────────────────────────────────────────────────────────────
GAIT_FREQ = 2.15    # Hz — step frequency (optimized)
HIP_INIT  = 0.30    # rad — base hip angle
KNEE_INIT = -0.80   # rad — base knee angle
HIP_AMP   = 0.25    # rad — hip swing amplitude

# Knee parameters: front vs rear
KNEE_AMP_FRONT = 0.20    # rad — conservative knee flex for front legs
KNEE_AMP_REAR  = 0.22    # rad — slightly more knee flex for rear legs (propulsion)
KNEE_BIAS      = -0.10   # rad — extra knee bend during stance

# Trot pattern: diagonal legs in phase (FL+RR), opposite pair in antiphase (FR+RL)
PHASE = np.array([0.0, np.pi, np.pi, 0.0])  # per-leg hip phase offsets

# Knee peaks slightly after hip
KNEE_PHASE_OFFSET = -np.pi / 2

# Joint limits (from dog.xml)
HIP_MIN,  HIP_MAX  = -0.398,  0.998
KNEE_MIN, KNEE_MAX = -1.498, -0.102

# Startup ramp: smoothly increase amplitude over the first second
RAMP_DURATION = 1.0  # seconds

# Which legs are front vs rear: 0=FL, 1=FR, 2=RL, 3=RR
IS_REAR = [False, False, True, True]


def get_action(time, sensor_data):
    """Compute 8 joint targets with differential front/rear and startup ramp."""
    omega = 2 * np.pi * GAIT_FREQ
    targets = np.zeros(8)

    # Smooth startup ramp (0→1 over RAMP_DURATION seconds)
    ramp = min(1.0, time / RAMP_DURATION) if RAMP_DURATION > 0 else 1.0

    for leg in range(4):
        phi = omega * time + PHASE[leg]

        # Choose knee amplitude based on front/rear
        knee_amp = KNEE_AMP_REAR if IS_REAR[leg] else KNEE_AMP_FRONT

        hip_target  = HIP_INIT + ramp * HIP_AMP * np.sin(phi)
        knee_target = KNEE_INIT + KNEE_BIAS + ramp * knee_amp * np.sin(2 * phi + KNEE_PHASE_OFFSET)

        # Clip to joint limits
        hip_target  = np.clip(hip_target,  HIP_MIN,  HIP_MAX)
        knee_target = np.clip(knee_target, KNEE_MIN, KNEE_MAX)

        targets[leg * 2]     = hip_target
        targets[leg * 2 + 1] = knee_target

    return targets

# policy.py — Control policy for the dog robot.
# This is the ONLY file the agent modifies.
# It must expose: get_action(time, sensor_data) -> np.ndarray of 8 joint targets.
#
# Strategy: BOUND gait — front legs move together, rear legs together.
# This is the fastest natural quadruped gait (used in galloping).
# Perfect left-right symmetry: FL=FR, RL=RR (just phase-offset by π).

import numpy as np

# ─────────────────────────────────────────────────────────────
# GAIT PARAMETERS
# ─────────────────────────────────────────────────────────────
FREQ = 2.18        # Hz — constant frequency (proven stable base)

HIP_INIT  = 0.30   # rad — base hip angle
KNEE_INIT = -0.77  # rad — base knee angle
HIP_AMP   = 0.22   # rad — hip swing amplitude (conservative for new gait)
KNEE_AMP  = 0.18   # rad — knee flex amplitude (conservative)
KNEE_BIAS = -0.10  # rad — extra knee bend during stance

# BOUND pattern: front pair in phase, rear pair in phase, front-rear in antiphase
# FL=FR=0, RL=RR=π
PHASE = np.array([0.0, 0.0, np.pi, np.pi])
KNEE_PHASE_OFFSET = -np.pi / 2

# Joint limits (from dog.xml)
HIP_MIN,  HIP_MAX  = -0.398,  0.998
KNEE_MIN, KNEE_MAX = -1.498, -0.102


def get_action(time, sensor_data):
    """Compute 8 joint targets: bound gait (front/rear pairs)."""
    TWO_PI = 2 * np.pi
    phase_base = TWO_PI * FREQ * time

    targets = np.zeros(8)

    for leg in range(4):
        phi = phase_base + PHASE[leg]

        hip_target  = HIP_INIT + HIP_AMP * np.sin(phi)
        knee_target = KNEE_INIT + KNEE_BIAS + KNEE_AMP * np.sin(2 * phi + KNEE_PHASE_OFFSET)

        hip_target  = np.clip(hip_target,  HIP_MIN,  HIP_MAX)
        knee_target = np.clip(knee_target, KNEE_MIN, KNEE_MAX)

        targets[leg * 2]     = hip_target
        targets[leg * 2 + 1] = knee_target

    return targets

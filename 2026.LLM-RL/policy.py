# policy.py — Control policy for the dog robot.
# This is the ONLY file the agent modifiers.
# It must expose: get_action(time, sensor_data) -> np.ndarray of 8 joint targets.
#
# Strategy (iteration 109): PACE GAIT.
# Same-side legs move together: FL+RL in phase, FR+RR in phase.
# Pacing can be faster than trotting for some morphologies because it
# eliminates diagonal torque coupling. Using conservative params to
# avoid the roll instability that pacing is prone to.

import numpy as np

# ─────────────────────────────────────────────────────────────
# GAIT PARAMETERS
# ─────────────────────────────────────────────────────────────
FREQ = 2.00   # Hz — lower frequency for stability in new gait

HIP_INIT  = 0.30    # rad — base hip angle
KNEE_INIT = -0.77   # rad — base knee angle
HIP_AMP   = 0.22    # rad — slightly smaller hip swing for stability
KNEE_AMP  = 0.18    # rad — conservative knee flex
KNEE_BIAS = -0.10   # rad — extra knee bend during stance

# Pace pattern: same-side legs in phase
# FL and RL move together, FR and RR move together but in antiphase
PHASE = np.array([0.0, np.pi, 0.0, np.pi])  # [FL, FR, RL, RR]

# Knee peaks slightly after hip
KNEE_PHASE_OFFSET = -np.pi / 2

# Joint limits (from dog.xml)
HIP_MIN,  HIP_MAX  = -0.398,  0.998
KNEE_MIN, KNEE_MAX = -1.498, -0.102


def get_action(time, sensor_data):
    """Compute 8 joint targets with pace gait pattern."""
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

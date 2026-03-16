# policy.py — Control policy for the dog robot.
# This is the ONLY file the agent modifies.
# It must expose: get_action(time, sensor_data) -> np.ndarray of 8 joint targets.
#
# Strategy (iteration 164): phase bump 0.105 + second frequency ramp.
# Ramp 1: 2.18→2.25 Hz (t=2→3) — proven baseline
# Ramp 2: 2.25→2.28 Hz (t=5→6) — second boost at full momentum
# Phase bump at t=2.0 maintained.

import numpy as np

# ─────────────────────────────────────────────────────────────
# GAIT PARAMETERS
# ─────────────────────────────────────────────────────────────
FREQ_0     = 2.18   # Hz — starting frequency
FREQ_1     = 2.25   # Hz — after first ramp
FREQ_2     = 2.28   # Hz — after second ramp
RAMP1_START = 2.0   # first ramp start
RAMP1_END   = 3.0   # first ramp end
RAMP2_START = 5.0   # second ramp start
RAMP2_END   = 6.0   # second ramp end

HIP_INIT  = 0.30    # rad
KNEE_INIT = -0.77   # rad
HIP_AMP   = 0.25    # rad
KNEE_AMP  = 0.20    # rad
KNEE_BIAS = -0.10   # rad

# Phase bump at first ramp transition
PHASE_BUMP = 0.105  # rad

# Trot pattern
PHASE = np.array([0.0, np.pi, np.pi, 0.0])
KNEE_PHASE_OFFSET = -np.pi / 2

# Joint limits
HIP_MIN,  HIP_MAX  = -0.398,  0.998
KNEE_MIN, KNEE_MAX = -1.498, -0.102


def get_action(time, sensor_data):
    """Compute 8 joint targets with double frequency ramp + phase bump."""
    TWO_PI = 2 * np.pi

    if time <= RAMP1_START:
        # Constant at FREQ_0
        phase_base = TWO_PI * FREQ_0 * time
    elif time <= RAMP1_END:
        # First ramp: FREQ_0 → FREQ_1, with phase bump
        phase_at_r1_start = TWO_PI * FREQ_0 * RAMP1_START + PHASE_BUMP
        dt = time - RAMP1_START
        dur = RAMP1_END - RAMP1_START
        phase_base = phase_at_r1_start + TWO_PI * (FREQ_0 * dt + (FREQ_1 - FREQ_0) * dt**2 / (2 * dur))
    elif time <= RAMP2_START:
        # Constant at FREQ_1
        dur1 = RAMP1_END - RAMP1_START
        phase_at_r1_end = TWO_PI * (FREQ_0 * RAMP1_START + FREQ_0 * dur1 + (FREQ_1 - FREQ_0) * dur1 / 2) + PHASE_BUMP
        phase_base = phase_at_r1_end + TWO_PI * FREQ_1 * (time - RAMP1_END)
    elif time <= RAMP2_END:
        # Second ramp: FREQ_1 → FREQ_2
        dur1 = RAMP1_END - RAMP1_START
        phase_at_r1_end = TWO_PI * (FREQ_0 * RAMP1_START + FREQ_0 * dur1 + (FREQ_1 - FREQ_0) * dur1 / 2) + PHASE_BUMP
        phase_at_r2_start = phase_at_r1_end + TWO_PI * FREQ_1 * (RAMP2_START - RAMP1_END)
        dt = time - RAMP2_START
        dur2 = RAMP2_END - RAMP2_START
        phase_base = phase_at_r2_start + TWO_PI * (FREQ_1 * dt + (FREQ_2 - FREQ_1) * dt**2 / (2 * dur2))
    else:
        # Constant at FREQ_2
        dur1 = RAMP1_END - RAMP1_START
        phase_at_r1_end = TWO_PI * (FREQ_0 * RAMP1_START + FREQ_0 * dur1 + (FREQ_1 - FREQ_0) * dur1 / 2) + PHASE_BUMP
        phase_at_r2_start = phase_at_r1_end + TWO_PI * FREQ_1 * (RAMP2_START - RAMP1_END)
        dur2 = RAMP2_END - RAMP2_START
        phase_at_r2_end = phase_at_r2_start + TWO_PI * (FREQ_1 * dur2 + (FREQ_2 - FREQ_1) * dur2 / 2)
        phase_base = phase_at_r2_end + TWO_PI * FREQ_2 * (time - RAMP2_END)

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

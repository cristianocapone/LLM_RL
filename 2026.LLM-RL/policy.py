# policy.py — Control policy for the dog robot.
# This is the ONLY file the agent modifies.
# It must expose: get_action(time, sensor_data) -> np.ndarray of 8 joint targets.
#
# Strategy: two-stage frequency ramp for maximum forward distance.
# Stage 1: 2.18→2.25 Hz (2-3s) — proven safe acceleration
# Stage 2: 2.25→2.28 Hz (4-6s) — gentle push once at cruising speed

import numpy as np

# ─────────────────────────────────────────────────────────────
# GAIT PARAMETERS
# ─────────────────────────────────────────────────────────────
HIP_INIT  = 0.30    # rad — base hip angle
KNEE_INIT = -0.77   # rad — base knee angle
HIP_AMP   = 0.25    # rad — hip swing amplitude
KNEE_AMP  = 0.20    # rad — knee flex amplitude
KNEE_BIAS = -0.10   # rad — extra knee bend during stance

PHASE = np.array([0.0, np.pi, np.pi, 0.0])
KNEE_PHASE_OFFSET = -np.pi / 2

HIP_MIN,  HIP_MAX  = -0.398,  0.998
KNEE_MIN, KNEE_MAX = -1.498, -0.102

# Two-stage frequency ramp
# Stage 0: constant at F0
# Stage 1: ramp F0 → F1
# Stage 2: constant at F1 (settling)
# Stage 3: ramp F1 → F2
# Stage 4: constant at F2
F0 = 2.18   # Hz — initial frequency
F1 = 2.25   # Hz — after first ramp
F2 = 2.26   # Hz — after second ramp (was 2.28)
T1_START = 2.0   # first ramp start
T1_END   = 3.0   # first ramp end
T2_START = 4.0   # second ramp start
T2_END   = 6.0   # second ramp end


def _compute_phase(time):
    """Integrate time-varying frequency to get smooth phase."""
    TWO_PI = 2 * np.pi

    if time <= T1_START:
        return TWO_PI * F0 * time

    # Phase accumulated up to T1_START
    phase = TWO_PI * F0 * T1_START

    if time <= T1_END:
        dt = time - T1_START
        dur = T1_END - T1_START
        phase += TWO_PI * (F0 * dt + (F1 - F0) * dt**2 / (2 * dur))
        return phase

    # Phase through first ramp
    dur1 = T1_END - T1_START
    phase += TWO_PI * (F0 * dur1 + (F1 - F0) * dur1 / 2)

    if time <= T2_START:
        phase += TWO_PI * F1 * (time - T1_END)
        return phase

    # Phase through first constant region
    phase += TWO_PI * F1 * (T2_START - T1_END)

    if time <= T2_END:
        dt = time - T2_START
        dur = T2_END - T2_START
        phase += TWO_PI * (F1 * dt + (F2 - F1) * dt**2 / (2 * dur))
        return phase

    # Phase through second ramp
    dur2 = T2_END - T2_START
    phase += TWO_PI * (F1 * dur2 + (F2 - F1) * dur2 / 2)
    phase += TWO_PI * F2 * (time - T2_END)
    return phase


def get_action(time, sensor_data):
    """Compute 8 joint targets with two-stage frequency ramp."""
    phase_base = _compute_phase(time)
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

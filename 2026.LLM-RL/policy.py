# policy.py — Control policy for the dog robot.
# This is the ONLY file the agent modifies.
# It must expose: get_action(time, sensor_data) -> np.ndarray of 8 joint targets.
#
# Strategy (iteration 106): toe-off push.
# Add an extra knee extension at the end of stance phase (when hip is
# near maximum backward angle). This mimics the "toe-off" push that
# animals use for extra propulsion. All base params at proven values.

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
KNEE_BIAS = -0.10   # rad — extra knee bend during stance (proven)

# Toe-off parameters
# When sin(phi) < TOE_OFF_THRESHOLD, apply extra knee extension
TOE_OFF_THRESHOLD = -0.7   # near end of backward push
TOE_OFF_BOOST     = 0.05   # rad — extra knee extension (less negative)

# Trot pattern: diagonal legs in phase (FL+RR), opposite pair in antiphase (FR+RL)
PHASE = np.array([0.0, np.pi, np.pi, 0.0])

# Knee peaks slightly after hip
KNEE_PHASE_OFFSET = -np.pi / 2

# Joint limits (from dog.xml)
HIP_MIN,  HIP_MAX  = -0.398,  0.998
KNEE_MIN, KNEE_MAX = -1.498, -0.102


def get_action(time, sensor_data):
    """Compute 8 joint targets with toe-off push during late stance."""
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

    targets = np.zeros(8)

    for leg in range(4):
        phi = phase_base + PHASE[leg]

        hip_target  = HIP_INIT + HIP_AMP * np.sin(phi)

        # Base knee motion
        knee_target = KNEE_INIT + KNEE_BIAS + KNEE_AMP * np.sin(2 * phi + KNEE_PHASE_OFFSET)

        # Toe-off: extra knee extension when hip is in late stance phase
        if np.sin(phi) < TOE_OFF_THRESHOLD:
            knee_target += TOE_OFF_BOOST  # extend knee (less negative)

        hip_target  = np.clip(hip_target,  HIP_MIN,  HIP_MAX)
        knee_target = np.clip(knee_target, KNEE_MIN, KNEE_MAX)

        targets[leg * 2]     = hip_target
        targets[leg * 2 + 1] = knee_target

    return targets

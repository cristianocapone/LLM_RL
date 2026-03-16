# policy.py — Control policy for the dog robot.
# This is the ONLY file the agent modifies.
# It must expose: get_action(time, sensor_data) -> np.ndarray of 8 joint targets.
#
# Strategy (iteration 172): random multi-perturbation.
# Base: bump 0.105 + KNEE_AMP_POST 0.205 (best at 1.1270).
# Add random micro-perturbations: FREQ_START +0.002, RAMP_START +0.01,
# KNEE_BIAS +0.002. Searching for correlated improvements.

import numpy as np

FREQ_START = 2.182  # Hz — +0.002
FREQ_END   = 2.25   # Hz
RAMP_START = 2.01   # seconds — +0.01
RAMP_END   = 3.0    # seconds

HIP_INIT  = 0.30    # rad
KNEE_INIT = -0.77   # rad
HIP_AMP   = 0.25    # rad
KNEE_AMP_BASE = 0.20
KNEE_AMP_POST = 0.205
KNEE_BIAS = -0.098  # rad — +0.002

PHASE_BUMP = 0.105

PHASE = np.array([0.0, np.pi, np.pi, 0.0])
KNEE_PHASE_OFFSET = -np.pi / 2
HIP_MIN,  HIP_MAX  = -0.398,  0.998
KNEE_MIN, KNEE_MAX = -1.498, -0.102


def get_action(time, sensor_data):
    TWO_PI = 2 * np.pi
    if time <= RAMP_START:
        phase_base = TWO_PI * FREQ_START * time
    elif time <= RAMP_END:
        phase_at_ramp_start = TWO_PI * FREQ_START * RAMP_START + PHASE_BUMP
        dt = time - RAMP_START
        ramp_dur = RAMP_END - RAMP_START
        phase_base = phase_at_ramp_start + TWO_PI * (FREQ_START * dt + (FREQ_END - FREQ_START) * dt**2 / (2 * ramp_dur))
    else:
        ramp_dur = RAMP_END - RAMP_START
        phase_at_ramp_end = TWO_PI * (FREQ_START * RAMP_START + FREQ_START * ramp_dur + (FREQ_END - FREQ_START) * ramp_dur / 2) + PHASE_BUMP
        phase_base = phase_at_ramp_end + TWO_PI * FREQ_END * (time - RAMP_END)

    knee_amp = KNEE_AMP_POST if time > RAMP_END else KNEE_AMP_BASE
    targets = np.zeros(8)
    for leg in range(4):
        phi = phase_base + PHASE[leg]
        hip_target  = HIP_INIT + HIP_AMP * np.sin(phi)
        knee_target = KNEE_INIT + KNEE_BIAS + knee_amp * np.sin(2 * phi + KNEE_PHASE_OFFSET)
        targets[leg * 2]     = np.clip(hip_target, HIP_MIN, HIP_MAX)
        targets[leg * 2 + 1] = np.clip(knee_target, KNEE_MIN, KNEE_MAX)
    return targets

# policy.py — Control policy for the dog robot.
# This is the ONLY file the agent modifies.
# It must expose: get_action(time, sensor_data) -> np.ndarray of 8 joint targets.
#
# Strategy (iteration 102): clipped sine (trapezoidal) hip waveform.
# Uses clip(1.5*sin(phi), -1, 1) to create flat plateaus at peak extension
# and peak flexion. This gives the hip more TIME at full push and full
# clearance positions, vs the sinusoidal which only passes through peaks.
# Knee uses normal sine. Frequency ramp at proven baseline.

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

# Clipping factor: 1.5 means sin is scaled up then clipped to [-1,1]
# This creates flat plateaus at the peaks (~1/3 of cycle at max/min)
CLIP_FACTOR = 1.5

# Trot pattern: diagonal legs in phase (FL+RR), opposite pair in antiphase (FR+RL)
PHASE = np.array([0.0, np.pi, np.pi, 0.0])

# Knee peaks slightly after hip
KNEE_PHASE_OFFSET = -np.pi / 2

# Joint limits (from dog.xml)
HIP_MIN,  HIP_MAX  = -0.398,  0.998
KNEE_MIN, KNEE_MAX = -1.498, -0.102


def get_action(time, sensor_data):
    """Compute 8 joint targets with clipped-sine (trapezoidal) hip motion."""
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

        # Clipped sine for hip: flat peaks at full extension/flexion
        hip_wave = np.clip(CLIP_FACTOR * np.sin(phi), -1.0, 1.0)
        hip_target = HIP_INIT + HIP_AMP * hip_wave

        # Normal sine for knee (keeps smooth knee motion)
        knee_target = KNEE_INIT + KNEE_BIAS + KNEE_AMP * np.sin(2 * phi + KNEE_PHASE_OFFSET)

        hip_target  = np.clip(hip_target,  HIP_MIN,  HIP_MAX)
        knee_target = np.clip(knee_target, KNEE_MIN, KNEE_MAX)

        targets[leg * 2]     = hip_target
        targets[leg * 2 + 1] = knee_target

    return targets

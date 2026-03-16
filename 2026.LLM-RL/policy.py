# policy.py — Control policy for the dog robot.
# This is the ONLY file the agent modifies.
# It must expose: get_action(time, sensor_data) -> np.ndarray of 8 joint targets.
#
# Strategy: optimized sinusoidal trot. Starts at 2.18 Hz (proven stable),
# then ramps to 2.22 Hz after 2 seconds when robot has momentum.
# Phase is computed via frequency integration for smooth transitions.

import numpy as np

# ─────────────────────────────────────────────────────────────
# GAIT PARAMETERS
# ─────────────────────────────────────────────────────────────
FREQ_START = 2.18   # Hz — starting frequency (our best constant freq)
FREQ_END   = 2.25   # Hz — final frequency (optimized)
RAMP_START = 2.0    # seconds — when to start ramping frequency (optimized)
RAMP_END   = 3.0    # seconds — when frequency reaches FREQ_END (was 4.0)

HIP_INIT  = 0.30    # rad — base hip angle
KNEE_INIT = -0.77   # rad — base knee angle (optimized)
HIP_AMP   = 0.25    # rad — hip swing amplitude
KNEE_AMP  = 0.20    # rad — knee flex amplitude
KNEE_BIAS = -0.10   # rad — extra knee bend during stance

# 1x-freq knee modulation: adds asymmetry between protraction and retraction.
# During forward swing (sin(phi)>0): knee slightly more extended (longer reach).
# During backward push (sin(phi)<0): knee slightly more flexed (stronger push).
KNEE_1X_AMP = 0.04  # rad — small 1x modulation on top of the 2x oscillation

# Trot pattern: diagonal legs in phase (FL+RR), opposite pair in antiphase (FR+RL)
PHASE = np.array([0.0, np.pi, np.pi, 0.0])  # per-leg hip phase offsets

# Knee peaks slightly after hip
KNEE_PHASE_OFFSET = -np.pi / 2

# Joint limits (from dog.xml)
HIP_MIN,  HIP_MAX  = -0.398,  0.998
KNEE_MIN, KNEE_MAX = -1.498, -0.102


def get_action(time, sensor_data):
    """Compute 8 joint targets with delayed frequency ramp."""
    # Compute phase by integrating the time-varying frequency
    # Three regions: constant at FREQ_START, linear ramp, constant at FREQ_END
    TWO_PI = 2 * np.pi

    if time <= RAMP_START:
        # Constant frequency region
        phase_base = TWO_PI * FREQ_START * time
    elif time <= RAMP_END:
        # Phase up to ramp start
        phase_at_ramp_start = TWO_PI * FREQ_START * RAMP_START
        # Ramp region: linear interpolation from FREQ_START to FREQ_END
        dt = time - RAMP_START
        ramp_dur = RAMP_END - RAMP_START
        # Integral of linearly varying freq: f0*dt + (f1-f0)*dt²/(2*ramp_dur)
        phase_base = phase_at_ramp_start + TWO_PI * (FREQ_START * dt + (FREQ_END - FREQ_START) * dt**2 / (2 * ramp_dur))
    else:
        # Phase up to ramp end
        ramp_dur = RAMP_END - RAMP_START
        phase_at_ramp_end = TWO_PI * (FREQ_START * RAMP_START + FREQ_START * ramp_dur + (FREQ_END - FREQ_START) * ramp_dur / 2)
        # Constant frequency region
        phase_base = phase_at_ramp_end + TWO_PI * FREQ_END * (time - RAMP_END)

    targets = np.zeros(8)

    for leg in range(4):
        phi = phase_base + PHASE[leg]

        hip_target  = HIP_INIT + HIP_AMP * np.sin(phi)
        knee_target = (KNEE_INIT + KNEE_BIAS
                       + KNEE_AMP * np.sin(2 * phi + KNEE_PHASE_OFFSET)
                       + KNEE_1X_AMP * np.sin(phi))  # 1x modulation

        # Clip to joint limits
        hip_target  = np.clip(hip_target,  HIP_MIN,  HIP_MAX)
        knee_target = np.clip(knee_target, KNEE_MIN, KNEE_MAX)

        targets[leg * 2]     = hip_target
        targets[leg * 2 + 1] = knee_target

    return targets

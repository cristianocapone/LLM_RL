# policy.py — Control policy for the dog robot.
# This is the ONLY file the agent modifies.
# It must expose: get_action(time, sensor_data) -> np.ndarray of 8 joint targets.
#
# Strategy: optimized sinusoidal trot with smooth startup ramp and
# time-varying frequency (2.15→2.20 Hz) to build momentum gradually.

import numpy as np

# ─────────────────────────────────────────────────────────────
# GAIT PARAMETERS
# ─────────────────────────────────────────────────────────────
FREQ_START = 2.15   # Hz — starting frequency
FREQ_END   = 2.20   # Hz — final frequency (reached at RAMP_END)
RAMP_END   = 4.0    # seconds — when frequency reaches FREQ_END

HIP_INIT  = 0.30    # rad — base hip angle
KNEE_INIT = -0.77   # rad — base knee angle (optimized)
HIP_AMP   = 0.25    # rad — hip swing amplitude
KNEE_AMP  = 0.20    # rad — knee flex amplitude
KNEE_BIAS = -0.10   # rad — extra knee bend during stance

# Trot pattern: diagonal legs in phase (FL+RR), opposite pair in antiphase (FR+RL)
PHASE = np.array([0.0, np.pi, np.pi, 0.0])  # per-leg hip phase offsets

# Knee peaks slightly after hip
KNEE_PHASE_OFFSET = -np.pi / 2

# Joint limits (from dog.xml)
HIP_MIN,  HIP_MAX  = -0.398,  0.998
KNEE_MIN, KNEE_MAX = -1.498, -0.102

# Smooth amplitude startup over first 0.5s
AMP_RAMP_DURATION = 0.5  # seconds


def get_action(time, sensor_data):
    """Compute 8 joint targets with time-varying frequency and startup ramp.

    The frequency linearly increases from FREQ_START to FREQ_END over RAMP_END seconds.
    The amplitude ramps from 0 to full over AMP_RAMP_DURATION seconds.
    We integrate the instantaneous frequency to get the correct phase (not just freq*time).
    """
    # Amplitude ramp: 0→1 over first AMP_RAMP_DURATION seconds
    amp_scale = min(1.0, time / AMP_RAMP_DURATION) if AMP_RAMP_DURATION > 0 else 1.0

    # Time-varying frequency: linear ramp from FREQ_START to FREQ_END
    t_frac = min(1.0, time / RAMP_END) if RAMP_END > 0 else 1.0
    freq = FREQ_START + (FREQ_END - FREQ_START) * t_frac

    # Phase is the integral of angular frequency: ∫2πf(t)dt
    # For linear f(t) = f0 + (f1-f0)*t/T, integral = 2π*(f0*t + (f1-f0)*t²/(2*T))
    if time <= RAMP_END:
        phase_base = 2 * np.pi * (FREQ_START * time + (FREQ_END - FREQ_START) * time**2 / (2 * RAMP_END))
    else:
        # After ramp: full phase at ramp end + constant freq phase
        phase_at_ramp_end = 2 * np.pi * (FREQ_START * RAMP_END + (FREQ_END - FREQ_START) * RAMP_END / 2)
        phase_base = phase_at_ramp_end + 2 * np.pi * FREQ_END * (time - RAMP_END)

    targets = np.zeros(8)

    for leg in range(4):
        phi = phase_base + PHASE[leg]

        hip_target  = HIP_INIT + amp_scale * HIP_AMP * np.sin(phi)
        knee_target = KNEE_INIT + KNEE_BIAS + amp_scale * KNEE_AMP * np.sin(2 * phi + KNEE_PHASE_OFFSET)

        # Clip to joint limits
        hip_target  = np.clip(hip_target,  HIP_MIN,  HIP_MAX)
        knee_target = np.clip(knee_target, KNEE_MIN, KNEE_MAX)

        targets[leg * 2]     = hip_target
        targets[leg * 2 + 1] = knee_target

    return targets

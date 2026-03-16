# policy.py — Control policy for the dog robot.
# This is the ONLY file the agent modifies.
# It must expose: get_action(time, sensor_data) -> np.ndarray of 8 joint targets.
#
# Strategy (iteration 92): Asymmetric duty cycle trot via phase distortion.
# Uses phi_distorted = phi + k*sin(phi) to make stance longer than swing.
# This gives the robot more ground contact time for pushing, like real animals.
# Base parameters kept close to the proven best (conservative).

import numpy as np

# ─────────────────────────────────────────────────────────────
# GAIT PARAMETERS
# ─────────────────────────────────────────────────────────────
FREQ_START = 2.18   # Hz — proven stable starting frequency
FREQ_END   = 2.25   # Hz — proven final frequency
RAMP_START = 2.0    # seconds — when to start ramping frequency
RAMP_END   = 3.0    # seconds — when frequency reaches FREQ_END

HIP_INIT  = 0.30    # rad — base hip angle (proven best)
KNEE_INIT = -0.77   # rad — base knee angle (optimized)
HIP_AMP   = 0.25    # rad — hip swing amplitude
KNEE_AMP  = 0.20    # rad — knee flex amplitude
KNEE_BIAS = -0.10   # rad — extra knee bend during stance

# Phase distortion: positive k means stance (pushing) phase is longer
# k=0.30 gives roughly 60/40 stance/swing duty cycle
DUTY_DISTORTION = 0.30

# Trot pattern: diagonal legs in phase (FL+RR), opposite pair in antiphase (FR+RL)
PHASE = np.array([0.0, np.pi, np.pi, 0.0])  # per-leg hip phase offsets

# Knee peaks slightly after hip
KNEE_PHASE_OFFSET = -np.pi / 2

# Joint limits (from dog.xml)
HIP_MIN,  HIP_MAX  = -0.398,  0.998
KNEE_MIN, KNEE_MAX = -1.498, -0.102


def get_action(time, sensor_data):
    """Compute 8 joint targets with asymmetric duty cycle trot."""
    TWO_PI = 2 * np.pi

    # ── Phase computation (integrate time-varying frequency) ──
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

        # Distort the phase to create asymmetric duty cycle
        # phi + k*sin(phi) slows down when sin is positive (stance=longer)
        # and speeds up when sin is negative (swing=shorter)
        phi_d = phi + DUTY_DISTORTION * np.sin(phi)

        hip_target  = HIP_INIT + HIP_AMP * np.sin(phi_d)
        knee_target = KNEE_INIT + KNEE_BIAS + KNEE_AMP * np.sin(2 * phi_d + KNEE_PHASE_OFFSET)

        # Clip to joint limits
        hip_target  = np.clip(hip_target,  HIP_MIN,  HIP_MAX)
        knee_target = np.clip(knee_target, KNEE_MIN, KNEE_MAX)

        targets[leg * 2]     = hip_target
        targets[leg * 2 + 1] = knee_target

    return targets

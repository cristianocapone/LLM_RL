# policy.py — Control policy for the dog robot.
# This is the ONLY file the agent modifies.
# It must expose: get_action(time, sensor_data) -> np.ndarray of 8 joint targets.
#
# Strategy: best sinusoidal trot with freq ramp + joint velocity damping.
# The damping term subtracts a small fraction of joint velocity from the target,
# which is equivalent to boosting the PD controller's derivative gain.
# This should improve trajectory tracking and allow pushing parameters harder.

import numpy as np

# ─────────────────────────────────────────────────────────────
# GAIT PARAMETERS (best known config: 1.1012 m)
# ─────────────────────────────────────────────────────────────
FREQ_START = 2.18   # Hz — starting frequency
FREQ_END   = 2.25   # Hz — final frequency (optimized)
RAMP_START = 2.0    # seconds — when to start ramping
RAMP_END   = 3.0    # seconds — when ramp finishes

HIP_INIT  = 0.30    # rad — base hip angle
KNEE_INIT = -0.77   # rad — base knee angle (optimized)
HIP_AMP   = 0.25    # rad — hip swing amplitude
KNEE_AMP  = 0.20    # rad — knee flex amplitude
KNEE_BIAS = -0.10   # rad — extra knee bend during stance

# Trot pattern
PHASE = np.array([0.0, np.pi, np.pi, 0.0])
KNEE_PHASE_OFFSET = -np.pi / 2

# Joint limits (from dog.xml)
HIP_MIN,  HIP_MAX  = -0.398,  0.998
KNEE_MIN, KNEE_MAX = -1.498, -0.102

# Velocity damping — subtract k * joint_vel from target position
# Small values (0.005-0.01) act like extra derivative gain
VEL_DAMP = 0.005


def get_action(time, sensor_data):
    """Compute 8 joint targets with freq ramp and velocity damping."""
    TWO_PI = 2 * np.pi

    # Compute phase by integrating time-varying frequency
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

    # Read joint velocities for damping
    joint_vel = sensor_data["joint_vel"]  # shape (8,)

    targets = np.zeros(8)

    for leg in range(4):
        phi = phase_base + PHASE[leg]

        hip_target  = HIP_INIT + HIP_AMP * np.sin(phi)
        knee_target = KNEE_INIT + KNEE_BIAS + KNEE_AMP * np.sin(2 * phi + KNEE_PHASE_OFFSET)

        # Apply velocity damping (reduces overshoot)
        hip_idx  = leg * 2
        knee_idx = leg * 2 + 1
        hip_target  -= VEL_DAMP * joint_vel[hip_idx]
        knee_target -= VEL_DAMP * joint_vel[knee_idx]

        # Clip to joint limits
        hip_target  = np.clip(hip_target,  HIP_MIN,  HIP_MAX)
        knee_target = np.clip(knee_target, KNEE_MIN, KNEE_MAX)

        targets[hip_idx]  = hip_target
        targets[knee_idx] = knee_target

    return targets

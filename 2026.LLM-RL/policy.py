# policy.py — Control policy for the dog robot.
# This is the ONLY file the agent modifies.
# It must expose: get_action(time, sensor_data) -> np.ndarray of 8 joint targets.
#
# Strategy: best sinusoidal trot with freq ramp + velocity feedforward.
# The feedforward adds desired_velocity * k to the position target,
# which pre-compensates for PD controller lag. This lets joints track
# the desired trajectory more accurately at higher frequencies.

import numpy as np

# ─────────────────────────────────────────────────────────────
# GAIT PARAMETERS (best known config: 1.1012 m)
# ─────────────────────────────────────────────────────────────
FREQ_START = 2.18   # Hz — starting frequency
FREQ_END   = 2.25   # Hz — final frequency
RAMP_START = 2.0    # seconds — when to start ramping
RAMP_END   = 3.0    # seconds — when ramp finishes

HIP_INIT  = 0.30    # rad — base hip angle
KNEE_INIT = -0.77   # rad — base knee angle
HIP_AMP   = 0.25    # rad — hip swing amplitude
KNEE_AMP  = 0.20    # rad — knee flex amplitude
KNEE_BIAS = -0.10   # rad — extra knee bend during stance

PHASE = np.array([0.0, np.pi, np.pi, 0.0])
KNEE_PHASE_OFFSET = -np.pi / 2

HIP_MIN,  HIP_MAX  = -0.398,  0.998
KNEE_MIN, KNEE_MAX = -1.498, -0.102

# Feedforward gain: adds desired_velocity * k to position target
# This anticipates where the joint needs to go, compensating for PD lag
VEL_FF = 0.005  # seconds (like a lead time)


def get_action(time, sensor_data):
    """Compute 8 joint targets with freq ramp and velocity feedforward."""
    TWO_PI = 2 * np.pi

    # Compute instantaneous frequency and phase
    if time <= RAMP_START:
        freq = FREQ_START
        phase_base = TWO_PI * FREQ_START * time
    elif time <= RAMP_END:
        dt = time - RAMP_START
        ramp_dur = RAMP_END - RAMP_START
        frac = dt / ramp_dur
        freq = FREQ_START + (FREQ_END - FREQ_START) * frac
        phase_at_ramp_start = TWO_PI * FREQ_START * RAMP_START
        phase_base = phase_at_ramp_start + TWO_PI * (FREQ_START * dt + (FREQ_END - FREQ_START) * dt**2 / (2 * ramp_dur))
    else:
        freq = FREQ_END
        ramp_dur = RAMP_END - RAMP_START
        phase_at_ramp_end = TWO_PI * (FREQ_START * RAMP_START + FREQ_START * ramp_dur + (FREQ_END - FREQ_START) * ramp_dur / 2)
        phase_base = phase_at_ramp_end + TWO_PI * FREQ_END * (time - RAMP_END)

    omega = TWO_PI * freq  # current angular frequency

    targets = np.zeros(8)

    for leg in range(4):
        phi = phase_base + PHASE[leg]

        # Position targets
        hip_target  = HIP_INIT + HIP_AMP * np.sin(phi)
        knee_target = KNEE_INIT + KNEE_BIAS + KNEE_AMP * np.sin(2 * phi + KNEE_PHASE_OFFSET)

        # Velocity feedforward: desired velocity of the sinusoidal trajectory
        hip_vel_desired  = HIP_AMP * omega * np.cos(phi)
        knee_vel_desired = KNEE_AMP * 2 * omega * np.cos(2 * phi + KNEE_PHASE_OFFSET)

        hip_target  += VEL_FF * hip_vel_desired
        knee_target += VEL_FF * knee_vel_desired

        # Clip to joint limits
        hip_target  = np.clip(hip_target,  HIP_MIN,  HIP_MAX)
        knee_target = np.clip(knee_target, KNEE_MIN, KNEE_MAX)

        targets[leg * 2]     = hip_target
        targets[leg * 2 + 1] = knee_target

    return targets

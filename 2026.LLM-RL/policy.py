# policy.py — Control policy for the dog robot.
# This is the ONLY file the agent modifies.
# It must expose: get_action(time, sensor_data) -> np.ndarray of 8 joint targets.
#
# Strategy (iteration 110): state machine trot with 60/40 duty cycle.
# Instead of sinusoidal motion, explicitly define stance and swing targets
# with cosine blending. Stance phase is 60% of cycle (more push time),
# swing phase is 40% (fast leg recovery). Trot phasing preserved.

import numpy as np

# ─────────────────────────────────────────────────────────────
# GAIT PARAMETERS
# ─────────────────────────────────────────────────────────────
FREQ = 2.18   # Hz — gait frequency

# Stance targets: hip pushed back, knee extended for ground push
STANCE_HIP  = 0.08   # rad — hip in rear position during push
STANCE_KNEE = -0.85  # rad — knee more extended during push

# Swing targets: hip forward, knee flexed for clearance
SWING_HIP  = 0.52    # rad — hip in forward position during swing
SWING_KNEE = -0.65   # rad — knee flexed for clearance

# Duty cycle: fraction of cycle spent in stance (0.5 = symmetric)
DUTY_CYCLE = 0.60    # 60% stance, 40% swing

# Transition blending time as fraction of the shorter phase
BLEND_FRAC = 0.25    # 25% of phase duration used for blending

# Trot pattern: diagonal legs in phase (FL+RR), opposite pair in antiphase (FR+RL)
PHASE_OFFSET = np.array([0.0, 0.5, 0.5, 0.0])  # fraction of cycle [FL, FR, RL, RR]

# Joint limits (from dog.xml)
HIP_MIN,  HIP_MAX  = -0.398,  0.998
KNEE_MIN, KNEE_MAX = -1.498, -0.102


def smooth_step(x):
    """Smoothstep function: 0 at x<=0, 1 at x>=1, smooth in between."""
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def get_action(time, sensor_data):
    """Compute 8 joint targets using state machine with duty cycle."""
    period = 1.0 / FREQ
    stance_dur = DUTY_CYCLE * period
    swing_dur  = (1.0 - DUTY_CYCLE) * period

    # Blend duration: based on the shorter phase
    blend_dur = BLEND_FRAC * min(stance_dur, swing_dur)

    targets = np.zeros(8)

    for leg in range(4):
        # Compute phase within cycle for this leg (0 to period)
        leg_time = (time + PHASE_OFFSET[leg] * period) % period

        # Determine phase and blend factor
        if leg_time < stance_dur - blend_dur:
            # Pure stance
            hip_target  = STANCE_HIP
            knee_target = STANCE_KNEE
        elif leg_time < stance_dur:
            # Blending from stance to swing
            blend = smooth_step((leg_time - (stance_dur - blend_dur)) / blend_dur)
            hip_target  = STANCE_HIP  + blend * (SWING_HIP  - STANCE_HIP)
            knee_target = STANCE_KNEE + blend * (SWING_KNEE - STANCE_KNEE)
        elif leg_time < stance_dur + swing_dur - blend_dur:
            # Pure swing
            hip_target  = SWING_HIP
            knee_target = SWING_KNEE
        else:
            # Blending from swing to stance
            blend = smooth_step((leg_time - (stance_dur + swing_dur - blend_dur)) / blend_dur)
            hip_target  = SWING_HIP  + blend * (STANCE_HIP  - SWING_HIP)
            knee_target = SWING_KNEE + blend * (STANCE_KNEE - SWING_KNEE)

        # Clip to joint limits
        hip_target  = np.clip(hip_target,  HIP_MIN,  HIP_MAX)
        knee_target = np.clip(knee_target, KNEE_MIN, KNEE_MAX)

        targets[leg * 2]     = hip_target
        targets[leg * 2 + 1] = knee_target

    return targets

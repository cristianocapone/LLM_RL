# policy.py — Control policy for the dog robot.
# This is the ONLY file the agent modifies.
# It must expose: get_action(time, sensor_data) -> np.ndarray of 8 joint targets.
#
# Strategy: sinusoidal trot with contact-based stance/swing hip bias.
# During stance (foot on ground), bias the hip backward for push-off.
# During swing (foot in air), no extra bias — let the sinusoid handle recovery.
# This creates asymmetric motion for more net forward thrust.

import numpy as np

# ─────────────────────────────────────────────────────────────
# GAIT PARAMETERS (best known: 2.15 Hz + baseline amplitudes)
# ─────────────────────────────────────────────────────────────
GAIT_FREQ = 2.15    # Hz — step frequency
HIP_INIT  = 0.30    # rad — base hip angle
KNEE_INIT = -0.80   # rad — base knee angle
HIP_AMP   = 0.25    # rad — hip swing amplitude
KNEE_AMP  = 0.20    # rad — knee flex amplitude
KNEE_BIAS = -0.10   # rad — extra knee bend during stance

# Trot pattern: diagonal legs in phase (FL+RR), opposite pair in antiphase (FR+RL)
PHASE = np.array([0.0, np.pi, np.pi, 0.0])  # per-leg hip phase offsets

# Knee peaks slightly after hip (restored to original value)
KNEE_PHASE_OFFSET = -np.pi / 2

# Joint limits (from dog.xml)
HIP_MIN,  HIP_MAX  = -0.398,  0.998
KNEE_MIN, KNEE_MAX = -1.498, -0.102

# ─────────────────────────────────────────────────────────────
# CONTACT-BASED HIP BIAS
# ─────────────────────────────────────────────────────────────
# When a foot is on the ground, push the hip backward (reduce angle) for thrust.
# foot_contacts order: [FL, FR, RL, RR], mapped to legs [0, 1, 2, 3]
CONTACT_THRESHOLD = 0.1  # force threshold to detect ground contact
STANCE_HIP_BIAS = -0.03  # rad — small backward bias during stance


def get_action(time, sensor_data):
    """Compute 8 joint targets with stance-phase hip bias for propulsion."""
    omega = 2 * np.pi * GAIT_FREQ
    targets = np.zeros(8)

    # foot_contacts: [FL, FR, RL, RR] — maps to leg indices [0, 1, 2, 3]
    contacts = sensor_data["foot_contacts"]

    for leg in range(4):
        phi = omega * time + PHASE[leg]

        hip_target  = HIP_INIT + HIP_AMP * np.sin(phi)
        knee_target = KNEE_INIT + KNEE_BIAS + KNEE_AMP * np.sin(2 * phi + KNEE_PHASE_OFFSET)

        # Add backward hip bias during stance (foot on ground)
        if contacts[leg] > CONTACT_THRESHOLD:
            hip_target += STANCE_HIP_BIAS

        # Clip to joint limits
        hip_target  = np.clip(hip_target,  HIP_MIN,  HIP_MAX)
        knee_target = np.clip(knee_target, KNEE_MIN, KNEE_MAX)

        targets[leg * 2]     = hip_target
        targets[leg * 2 + 1] = knee_target

    return targets

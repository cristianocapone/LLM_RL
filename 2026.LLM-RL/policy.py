# policy.py — Control policy for the dog robot.
# This is the ONLY file the agent modifies.
# It must expose: get_action(time, sensor_data) -> np.ndarray of 8 joint targets.
#
# Strategy: FEEDBACK TROT — sinusoidal base gait + sensor feedback.
# Uses foot contacts to boost hip thrust during stance (push-off),
# and pitch feedback to maintain stability.

import numpy as np

# ─────────────────────────────────────────────────────────────
# BASE GAIT PARAMETERS (from best run: experiment 43)
# ─────────────────────────────────────────────────────────────
FREQ = 2.20       # Hz — constant frequency (simpler than ramp)
HIP_INIT  = 0.30  # rad — base hip angle
KNEE_INIT = -0.77 # rad — base knee angle
HIP_AMP   = 0.28  # rad — hip swing amplitude (slightly larger than 0.25)
KNEE_AMP  = 0.20  # rad — knee flex amplitude
KNEE_BIAS = -0.10 # rad — extra knee bend during stance

# Trot pattern: diagonal legs in phase
PHASE = np.array([0.0, np.pi, np.pi, 0.0])
KNEE_PHASE_OFFSET = -np.pi / 2

# Joint limits (from dog.xml)
HIP_MIN,  HIP_MAX  = -0.398,  0.998
KNEE_MIN, KNEE_MAX = -1.498, -0.102

# ─────────────────────────────────────────────────────────────
# FEEDBACK GAINS
# ─────────────────────────────────────────────────────────────
# Foot contact thrust: when a foot is on the ground, add extra hip extension
# to push off. The idea is to time pushes with ground contact for propulsion.
CONTACT_HIP_BOOST = 0.05   # rad — extra hip push when foot is on ground

# Pitch feedback: if pitching forward (nose down), extend rear hips more.
# pitch_rate from gyro[1]: positive = pitching forward
PITCH_GAIN = 0.02  # rad per (rad/s) of pitch rate

# Foot contact threshold (from analyze.py: 0.1 is used for trot quality)
CONTACT_THRESH = 0.1


def get_action(time, sensor_data):
    """Compute 8 joint targets: sinusoidal base + sensor feedback."""
    TWO_PI = 2 * np.pi
    phase_base = TWO_PI * FREQ * time

    # Read sensor data for feedback
    foot_contacts = sensor_data["foot_contacts"]  # [FL, FR, RL, RR]
    gyro = sensor_data["imu_gyro"]                # [wx, wy, wz]
    pitch_rate = gyro[1]  # positive = pitching forward (nose down)

    targets = np.zeros(8)

    for leg in range(4):
        phi = phase_base + PHASE[leg]

        # Base sinusoidal gait
        hip_target  = HIP_INIT + HIP_AMP * np.sin(phi)
        knee_target = KNEE_INIT + KNEE_BIAS + KNEE_AMP * np.sin(2 * phi + KNEE_PHASE_OFFSET)

        # Feedback 1: foot contact thrust boost
        # When this foot is on the ground, add extra hip extension (push backward)
        # to propel the robot forward
        on_ground = foot_contacts[leg] > CONTACT_THRESH
        if on_ground:
            hip_target += CONTACT_HIP_BOOST

        # Feedback 2: pitch stabilization
        # If pitching forward, extend rear hips more (legs 2,3) to correct
        # If pitching backward, extend front hips more (legs 0,1)
        if leg >= 2:  # rear legs
            hip_target += PITCH_GAIN * pitch_rate
        else:         # front legs
            hip_target -= PITCH_GAIN * pitch_rate

        # Clip to joint limits
        hip_target  = np.clip(hip_target,  HIP_MIN,  HIP_MAX)
        knee_target = np.clip(knee_target, KNEE_MIN, KNEE_MAX)

        targets[leg * 2]     = hip_target
        targets[leg * 2 + 1] = knee_target

    return targets

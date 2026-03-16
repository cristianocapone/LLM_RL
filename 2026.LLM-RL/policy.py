# policy.py — Control policy for the dog robot.
# This is the ONLY file the agent modifies.
# It must expose: get_action(time, sensor_data) -> np.ndarray of 8 joint targets.
#
# Strategy: HYBRID CPG — proven sinusoidal trot PLUS sensor feedback.
# Three innovations over the pure open-loop approach:
#   1. Asymmetric hip waveform (faster swing, slower push) for more thrust
#   2. Pitch rate damping from IMU gyro to resist tipping at higher speeds
#   3. Contact-adaptive knee — push harder when foot is on ground

import numpy as np

# ─────────────────────────────────────────────────────────────
# GAIT PARAMETERS (base trot — same proven values)
# ─────────────────────────────────────────────────────────────
FREQ_START = 2.18   # Hz — starting frequency (proven stable)
FREQ_END   = 2.30   # Hz — slightly higher target (was 2.25) for more speed
RAMP_START = 2.0    # seconds — when to start ramping frequency
RAMP_END   = 3.0    # seconds — when frequency reaches FREQ_END

HIP_INIT  = 0.30    # rad — base hip angle (don't touch, proven)
KNEE_INIT = -0.77   # rad — base knee angle (proven)
HIP_AMP   = 0.25    # rad — hip swing amplitude
KNEE_AMP  = 0.20    # rad — knee flex amplitude
KNEE_BIAS = -0.10   # rad — extra knee bend during stance

# ─────────────────────────────────────────────────────────────
# INNOVATION 1: Asymmetric hip waveform
# Adding a second harmonic to the hip sine wave creates an asymmetric
# trajectory: fast forward swing (protraction), slow backward push (retraction).
# This is how real quadrupeds walk — they spend more time pushing than swinging.
# ─────────────────────────────────────────────────────────────
HIP_ASYM = 0.20  # ratio of 2nd harmonic (0 = symmetric sine, original behavior)

# ─────────────────────────────────────────────────────────────
# INNOVATION 2: Pitch rate damping
# IMU gyroscope gives angular velocity. We use the pitch component
# to resist forward/backward tipping. This acts like a virtual damper
# that keeps the trunk stable, allowing faster stepping.
# ─────────────────────────────────────────────────────────────
PITCH_GAIN = 0.03   # rad per (rad/s) — moderate damping, not too aggressive

# ─────────────────────────────────────────────────────────────
# INNOVATION 3: Contact-adaptive knee
# When the foot is on the ground (detected via contact force sensors),
# extend the knee slightly more for a harder push. When airborne,
# keep the normal flexed trajectory for ground clearance.
# ─────────────────────────────────────────────────────────────
CONTACT_KNEE_BOOST = 0.05  # rad — how much to extend knee when pushing
CONTACT_THRESH = 0.5       # force threshold for "foot is on ground"

# Trot pattern: diagonal legs in phase (FL+RR), opposite pair in antiphase (FR+RL)
PHASE = np.array([0.0, np.pi, np.pi, 0.0])

# Knee peaks slightly after hip (proven value)
KNEE_PHASE_OFFSET = -np.pi / 2

# Joint limits (from dog.xml)
HIP_MIN,  HIP_MAX  = -0.398,  0.998
KNEE_MIN, KNEE_MAX = -1.498, -0.102


def get_action(time, sensor_data):
    """Compute 8 joint targets: asymmetric trot + pitch damping + contact knee."""
    TWO_PI = 2 * np.pi

    # ── Phase computation (same frequency ramp as proven best) ────
    if time <= RAMP_START:
        phase_base = TWO_PI * FREQ_START * time
    elif time <= RAMP_END:
        phase_at_ramp_start = TWO_PI * FREQ_START * RAMP_START
        dt = time - RAMP_START
        ramp_dur = RAMP_END - RAMP_START
        phase_base = phase_at_ramp_start + TWO_PI * (
            FREQ_START * dt + (FREQ_END - FREQ_START) * dt**2 / (2 * ramp_dur)
        )
    else:
        ramp_dur = RAMP_END - RAMP_START
        phase_at_ramp_end = TWO_PI * (
            FREQ_START * RAMP_START + FREQ_START * ramp_dur +
            (FREQ_END - FREQ_START) * ramp_dur / 2
        )
        phase_base = phase_at_ramp_end + TWO_PI * FREQ_END * (time - RAMP_END)

    # ── Read sensors ──────────────────────────────────────────────
    pitch_rate = sensor_data['imu_gyro'][1]       # pitch angular velocity
    foot_contacts = sensor_data['foot_contacts']  # [FL, FR, RL, RR]

    # Pitch damping: resist tipping by adjusting all hip angles
    # Positive pitch_rate = nose going up → lean forward more (increase hip)
    # Negative pitch_rate = nose going down → lean back (decrease hip)
    hip_correction = PITCH_GAIN * pitch_rate

    # ── Generate joint targets ────────────────────────────────────
    targets = np.zeros(8)

    for leg in range(4):
        phi = phase_base + PHASE[leg]

        # Asymmetric hip: sin(phi) + HIP_ASYM * sin(2*phi)
        # The second harmonic shifts the waveform so the leg moves forward
        # quickly (swing) and pushes backward slowly (stance = more thrust)
        hip_wave = np.sin(phi) + HIP_ASYM * np.sin(2 * phi)
        hip_target = HIP_INIT + HIP_AMP * hip_wave

        # Add pitch damping correction
        hip_target += hip_correction

        # Knee: base sinusoidal with 2x frequency (proven)
        knee_target = KNEE_INIT + KNEE_BIAS + KNEE_AMP * np.sin(
            2 * phi + KNEE_PHASE_OFFSET
        )

        # Contact-adaptive knee: if this foot is on ground, extend more
        # This gives a harder push during stance phase
        if foot_contacts[leg] > CONTACT_THRESH:
            knee_target += CONTACT_KNEE_BOOST  # more positive = more extended

        # Clip to joint limits
        hip_target  = np.clip(hip_target,  HIP_MIN,  HIP_MAX)
        knee_target = np.clip(knee_target, KNEE_MIN, KNEE_MAX)

        targets[leg * 2]     = hip_target
        targets[leg * 2 + 1] = knee_target

    return targets

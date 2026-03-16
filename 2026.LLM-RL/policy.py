# policy.py — Control policy for the dog robot.
# This is the ONLY file the agent modifies.
# It must expose: get_action(time, sensor_data) -> np.ndarray of 8 joint targets.
#
# Strategy (iteration 98): rear-biased amplitude ("rear-wheel drive").
# Front legs get smaller hip amplitude (stable steering), rear legs get
# larger hip amplitude (more drive/push). Like how dogs run — rear legs
# provide most propulsion. All other params at proven baseline.

import numpy as np

# ─────────────────────────────────────────────────────────────
# GAIT PARAMETERS
# ─────────────────────────────────────────────────────────────
FREQ_START = 2.18   # Hz — starting frequency (proven)
FREQ_END   = 2.25   # Hz — final frequency (proven)
RAMP_START = 2.0    # seconds — when to start ramping frequency
RAMP_END   = 3.0    # seconds — when frequency reaches FREQ_END

HIP_INIT  = 0.30    # rad — base hip angle
KNEE_INIT = -0.77   # rad — base knee angle

# Different amplitudes for front vs rear legs
FRONT_HIP_AMP = 0.22   # rad — smaller front swing (stable steering)
REAR_HIP_AMP  = 0.28   # rad — larger rear swing (more push)
KNEE_AMP      = 0.20   # rad — knee flex (same for all)
KNEE_BIAS     = -0.10  # rad — extra knee bend during stance

# Trot pattern: diagonal legs in phase (FL+RR), opposite pair in antiphase (FR+RL)
PHASE = np.array([0.0, np.pi, np.pi, 0.0])

# Knee peaks slightly after hip
KNEE_PHASE_OFFSET = -np.pi / 2

# Joint limits (from dog.xml)
HIP_MIN,  HIP_MAX  = -0.398,  0.998
KNEE_MIN, KNEE_MAX = -1.498, -0.102

# Per-leg hip amplitude: [FL, FR, RL, RR]
HIP_AMP_PER_LEG = np.array([FRONT_HIP_AMP, FRONT_HIP_AMP, REAR_HIP_AMP, REAR_HIP_AMP])


def get_action(time, sensor_data):
    """Compute 8 joint targets with rear-biased hip amplitudes."""
    TWO_PI = 2 * np.pi

    # ── Phase computation (frequency ramp) ──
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

        # Use per-leg hip amplitude
        hip_amp = HIP_AMP_PER_LEG[leg]
        hip_target  = HIP_INIT + hip_amp * np.sin(phi)
        knee_target = KNEE_INIT + KNEE_BIAS + KNEE_AMP * np.sin(2 * phi + KNEE_PHASE_OFFSET)

        hip_target  = np.clip(hip_target,  HIP_MIN,  HIP_MAX)
        knee_target = np.clip(knee_target, KNEE_MIN, KNEE_MAX)

        targets[leg * 2]     = hip_target
        targets[leg * 2 + 1] = knee_target

    return targets

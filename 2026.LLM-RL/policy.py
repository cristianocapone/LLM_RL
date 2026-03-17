# policy.py — Control policy for the dog robot.
# This is the ONLY file the agent modifies.
# It must expose: get_action(time, sensor_data) -> np.ndarray of 8 joint targets.
#
# Strategy (iteration 183): lookup + proven boosts + amplitude modulation.
# Base: exp 168 lookup + hip 0.002 + knee 0.001 after t=3 (proven 1.1423).
# NEW: add slow amplitude modulation on hip: multiply by (1 + k*sin(2pi*f*t))
# This creates a "breathing" pattern that varies stride size.

import numpy as np
import os

_dir = os.path.dirname(os.path.abspath(__file__))
_ctrl = np.load(os.path.join(_dir, 'agent_utils', 'best_ctrl.npy'))
_time = np.load(os.path.join(_dir, 'agent_utils', 'best_time.npy'))
_dt = _time[1] - _time[0]

# Proven boosts
HIP_BOOST  = 0.002
KNEE_BOOST = 0.001
BOOST_START = 3.0

# Amplitude modulation
HIP_CENTER = 0.30
MOD_AMP = 0.003      # modulation depth (hip deviation scaled by ±0.003)
MOD_FREQ = 0.5       # Hz — slow modulation (2 second period)
MOD_START = 3.0      # only modulate after ramp

HIP_MIN,  HIP_MAX  = -0.398,  0.998
KNEE_MIN, KNEE_MAX = -1.498, -0.102


def get_action(time, sensor_data):
    idx = int(round(time / _dt))
    idx = min(idx, len(_ctrl) - 1)
    targets = _ctrl[idx].copy()

    if time > BOOST_START:
        # Proven additive boosts
        for leg in range(4):
            targets[leg * 2] += HIP_BOOST
            targets[leg * 2 + 1] += KNEE_BOOST

        # Slow amplitude modulation on hip
        mod = MOD_AMP * np.sin(2 * np.pi * MOD_FREQ * time)
        for leg in range(4):
            deviation = targets[leg * 2] - HIP_CENTER
            targets[leg * 2] += mod * np.sign(deviation)

    for leg in range(4):
        targets[leg * 2]     = np.clip(targets[leg * 2],     HIP_MIN,  HIP_MAX)
        targets[leg * 2 + 1] = np.clip(targets[leg * 2 + 1], KNEE_MIN, KNEE_MAX)

    return targets

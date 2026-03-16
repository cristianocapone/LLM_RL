# policy.py — Control policy for the dog robot.
# This is the ONLY file the agent modifies.
# It must expose: get_action(time, sensor_data) -> np.ndarray of 8 joint targets.
#
# Strategy (iteration 180): lookup + multiplicative amplitude scale.
# Instead of additive boost, SCALE the hip oscillation around its
# center by 1.005 (0.5% larger swings). Preserves center and phase.
# Also keep the proven knee additive boost (+0.001).

import numpy as np
import os

_dir = os.path.dirname(os.path.abspath(__file__))
_ctrl = np.load(os.path.join(_dir, 'agent_utils', 'best_ctrl.npy'))
_time = np.load(os.path.join(_dir, 'agent_utils', 'best_time.npy'))
_dt = _time[1] - _time[0]

HIP_CENTER = 0.30     # rad — known hip center (HIP_INIT)
HIP_SCALE  = 1.005    # multiply hip oscillation by this (0.5% boost)
KNEE_BOOST = 0.001    # rad — additive knee boost (proven)
BOOST_START = 3.0

HIP_MIN,  HIP_MAX  = -0.398,  0.998
KNEE_MIN, KNEE_MAX = -1.498, -0.102


def get_action(time, sensor_data):
    idx = int(round(time / _dt))
    idx = min(idx, len(_ctrl) - 1)
    targets = _ctrl[idx].copy()

    if time > BOOST_START:
        for leg in range(4):
            # Scale hip oscillation around center (multiplicative)
            hip_val = targets[leg * 2]
            deviation = hip_val - HIP_CENTER
            targets[leg * 2] = HIP_CENTER + deviation * HIP_SCALE
            # Additive knee boost
            targets[leg * 2 + 1] += KNEE_BOOST

    for leg in range(4):
        targets[leg * 2]     = np.clip(targets[leg * 2],     HIP_MIN,  HIP_MAX)
        targets[leg * 2 + 1] = np.clip(targets[leg * 2 + 1], KNEE_MIN, KNEE_MAX)

    return targets

# policy.py — Control policy for the dog robot.
# This is the ONLY file the agent modifies.
# It must expose: get_action(time, sensor_data) -> np.ndarray of 8 joint targets.
#
# Strategy (iteration 184): proven boosts but starting at t=4.0 (not 3.0).
# Maybe the boost is more effective when the robot is fully at cruising speed.

import numpy as np
import os

_dir = os.path.dirname(os.path.abspath(__file__))
_ctrl = np.load(os.path.join(_dir, 'agent_utils', 'best_ctrl.npy'))
_time = np.load(os.path.join(_dir, 'agent_utils', 'best_time.npy'))
_dt = _time[1] - _time[0]

HIP_BOOST  = 0.002
KNEE_BOOST = 0.001
BOOST_START = 4.0  # later start (was 3.0)

HIP_MIN,  HIP_MAX  = -0.398,  0.998
KNEE_MIN, KNEE_MAX = -1.498, -0.102


def get_action(time, sensor_data):
    idx = int(round(time / _dt))
    idx = min(idx, len(_ctrl) - 1)
    targets = _ctrl[idx].copy()

    if time > BOOST_START:
        for leg in range(4):
            targets[leg * 2] += HIP_BOOST
            targets[leg * 2 + 1] += KNEE_BOOST

    for leg in range(4):
        targets[leg * 2]     = np.clip(targets[leg * 2],     HIP_MIN,  HIP_MAX)
        targets[leg * 2 + 1] = np.clip(targets[leg * 2 + 1], KNEE_MIN, KNEE_MAX)

    return targets

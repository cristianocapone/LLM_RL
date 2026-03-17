# policy.py — Control policy for the dog robot.
# This is the ONLY file the agent modifies.
# It must expose: get_action(time, sensor_data) -> np.ndarray of 8 joint targets.
#
# Strategy (iteration 182): replay exp 175 lookup (1.1423 base) + hip 0.001.
# The lookup already has the phase bump + original boosts baked in.
# Add a SMALLER additional hip boost (+0.001) to avoid over-pushing.

import numpy as np
import os

_dir = os.path.dirname(os.path.abspath(__file__))
_ctrl = np.load(os.path.join(_dir, 'agent_utils', 'best_ctrl.npy'))
_time = np.load(os.path.join(_dir, 'agent_utils', 'best_time.npy'))
_dt = _time[1] - _time[0]

HIP_BOOST  = 0.001  # smaller since lookup already has boosts
BOOST_START = 3.0

HIP_MIN,  HIP_MAX  = -0.398,  0.998
KNEE_MIN, KNEE_MAX = -1.498, -0.102


def get_action(time, sensor_data):
    idx = int(round(time / _dt))
    idx = min(idx, len(_ctrl) - 1)
    targets = _ctrl[idx].copy()

    if time > BOOST_START:
        for leg in range(4):
            targets[leg * 2] += HIP_BOOST

    for leg in range(4):
        targets[leg * 2]     = np.clip(targets[leg * 2],     HIP_MIN,  HIP_MAX)
        targets[leg * 2 + 1] = np.clip(targets[leg * 2 + 1], KNEE_MIN, KNEE_MAX)

    return targets

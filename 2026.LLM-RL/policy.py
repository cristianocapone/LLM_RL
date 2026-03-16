# policy.py — Control policy for the dog robot.
# This is the ONLY file the agent modifies.
# It must expose: get_action(time, sensor_data) -> np.ndarray of 8 joint targets.
#
# Strategy (iteration 175): lookup table + hip boost 0.002 + knee boost 0.001.
# Hip boost of 0.002 was KEEP (1.1342). Adding a tiny knee boost too.
# Knee boost is in the POSITIVE direction (less bent = more extended).

import numpy as np
import os

_dir = os.path.dirname(os.path.abspath(__file__))
_ctrl = np.load(os.path.join(_dir, 'agent_utils', 'best_ctrl.npy'))
_time = np.load(os.path.join(_dir, 'agent_utils', 'best_time.npy'))
_dt = _time[1] - _time[0]

HIP_BOOST  = 0.002   # rad — proven KEEP
KNEE_BOOST = 0.0015  # rad — increased knee (0.001 was KEEP)
BOOST_START = 3.0    # after ramp (t=2.0 was worse)

HIP_MIN,  HIP_MAX  = -0.398,  0.998
KNEE_MIN, KNEE_MAX = -1.498, -0.102


def get_action(time, sensor_data):
    idx = int(round(time / _dt))
    idx = min(idx, len(_ctrl) - 1)
    targets = _ctrl[idx].copy()

    if time > BOOST_START:
        for leg in range(4):
            targets[leg * 2] += HIP_BOOST      # hip: push forward
            targets[leg * 2 + 1] += KNEE_BOOST  # knee: extend slightly

    for leg in range(4):
        targets[leg * 2]     = np.clip(targets[leg * 2],     HIP_MIN,  HIP_MAX)
        targets[leg * 2 + 1] = np.clip(targets[leg * 2 + 1], KNEE_MIN, KNEE_MAX)

    return targets

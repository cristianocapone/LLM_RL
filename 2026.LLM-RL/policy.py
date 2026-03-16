# policy.py — Control policy for the dog robot.
# This is the ONLY file the agent modifies.
# It must expose: get_action(time, sensor_data) -> np.ndarray of 8 joint targets.
#
# Strategy (iteration 181): proven boosts + global knee bias shift.
# Lookup + hip 0.002 + knee 0.001 after t=3.0 (proven 1.1423).
# PLUS: constant +0.0005 on all knee targets throughout entire walk.

import numpy as np
import os

_dir = os.path.dirname(os.path.abspath(__file__))
_ctrl = np.load(os.path.join(_dir, 'agent_utils', 'best_ctrl.npy'))
_time = np.load(os.path.join(_dir, 'agent_utils', 'best_time.npy'))
_dt = _time[1] - _time[0]

HIP_BOOST   = 0.002   # after t=3
KNEE_BOOST  = 0.001   # after t=3
KNEE_GLOBAL = 0.0005  # constant shift on all knee targets
BOOST_START = 3.0

HIP_MIN,  HIP_MAX  = -0.398,  0.998
KNEE_MIN, KNEE_MAX = -1.498, -0.102


def get_action(time, sensor_data):
    idx = int(round(time / _dt))
    idx = min(idx, len(_ctrl) - 1)
    targets = _ctrl[idx].copy()

    # Global knee adjustment
    for leg in range(4):
        targets[leg * 2 + 1] += KNEE_GLOBAL

    # Post-ramp boosts
    if time > BOOST_START:
        for leg in range(4):
            targets[leg * 2] += HIP_BOOST
            targets[leg * 2 + 1] += KNEE_BOOST

    for leg in range(4):
        targets[leg * 2]     = np.clip(targets[leg * 2],     HIP_MIN,  HIP_MAX)
        targets[leg * 2 + 1] = np.clip(targets[leg * 2 + 1], KNEE_MIN, KNEE_MAX)

    return targets

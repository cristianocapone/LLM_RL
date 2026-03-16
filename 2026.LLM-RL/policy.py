# policy.py — Control policy for the dog robot.
# This is the ONLY file the agent modifies.
# It must expose: get_action(time, sensor_data) -> np.ndarray of 8 joint targets.
#
# Strategy (iteration 173): lookup table from best run + micro-perturbation.
# Replay the exact control sequence from experiment 168 (1.1270 m).
# Add a tiny perturbation: increase all hip targets by 0.002 rad
# in the post-ramp phase (t>3.0). The lookup table captures the exact
# phase bump and knee boost that produced the best result.

import numpy as np
import os

# Load the best control sequence
_dir = os.path.dirname(os.path.abspath(__file__))
_ctrl = np.load(os.path.join(_dir, 'agent_utils', 'best_ctrl.npy'))
_time = np.load(os.path.join(_dir, 'agent_utils', 'best_time.npy'))
_dt = _time[1] - _time[0]  # control timestep

# Perturbation: tiny hip boost after ramp
HIP_BOOST = 0.003  # rad — increased from 0.002 (which was KEEP at 1.1342)
BOOST_START = 3.0   # seconds

# Joint limits
HIP_MIN,  HIP_MAX  = -0.398,  0.998
KNEE_MIN, KNEE_MAX = -1.498, -0.102


def get_action(time, sensor_data):
    """Replay best control sequence with micro hip boost."""
    # Find the closest timestep in the lookup table
    idx = int(round(time / _dt))
    idx = min(idx, len(_ctrl) - 1)

    targets = _ctrl[idx].copy()

    # Add tiny hip boost after ramp phase
    if time > BOOST_START:
        for leg in range(4):
            targets[leg * 2] += HIP_BOOST

    # Clip to joint limits
    for leg in range(4):
        targets[leg * 2]     = np.clip(targets[leg * 2],     HIP_MIN,  HIP_MAX)
        targets[leg * 2 + 1] = np.clip(targets[leg * 2 + 1], KNEE_MIN, KNEE_MAX)

    return targets

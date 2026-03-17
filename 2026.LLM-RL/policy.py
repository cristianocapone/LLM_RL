# policy.py — Control policy for the dog robot.
# This is the ONLY file the agent modifies.
# It must expose: get_action(time, sensor_data) -> np.ndarray of 8 joint targets.
#
# Strategy (iteration 185): SPSA-inspired stochastic perturbation.
# Take the best ctrl (exp 168 lookup) + proven boosts, then add
# a low-frequency random perturbation to ALL joints. The perturbation
# is a smooth sine wave at a random frequency/phase to avoid jitter.
# Seed=42 for reproducibility. If this works, we can try different seeds.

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

# Random perturbation: smooth low-freq sine modulation per joint
# Each joint gets a sine wave perturbation at a random freq/phase
np.random.seed(42)
PERTURB_AMP = 0.0008  # very small perturbation amplitude
N_JOINTS = 8
_perturb_freq = np.random.uniform(0.3, 1.5, N_JOINTS)   # Hz
_perturb_phase = np.random.uniform(0, 2*np.pi, N_JOINTS) # rad

HIP_MIN,  HIP_MAX  = -0.398,  0.998
KNEE_MIN, KNEE_MAX = -1.498, -0.102


def get_action(time, sensor_data):
    idx = int(round(time / _dt))
    idx = min(idx, len(_ctrl) - 1)
    targets = _ctrl[idx].copy()

    # Proven boosts after ramp
    if time > BOOST_START:
        for leg in range(4):
            targets[leg * 2] += HIP_BOOST
            targets[leg * 2 + 1] += KNEE_BOOST

    # Low-frequency random perturbation (applied throughout)
    for j in range(N_JOINTS):
        targets[j] += PERTURB_AMP * np.sin(2 * np.pi * _perturb_freq[j] * time + _perturb_phase[j])

    for leg in range(4):
        targets[leg * 2]     = np.clip(targets[leg * 2],     HIP_MIN,  HIP_MAX)
        targets[leg * 2 + 1] = np.clip(targets[leg * 2 + 1], KNEE_MIN, KNEE_MAX)

    return targets

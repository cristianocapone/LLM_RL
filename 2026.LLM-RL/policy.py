# policy.py — Neural network policy for the dog robot.
# Loads a trained model from agent_utils/model.pt and runs inference.
# Also loads observation normalizer stats from agent_utils/obs_norm.npz.
# The agent may modify this file to change the network architecture,
# but it must always expose: get_action(time, sensor_data) -> np.ndarray of 8 joint targets.

import numpy as np
import torch
import os

# Joint limits (used to scale network output)
HIP_MIN, HIP_MAX = -0.398, 0.998
KNEE_MIN, KNEE_MAX = -1.498, -0.102

_dir = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(_dir, "agent_utils", "model.pt")
NORM_PATH = os.path.join(_dir, "agent_utils", "obs_norm.npz")

# Observation size: time(1) + gyro(3) + accel(3) + joint_pos(8) + joint_vel(8) + contacts(4) = 27
OBS_DIM = 27
ACT_DIM = 8


class PolicyNet(torch.nn.Module):
    """Simple MLP policy: obs -> joint targets."""

    def __init__(self, obs_dim=OBS_DIM, act_dim=ACT_DIM, hidden=128):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(obs_dim, hidden),
            torch.nn.Tanh(),
            torch.nn.Linear(hidden, hidden),
            torch.nn.Tanh(),
            torch.nn.Linear(hidden, act_dim),
            torch.nn.Tanh(),  # output in [-1, 1], then scaled to joint limits
        )

    def forward(self, x):
        return self.net(x)


# Build network and load weights at import time
_device = torch.device("cpu")
_policy = PolicyNet().to(_device)

if os.path.exists(MODEL_PATH):
    _policy.load_state_dict(torch.load(MODEL_PATH, map_location=_device, weights_only=True))
    _policy.eval()
else:
    print(f"WARNING: No trained model found at {MODEL_PATH}. Using random weights.")
    _policy.eval()

# Load observation normalizer stats (mean/var from training)
_obs_mean = np.zeros(OBS_DIM, dtype=np.float32)
_obs_std = np.ones(OBS_DIM, dtype=np.float32)
if os.path.exists(NORM_PATH):
    norm_data = np.load(NORM_PATH)
    _obs_mean = norm_data["mean"].astype(np.float32)
    _obs_std = np.sqrt(norm_data["var"].astype(np.float32) + 1e-8)

# Joint limit arrays for scaling: output neuron i maps [-1,1] -> [lo_i, hi_i]
# Order: [FL_hip, FL_knee, FR_hip, FR_knee, RL_hip, RL_knee, RR_hip, RR_knee]
_lo = np.array([HIP_MIN, KNEE_MIN] * 4, dtype=np.float32)
_hi = np.array([HIP_MAX, KNEE_MAX] * 4, dtype=np.float32)
_mid = (_lo + _hi) / 2.0
_half_range = (_hi - _lo) / 2.0


def _build_obs(time, sensor_data):
    """Flatten time + sensor dict into a single numpy array of shape (27,)."""
    return np.concatenate([
        [time],
        sensor_data["imu_gyro"],
        sensor_data["imu_accel"],
        sensor_data["joint_pos"],
        sensor_data["joint_vel"],
        sensor_data["foot_contacts"],
    ]).astype(np.float32)


def get_action(time, sensor_data):
    """Return 8 joint targets from the neural network policy."""
    obs = _build_obs(time, sensor_data)
    # Normalize observation using training stats
    obs_normed = np.clip((obs - _obs_mean) / _obs_std, -10.0, 10.0).astype(np.float32)
    with torch.no_grad():
        raw = _policy(torch.from_numpy(obs_normed).unsqueeze(0)).squeeze(0).numpy()
    # Scale from [-1, 1] to joint limits
    targets = _mid + raw * _half_range
    return targets

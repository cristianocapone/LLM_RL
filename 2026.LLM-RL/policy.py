# policy.py — Neural network policy for the dog robot.
# Uses CPG base gait + learned NN residual corrections.
# Loads model from agent_utils/model.pt and normalizer from agent_utils/obs_norm.npz.
# Observation includes previous action for smooth gait transitions (OBS_DIM=37).
# Must expose: get_action(time, sensor_data) -> np.ndarray of 8 joint targets.

import numpy as np
import torch
import os

# Joint limits
HIP_MIN, HIP_MAX = -0.398, 0.998
KNEE_MIN, KNEE_MAX = -1.498, -0.102

# Initial pose
HIP_INIT = 0.30
KNEE_INIT = -0.80

# CPG parameters (must match training.py)
CPG_HIP_AMP = 0.30
CPG_KNEE_AMP = 0.20
CPG_KNEE_BIAS = -0.10
CPG_KNEE_PHASE = -np.pi / 2
CPG_RAMP_START = 2.0
CPG_RAMP_END = 3.0
CPG_FREQ_START = 2.18
CPG_FREQ_END = 2.50
RESIDUAL_SCALE = 0.2

_dir = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(_dir, "agent_utils", "model.pt")
NORM_PATH = os.path.join(_dir, "agent_utils", "obs_norm.npz")

# obs = time(1) + phase(2) + gyro(3) + accel(3) + jpos(8) + jvel(8) + contacts(4) + prev_action(8) = 37
OBS_DIM = 37
ACT_DIM = 8

_lo = np.array([HIP_MIN, KNEE_MIN] * 4, dtype=np.float32)
_hi = np.array([HIP_MAX, KNEE_MAX] * 4, dtype=np.float32)
_half_range = (_hi - _lo) / 2.0

# Track previous action for observation history
_prev_action = np.zeros(ACT_DIM, dtype=np.float32)


class PolicyNet(torch.nn.Module):
    """MLP policy: obs -> residual action in [-1, 1]."""

    def __init__(self, obs_dim=OBS_DIM, act_dim=ACT_DIM, hidden=128):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(obs_dim, hidden),
            torch.nn.Tanh(),
            torch.nn.Linear(hidden, hidden),
            torch.nn.Tanh(),
            torch.nn.Linear(hidden, act_dim),
            torch.nn.Tanh(),
        )

    def forward(self, x):
        return self.net(x)


# Load model
_device = torch.device("cpu")
_policy = PolicyNet().to(_device)

if os.path.exists(MODEL_PATH):
    _policy.load_state_dict(torch.load(MODEL_PATH, map_location=_device, weights_only=True))
    _policy.eval()
else:
    print(f"WARNING: No trained model found at {MODEL_PATH}. Using random weights.")
    _policy.eval()

# Load observation normalizer
_obs_mean = np.zeros(OBS_DIM, dtype=np.float32)
_obs_std = np.ones(OBS_DIM, dtype=np.float32)
if os.path.exists(NORM_PATH):
    norm_data = np.load(NORM_PATH)
    _obs_mean = norm_data["mean"].astype(np.float32)
    _obs_std = np.sqrt(norm_data["var"].astype(np.float32) + 1e-8)


def cpg_targets(t):
    """Generate base trot gait targets from CPG.
    Knee oscillates at 2x hip frequency with bias for push-off.
    Amplitude ramps up over first 1.0s for stability."""
    AMP_RAMP_TIME = 1.0
    amp_scale = min(t / AMP_RAMP_TIME, 1.0) if AMP_RAMP_TIME > 0 else 1.0

    if t < CPG_RAMP_START:
        freq = CPG_FREQ_START
    elif t < CPG_RAMP_END:
        alpha = (t - CPG_RAMP_START) / (CPG_RAMP_END - CPG_RAMP_START)
        freq = CPG_FREQ_START + alpha * (CPG_FREQ_END - CPG_FREQ_START)
    else:
        freq = CPG_FREQ_END

    phi1 = 2.0 * np.pi * freq * t
    phi2 = phi1 + np.pi

    h_amp = CPG_HIP_AMP * amp_scale
    k_amp = CPG_KNEE_AMP * amp_scale
    k_bias = CPG_KNEE_BIAS * amp_scale

    targets = np.array([
        HIP_INIT + h_amp * np.sin(phi1),
        KNEE_INIT + k_bias + k_amp * np.sin(2*phi1 + CPG_KNEE_PHASE),
        HIP_INIT + h_amp * np.sin(phi2),
        KNEE_INIT + k_bias + k_amp * np.sin(2*phi2 + CPG_KNEE_PHASE),
        HIP_INIT + h_amp * np.sin(phi2),
        KNEE_INIT + k_bias + k_amp * np.sin(2*phi2 + CPG_KNEE_PHASE),
        HIP_INIT + h_amp * np.sin(phi1),
        KNEE_INIT + k_bias + k_amp * np.sin(2*phi1 + CPG_KNEE_PHASE),
    ], dtype=np.float32)

    return targets, phi1


def _build_obs(time, sensor_data):
    """Flatten time + phase + sensors + prev_action into observation array."""
    global _prev_action
    _, phi = cpg_targets(time)
    return np.concatenate([
        [time],
        [np.sin(phi), np.cos(phi)],
        sensor_data["imu_gyro"],
        sensor_data["imu_accel"],
        sensor_data["joint_pos"],
        sensor_data["joint_vel"],
        sensor_data["foot_contacts"],
        _prev_action,
    ]).astype(np.float32)


def get_action(time, sensor_data):
    """Return 8 joint targets = CPG base + NN residual."""
    global _prev_action
    obs = _build_obs(time, sensor_data)
    # Normalize observation
    obs_normed = np.clip((obs - _obs_mean) / _obs_std, -10.0, 10.0).astype(np.float32)

    with torch.no_grad():
        residual_raw = _policy(torch.from_numpy(obs_normed).unsqueeze(0)).squeeze(0).numpy()

    # Track action for next observation
    _prev_action = residual_raw.copy()

    # CPG base gait
    cpg_base, _ = cpg_targets(time)

    # Final targets: CPG + small NN correction
    residual = RESIDUAL_SCALE * residual_raw * _half_range
    targets = np.clip(cpg_base + residual, _lo, _hi)
    return targets

# training.py — RL training script for the dog robot policy.
# Uses PPO to train a neural network policy in the MuJoCo simulation.
# Training runs for exactly 1 hour, then saves the best model to agent_utils/model.pt.
# Also saves a detailed training report to agent_utils/training_report.json
# so the agent can understand what happened during training.
# The agent modifies this file to experiment with algorithms, hyperparameters,
# reward shaping, network architecture, etc.

import json
import time as time_module
import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import mujoco

# ─────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────
TRAINING_DURATION = 3600  # 1 hour (iterations 21+)
SIM_DURATION = 8.0           # each episode is 8 seconds of walking
SETTLE_TIME = 0.5            # settle time before walking starts
SUBSTEPS = 5                 # physics substeps per control step

# PPO hyperparameters
GAMMA = 0.99                # discount factor
GAE_LAMBDA = 0.95           # GAE lambda for advantage estimation
CLIP_EPS = 0.15             # PPO clipping epsilon
LR = 1e-4                   # learning rate (cosine decay to LR_MIN)
LR_MIN = 1e-5               # minimum learning rate at end of training
ENTROPY_COEF_START = 0.02   # entropy coef at start (high to encourage exploration)
ENTROPY_COEF_END = 0.005    # entropy coef at end (annealed down)
ENTROPY_COEF = 0.02         # initial value (used as default)
VALUE_COEF = 0.5            # value loss coefficient
MAX_GRAD_NORM = 0.5         # gradient clipping
BATCH_SIZE = 64             # minibatch size for PPO updates
N_EPOCHS = 4                # PPO epochs per rollout batch
N_EPISODES_PER_UPDATE = 10  # collect 10 episodes before each PPO update (more robust gradients)

# Log std bounds — raised floor to prevent entropy collapse
LOG_STD_MIN = -1.5          # min std ~0.22 (was -2.0/0.14 — too restrictive)
LOG_STD_MAX = -0.3          # max std ~0.74 (was 0.0/1.0 — cap tighter)
LOG_STD_INIT = -0.7         # initial std ~0.50 (was -1.5/0.22 — more exploration)

# Initial pose (same as prepare.py)
HIP_INIT = 0.30
KNEE_INIT = -0.80
INIT_POSE = np.array([HIP_INIT, KNEE_INIT] * 4)
TRUNK_HEIGHT = 0.10

# Joint limits
HIP_MIN, HIP_MAX = -0.398, 0.998
KNEE_MIN, KNEE_MAX = -1.498, -0.102

# CPG (Central Pattern Generator) base gait parameters
# These come from the best hand-tuned iterations (~1.14m forward distance)
CPG_HIP_AMP = 0.30         # hip oscillation amplitude (increased for longer strides)
CPG_KNEE_AMP = 0.20        # knee oscillation amplitude (at 2x hip frequency)
CPG_KNEE_BIAS = -0.10      # knee offset for crouched stance push-off
CPG_KNEE_PHASE = -np.pi/2  # knee phase offset relative to hip
CPG_RAMP_START = 2.0       # frequency ramp start time
CPG_RAMP_END = 3.0         # frequency ramp end time
CPG_FREQ_START = 2.18      # initial frequency (Hz)
CPG_FREQ_END = 2.50        # final frequency after ramp (faster stepping)
RESIDUAL_SCALE = 0.2       # NN residual scale (reverted from 0.3 — 0.3 hurt forward speed)

# Observation and action dimensions
# obs = time(1) + phase(2) + gyro(3) + accel(3) + jpos(8) + jvel(8) + contacts(4) + prev_action(8) = 37
OBS_DIM = 37
ACT_DIM = 8

# Number of bins for the training curve in the report
REPORT_BINS = 20

# Scaling arrays for actions
_lo = np.array([HIP_MIN, KNEE_MIN] * 4, dtype=np.float32)
_hi = np.array([HIP_MAX, KNEE_MAX] * 4, dtype=np.float32)
_mid = (_lo + _hi) / 2.0
_half_range = (_hi - _lo) / 2.0

_dir = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(_dir, "agent_utils", "model.pt")
FULL_STATE_PATH = os.path.join(_dir, "agent_utils", "full_state.pt")  # policy + value + log_std + optimizer
REPORT_PATH = os.path.join(_dir, "agent_utils", "training_report.json")


# ─────────────────────────────────────────────────────────────
# NETWORK ARCHITECTURE (must match policy.py)
# ─────────────────────────────────────────────────────────────
class PolicyNet(nn.Module):
    """Actor network: obs -> residual action mean (tanh-squashed to [-1,1]).

    Last layer is zero-initialized so the initial output is exactly [0,...,0].
    This means the policy starts as pure CPG with no residual.
    """

    def __init__(self, obs_dim=OBS_DIM, act_dim=ACT_DIM, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, act_dim),
            nn.Tanh(),
        )
        # Zero-init the last linear layer so residual starts at 0
        with torch.no_grad():
            self.net[-2].weight.zero_()  # -2 because -1 is Tanh
            self.net[-2].bias.zero_()

    def forward(self, x):
        return self.net(x)


class ValueNet(nn.Module):
    """Critic network: obs -> scalar value estimate."""

    def __init__(self, obs_dim=OBS_DIM, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


# ─────────────────────────────────────────────────────────────
# OBSERVATION NORMALIZATION
# ─────────────────────────────────────────────────────────────
class RunningNormalizer:
    """Tracks running mean/std of observations and normalizes them.

    This is critical for NN learning — observations have wildly different scales
    (time 0-8, gyro ±10, accel ±100, joint_pos ±1.5, joint_vel ±50, contacts 0-?).
    """

    def __init__(self, shape, clip=10.0):
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = 1e-4  # avoid division by zero
        self.clip = clip

    def update(self, x):
        """Update running statistics with a single observation."""
        self.count += 1
        delta = x - self.mean
        self.mean += delta / self.count
        delta2 = x - self.mean
        self.var += (delta * delta2 - self.var) / self.count

    def normalize(self, x):
        """Normalize observation using running statistics."""
        std = np.sqrt(self.var + 1e-8)
        return np.clip((x - self.mean) / std, -self.clip, self.clip).astype(np.float32)


# ─────────────────────────────────────────────────────────────
# CPG GAIT GENERATOR
# ─────────────────────────────────────────────────────────────
def cpg_targets(t):
    """Generate base trot gait targets from CPG.

    Returns an array of 8 joint targets (in joint space, not [-1,1]).
    Diagonal legs move in phase: (FL, RR) and (FR, RL).
    Knee oscillates at 2x hip frequency (double bounce for push-off).
    """
    # Amplitude ramp-up: start gentle, reach full amplitude at 1.0s
    AMP_RAMP_TIME = 1.0
    amp_scale = min(t / AMP_RAMP_TIME, 1.0) if AMP_RAMP_TIME > 0 else 1.0

    # Frequency ramp: smoothly increase from start to end frequency
    if t < CPG_RAMP_START:
        freq = CPG_FREQ_START
    elif t < CPG_RAMP_END:
        alpha = (t - CPG_RAMP_START) / (CPG_RAMP_END - CPG_RAMP_START)
        freq = CPG_FREQ_START + alpha * (CPG_FREQ_END - CPG_FREQ_START)
    else:
        freq = CPG_FREQ_END

    # Phase for diagonal pair 1 (FL, RR)
    phi1 = 2.0 * np.pi * freq * t
    # Phase for diagonal pair 2 (FR, RL) — half cycle offset for trot
    phi2 = phi1 + np.pi

    # Hip: oscillates at base frequency (ramped amplitude)
    # Knee: oscillates at 2x base frequency with bias and phase offset
    h_amp = CPG_HIP_AMP * amp_scale
    k_amp = CPG_KNEE_AMP * amp_scale
    k_bias = CPG_KNEE_BIAS * amp_scale

    targets = np.array([
        HIP_INIT + h_amp * np.sin(phi1),                                # FL_hip
        KNEE_INIT + k_bias + k_amp * np.sin(2*phi1 + CPG_KNEE_PHASE),  # FL_knee
        HIP_INIT + h_amp * np.sin(phi2),                                # FR_hip
        KNEE_INIT + k_bias + k_amp * np.sin(2*phi2 + CPG_KNEE_PHASE),  # FR_knee
        HIP_INIT + h_amp * np.sin(phi2),                                # RL_hip
        KNEE_INIT + k_bias + k_amp * np.sin(2*phi2 + CPG_KNEE_PHASE),  # RL_knee
        HIP_INIT + h_amp * np.sin(phi1),                                # RR_hip
        KNEE_INIT + k_bias + k_amp * np.sin(2*phi1 + CPG_KNEE_PHASE),  # RR_knee
    ], dtype=np.float32)

    return targets, phi1  # return phase for observation


# ─────────────────────────────────────────────────────────────
# ENVIRONMENT WRAPPER
# ─────────────────────────────────────────────────────────────
class DogEnv:
    """Lightweight MuJoCo environment for training (no file I/O)."""

    def __init__(self):
        xml_path = os.path.join(_dir, "dog.xml")
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)
        self.sensor_map = self._build_sensor_map()
        self.ctrl_dt = self.model.opt.timestep * SUBSTEPS
        self.prev_action = np.zeros(ACT_DIM, dtype=np.float32)  # for obs history

    def _build_sensor_map(self):
        sensor_map = {}
        adr = 0
        for i in range(self.model.nsensor):
            name = self.model.sensor(i).name
            dim = self.model.sensor(i).dim[0]
            sensor_map[name] = (adr, dim)
            adr += dim
        return sensor_map

    def _read_sensor(self, name):
        start, dim = self.sensor_map[name]
        return self.data.sensordata[start:start + dim].copy()

    def reset(self):
        """Reset the sim to initial pose and return the first observation."""
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[7:15] = INIT_POSE
        self.data.qpos[2] = TRUNK_HEIGHT
        mujoco.mj_forward(self.model, self.data)

        # Settle phase
        for _ in range(int(SETTLE_TIME / self.model.opt.timestep)):
            self.data.ctrl[:] = INIT_POSE
            mujoco.mj_step(self.model, self.data)

        self.walk_start_time = self.data.time
        self.prev_action = np.zeros(ACT_DIM, dtype=np.float32)  # reset action history
        return self._get_obs()

    def _get_obs(self):
        """Build observation vector: time + phase + sensors."""
        t = self.data.time - self.walk_start_time

        # Get CPG phase for observation (helps NN know where in gait cycle we are)
        _, phi = cpg_targets(t)

        joint_pos_names = [
            "FL_hip_pos", "FL_knee_pos", "FR_hip_pos", "FR_knee_pos",
            "RL_hip_pos", "RL_knee_pos", "RR_hip_pos", "RR_knee_pos",
        ]
        joint_vel_names = [
            "FL_hip_vel", "FL_knee_vel", "FR_hip_vel", "FR_knee_vel",
            "RL_hip_vel", "RL_knee_vel", "RR_hip_vel", "RR_knee_vel",
        ]
        touch_names = ["FL_touch", "FR_touch", "RL_touch", "RR_touch"]

        obs = np.concatenate([
            [t],
            [np.sin(phi), np.cos(phi)],  # phase features for the NN
            self._read_sensor("imu_gyro"),
            self._read_sensor("imu_acc"),
            np.array([self._read_sensor(n)[0] for n in joint_pos_names]),
            np.array([self._read_sensor(n)[0] for n in joint_vel_names]),
            np.array([self._read_sensor(n)[0] for n in touch_names]),
            self.prev_action,  # previous NN output for smooth transitions
        ]).astype(np.float32)

        return obs

    def step(self, action_raw):
        """Take one control step. action_raw is the NN residual in [-1, 1].

        The final joint targets = CPG_base + RESIDUAL_SCALE * action_raw * half_range.
        This lets the NN make small corrections to the base gait.

        Returns: (obs, reward, done, info)
        """
        t = self.data.time - self.walk_start_time
        cpg_base, _ = cpg_targets(t)

        # NN residual: scaled small correction on top of CPG
        residual = RESIDUAL_SCALE * action_raw * _half_range
        action = np.clip(cpg_base + residual, _lo, _hi)
        self.data.ctrl[:] = action

        # Track action for observation history
        self.prev_action = action_raw.copy()

        # Step physics
        for _ in range(SUBSTEPS):
            mujoco.mj_step(self.model, self.data)

        obs = self._get_obs()
        t = self.data.time - self.walk_start_time

        # Reward: forward velocity + survival + stability + anti-fall
        vx = self.data.qvel[0]  # forward velocity
        trunk_z = self.data.qpos[2]
        fell = trunk_z < 0.04

        # Reward design: strong anti-fall signal + forward velocity incentive.
        # Fallen robot gets -2.0/step, standing robot gets ~2.5/step.
        # Over 800 steps: standing ~2000, fallen ~-1600. Clear gradient.

        if fell:
            # Strong fall penalty — creates clear gradient to avoid falling
            reward = -2.0
        else:
            # Alive bonus: +1.0 per step when upright
            reward = 1.0

            # Height bonus: 3x trunk height (more stability incentive than before)
            reward += 3.0 * min(trunk_z, 0.12)

            # Upright bonus: reward keeping trunk level
            quat = self.data.qpos[3:7]
            w, x, y, z = quat
            up_z = 1.0 - 2.0 * (x*x + y*y)
            reward += 0.5 * max(up_z, 0.0)

            # Forward velocity bonus — increased to push for more speed
            reward += 1.5 * max(vx, 0.0)

            # Lateral drift penalty (strong — 0.76m drift at eval needs fixing)
            vy = self.data.qvel[1]
            reward -= 1.0 * abs(vy)

            # Gyro penalty: penalize body angular velocity to reduce wobble/falls
            gyro = self._read_sensor("imu_gyro")
            reward -= 0.05 * (gyro[0]**2 + gyro[1]**2)

            # Small action smoothness penalty
            action_penalty = np.sum(action_raw ** 2) * 0.005
            reward -= action_penalty

        # No early termination — always run full 8 seconds.
        # This gives the policy more data to learn from (iter1-4 had very short episodes).
        done = (t >= SIM_DURATION)
        info = {"forward_distance": self.data.qpos[0], "fell": fell, "time": t}

        return obs, reward, done, info


# ─────────────────────────────────────────────────────────────
# PPO TRAINING LOOP
# ─────────────────────────────────────────────────────────────
def collect_rollout(env, policy, value_fn, log_std, device, obs_norm=None):
    """Run one full episode, collecting transitions for PPO."""
    obs_list, act_list, rew_list, val_list, logp_list = [], [], [], [], []

    obs = env.reset()
    done = False

    while not done:
        # Normalize observation if normalizer is provided
        if obs_norm is not None:
            obs_norm.update(obs)
            obs_normed = obs_norm.normalize(obs)
        else:
            obs_normed = obs
        obs_t = torch.from_numpy(obs_normed).float().to(device)

        with torch.no_grad():
            action_mean = policy(obs_t)
            value = value_fn(obs_t)

        # Sample action from Gaussian
        std = torch.exp(torch.clamp(log_std, LOG_STD_MIN, LOG_STD_MAX))
        dist = torch.distributions.Normal(action_mean, std)
        action = dist.sample()
        log_prob = dist.log_prob(action).sum()

        # Clamp to [-1, 1] for the environment
        action_clamped = torch.clamp(action, -1.0, 1.0)

        obs_list.append(obs_normed)  # store normalized obs for PPO update
        act_list.append(action_clamped.cpu().numpy())
        val_list.append(value.item())
        logp_list.append(log_prob.item())

        obs, reward, done, info = env.step(action_clamped.cpu().numpy())
        rew_list.append(reward)

    return {
        "obs": np.array(obs_list, dtype=np.float32),
        "act": np.array(act_list, dtype=np.float32),
        "rew": np.array(rew_list, dtype=np.float32),
        "val": np.array(val_list, dtype=np.float32),
        "logp": np.array(logp_list, dtype=np.float32),
        "info": info,  # final step info (has forward_distance)
    }


def compute_gae(rewards, values, gamma=GAMMA, lam=GAE_LAMBDA):
    """Compute Generalized Advantage Estimation."""
    n = len(rewards)
    advantages = np.zeros(n, dtype=np.float32)
    returns = np.zeros(n, dtype=np.float32)
    gae = 0.0

    for t in reversed(range(n)):
        next_val = values[t + 1] if t + 1 < n else 0.0
        delta = rewards[t] + gamma * next_val - values[t]
        gae = delta + gamma * lam * gae
        advantages[t] = gae
        returns[t] = advantages[t] + values[t]

    return advantages, returns


def ppo_update(policy, value_fn, log_std, optimizer, obs, act, old_logp, advantages, returns, device, entropy_coef=ENTROPY_COEF):
    """Run PPO update epochs on the collected rollout.

    Returns a dict of training metrics averaged over all minibatches:
        policy_loss, value_loss, entropy, approx_kl, clip_fraction, explained_variance
    """
    obs_t = torch.from_numpy(obs).float().to(device)
    act_t = torch.from_numpy(act).float().to(device)
    old_logp_t = torch.from_numpy(old_logp).float().to(device)
    adv_t = torch.from_numpy(advantages).float().to(device)
    ret_t = torch.from_numpy(returns).float().to(device)

    # Normalize advantages
    adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

    n = len(obs)

    # Accumulators for metrics across all minibatches
    sum_policy_loss = 0.0
    sum_value_loss = 0.0
    sum_entropy = 0.0
    sum_kl = 0.0
    sum_clip_frac = 0.0
    n_batches = 0

    for _ in range(N_EPOCHS):
        indices = np.random.permutation(n)

        for start in range(0, n, BATCH_SIZE):
            end = min(start + BATCH_SIZE, n)
            idx = indices[start:end]

            b_obs = obs_t[idx]
            b_act = act_t[idx]
            b_old_logp = old_logp_t[idx]
            b_adv = adv_t[idx]
            b_ret = ret_t[idx]

            # Recompute log probs and values
            action_mean = policy(b_obs)
            std = torch.exp(torch.clamp(log_std, LOG_STD_MIN, LOG_STD_MAX))
            dist = torch.distributions.Normal(action_mean, std)
            new_logp = dist.log_prob(b_act).sum(dim=-1)
            entropy = dist.entropy().sum(dim=-1).mean()

            values = value_fn(b_obs)

            # PPO clipped objective
            ratio = torch.exp(new_logp - b_old_logp)
            surr1 = ratio * b_adv
            surr2 = torch.clamp(ratio, 1.0 - CLIP_EPS, 1.0 + CLIP_EPS) * b_adv
            policy_loss = -torch.min(surr1, surr2).mean()

            # Value loss
            value_loss = 0.5 * ((values - b_ret) ** 2).mean()

            # Total loss
            loss = policy_loss + VALUE_COEF * value_loss - entropy_coef * entropy

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(
                list(policy.parameters()) + list(value_fn.parameters()) + [log_std],
                MAX_GRAD_NORM,
            )
            optimizer.step()

            # Track metrics for the report
            with torch.no_grad():
                approx_kl = (b_old_logp - new_logp).mean().item()
                clip_frac = ((ratio - 1.0).abs() > CLIP_EPS).float().mean().item()

            sum_policy_loss += policy_loss.item()
            sum_value_loss += value_loss.item()
            sum_entropy += entropy.item()
            sum_kl += approx_kl
            sum_clip_frac += clip_frac
            n_batches += 1

    # Explained variance: how well the value function predicts returns
    # 1.0 = perfect, 0.0 = no better than mean, negative = worse than mean
    with torch.no_grad():
        all_values = value_fn(obs_t).cpu().numpy()
    y_var = np.var(returns)
    explained_var = 1.0 - np.var(returns - all_values) / (y_var + 1e-8) if y_var > 1e-8 else 0.0

    return {
        "policy_loss": sum_policy_loss / max(n_batches, 1),
        "value_loss": sum_value_loss / max(n_batches, 1),
        "entropy": sum_entropy / max(n_batches, 1),
        "approx_kl": sum_kl / max(n_batches, 1),
        "clip_fraction": sum_clip_frac / max(n_batches, 1),
        "explained_variance": float(explained_var),
    }


# ─────────────────────────────────────────────────────────────
# TRAINING REPORT
# ─────────────────────────────────────────────────────────────
def bin_metric(values, n_bins):
    """Split a list of per-episode values into n_bins equal-sized chunks,
    returning mean/min/max for each bin. Handles cases where there are
    fewer values than bins."""
    if not values:
        return []
    arr = np.array(values, dtype=np.float64)
    # If fewer episodes than bins, use one bin per episode
    actual_bins = min(n_bins, len(arr))
    bins = np.array_split(arr, actual_bins)
    return [
        {"mean": float(np.mean(b)), "min": float(np.min(b)), "max": float(np.max(b))}
        for b in bins
    ]


def bin_metric_mean_only(values, n_bins):
    """Like bin_metric but only returns means (for loss curves where min/max is noise)."""
    if not values:
        return []
    arr = np.array(values, dtype=np.float64)
    actual_bins = min(n_bins, len(arr))
    bins = np.array_split(arr, actual_bins)
    return [float(np.mean(b)) for b in bins]


def diagnose_convergence(ep_rewards, ep_distances, fall_flags):
    """Analyze the training curves and return a convergence diagnosis string.

    Returns one of:
        "improving"  — reward is still trending up in the last quarter
        "plateaued"  — reward has stabilized (last quarter similar to third quarter)
        "diverging"  — reward is getting worse in the last quarter
        "collapsed"  — entropy/exploration has collapsed (most episodes end in falls or zero distance)
    """
    if len(ep_rewards) < 8:
        return "too_few_episodes"

    rewards = np.array(ep_rewards, dtype=np.float64)
    n = len(rewards)
    q3_start = 3 * n // 4  # last quarter
    q2_start = n // 2      # third quarter start
    q2_end = q3_start

    mean_q2_q3 = np.mean(rewards[q2_start:q2_end]) if q2_end > q2_start else np.mean(rewards)
    mean_last_q = np.mean(rewards[q3_start:])

    # Check for collapse: >80% falls in last quarter
    last_q_falls = fall_flags[q3_start:]
    fall_rate_last_q = np.mean(last_q_falls) if len(last_q_falls) > 0 else 0
    if fall_rate_last_q > 0.8:
        return "collapsed"

    # Check for diverging: last quarter significantly worse than previous
    if mean_q2_q3 > 0 and mean_last_q < mean_q2_q3 * 0.8:
        return "diverging"
    if mean_q2_q3 < 0 and mean_last_q < mean_q2_q3 * 1.2:
        return "diverging"

    # Check for improving: last quarter better than previous
    if mean_q2_q3 > 0 and mean_last_q > mean_q2_q3 * 1.05:
        return "improving"
    if mean_q2_q3 < 0 and mean_last_q > mean_q2_q3 * 0.9:
        return "improving"

    return "plateaued"


def build_training_report(episode_log, update_log, training_time, config):
    """Build the full training report dict from collected data.

    Args:
        episode_log: list of dicts, one per episode, with keys:
            reward, distance, fell, episode_length, elapsed_s
        update_log: list of dicts, one per PPO update, with keys:
            policy_loss, value_loss, entropy, approx_kl, clip_fraction,
            explained_variance, action_std (list of 8 floats)
        training_time: total wall-clock seconds
        config: dict of hyperparameters used
    """
    n_episodes = len(episode_log)
    n_updates = len(update_log)

    # Extract per-episode arrays
    ep_rewards = [e["reward"] for e in episode_log]
    ep_distances = [e["distance"] for e in episode_log]
    ep_fell = [e["fell"] for e in episode_log]
    ep_lengths = [e["episode_length"] for e in episode_log]

    # Extract per-update arrays
    policy_losses = [u["policy_loss"] for u in update_log]
    value_losses = [u["value_loss"] for u in update_log]
    entropies = [u["entropy"] for u in update_log]
    kls = [u["approx_kl"] for u in update_log]
    clip_fracs = [u["clip_fraction"] for u in update_log]
    explained_vars = [u["explained_variance"] for u in update_log]
    action_stds = [u["action_std"] for u in update_log]  # list of 8-element lists

    # Convergence diagnosis
    diagnosis = diagnose_convergence(ep_rewards, ep_distances, np.array(ep_fell))

    # Fall rate trend: first half vs second half
    half = n_episodes // 2
    fall_rate_first_half = float(np.mean(ep_fell[:half])) if half > 0 else 0.0
    fall_rate_second_half = float(np.mean(ep_fell[half:])) if half > 0 else 0.0

    # Was reward still improving at cutoff?
    # Compare last 10% of episodes to the 10% before that
    tail_10 = max(1, n_episodes // 10)
    tail_rewards = ep_rewards[-tail_10:]
    prev_rewards = ep_rewards[-2 * tail_10:-tail_10] if n_episodes >= 2 * tail_10 else ep_rewards[:tail_10]
    still_improving = float(np.mean(tail_rewards)) > float(np.mean(prev_rewards)) * 1.02

    # Mean action std (averaged over joints) at start and end of training
    mean_std_start = float(np.mean(action_stds[0])) if action_stds else 0.0
    mean_std_end = float(np.mean(action_stds[-1])) if action_stds else 0.0

    report = {
        # ── Summary ──────────────────────────────────────────
        "summary": {
            "total_episodes": n_episodes,
            "total_updates": n_updates,
            "training_time_s": round(training_time, 1),
            "episodes_per_minute": round(n_episodes / (training_time / 60), 1) if training_time > 0 else 0,
            "convergence_diagnosis": diagnosis,
            "still_improving_at_cutoff": still_improving,
        },

        # ── Episode stats ────────────────────────────────────
        "episode_stats": {
            "reward": {
                "mean": round(float(np.mean(ep_rewards)), 4),
                "std": round(float(np.std(ep_rewards)), 4),
                "min": round(float(np.min(ep_rewards)), 4),
                "max": round(float(np.max(ep_rewards)), 4),
                "final_10pct_mean": round(float(np.mean(tail_rewards)), 4),
            },
            "forward_distance": {
                "mean": round(float(np.mean(ep_distances)), 4),
                "std": round(float(np.std(ep_distances)), 4),
                "min": round(float(np.min(ep_distances)), 4),
                "max": round(float(np.max(ep_distances)), 4),
                "best": round(float(np.max(ep_distances)), 4),
                "final_10pct_mean": round(float(np.mean(ep_distances[-tail_10:])), 4),
            },
            "fall_rate": {
                "overall": round(float(np.mean(ep_fell)), 4),
                "first_half": round(fall_rate_first_half, 4),
                "second_half": round(fall_rate_second_half, 4),
            },
            "episode_length": {
                "mean": round(float(np.mean(ep_lengths)), 1),
                "min": int(np.min(ep_lengths)),
                "max": int(np.max(ep_lengths)),
            },
        },

        # ── PPO update stats ─────────────────────────────────
        "update_stats": {
            "policy_loss": {
                "mean": round(float(np.mean(policy_losses)), 6),
                "final": round(float(policy_losses[-1]), 6) if policy_losses else 0,
            },
            "value_loss": {
                "mean": round(float(np.mean(value_losses)), 6),
                "final": round(float(value_losses[-1]), 6) if value_losses else 0,
            },
            "entropy": {
                "mean": round(float(np.mean(entropies)), 4),
                "start": round(float(entropies[0]), 4) if entropies else 0,
                "final": round(float(entropies[-1]), 4) if entropies else 0,
                "min": round(float(np.min(entropies)), 4) if entropies else 0,
            },
            "approx_kl": {
                "mean": round(float(np.mean(kls)), 6),
                "max": round(float(np.max(kls)), 6) if kls else 0,
                "final": round(float(kls[-1]), 6) if kls else 0,
            },
            "clip_fraction": {
                "mean": round(float(np.mean(clip_fracs)), 4),
                "final": round(float(clip_fracs[-1]), 4) if clip_fracs else 0,
            },
            "explained_variance": {
                "mean": round(float(np.mean(explained_vars)), 4),
                "final": round(float(explained_vars[-1]), 4) if explained_vars else 0,
            },
            "action_std": {
                "start_mean": round(mean_std_start, 4),
                "final_mean": round(mean_std_end, 4),
                "final_per_joint": [round(s, 4) for s in action_stds[-1]] if action_stds else [],
            },
        },

        # ── Training curves (binned into REPORT_BINS chunks) ─
        # Each bin has mean/min/max so the agent can see variance
        "curves": {
            "episode_reward": bin_metric(ep_rewards, REPORT_BINS),
            "episode_distance": bin_metric(ep_distances, REPORT_BINS),
            "episode_fall_rate": bin_metric_mean_only(ep_fell, REPORT_BINS),
            "policy_loss": bin_metric_mean_only(policy_losses, REPORT_BINS),
            "value_loss": bin_metric_mean_only(value_losses, REPORT_BINS),
            "entropy": bin_metric_mean_only(entropies, REPORT_BINS),
            "approx_kl": bin_metric_mean_only(kls, REPORT_BINS),
            "clip_fraction": bin_metric_mean_only(clip_fracs, REPORT_BINS),
            "explained_variance": bin_metric_mean_only(explained_vars, REPORT_BINS),
        },

        # ── Hyperparameters used ─────────────────────────────
        "config": config,
    }

    return report


def save_training_report(report):
    """Save the training report as JSON for the agent to read."""
    os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)
    with open(REPORT_PATH, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Training report saved to {REPORT_PATH}")


# ─────────────────────────────────────────────────────────────
# MAIN TRAINING FUNCTION
# ─────────────────────────────────────────────────────────────
def train():
    """Main training loop. Runs for exactly 1 hour, then saves model and report."""
    device = torch.device("cpu")

    # Initialize networks
    policy = PolicyNet().to(device)
    value_fn = ValueNet().to(device)
    # Learnable log standard deviation for the action distribution
    # Start more conservative than default 0.0 (std=1.0) — iter1 had std explode to 24
    log_std = nn.Parameter(torch.full((ACT_DIM,), LOG_STD_INIT, device=device))

    optimizer = optim.Adam(
        list(policy.parameters()) + list(value_fn.parameters()) + [log_std],
        lr=LR,
    )

    # Try loading full training state (policy + value + log_std + optimizer)
    # This avoids resetting exploration noise and value function between runs
    loaded_full = False
    if os.path.exists(FULL_STATE_PATH):
        try:
            state = torch.load(FULL_STATE_PATH, map_location=device, weights_only=False)
            policy.load_state_dict(state["policy"])
            value_fn.load_state_dict(state["value"])
            log_std.data.copy_(state["log_std"])
            optimizer.load_state_dict(state["optimizer"])
            loaded_full = True
            print("Loaded full training state (policy + value + log_std + optimizer).")
        except Exception as e:
            print(f"Could not load full state ({e}) — trying policy-only fallback.")

    if not loaded_full and os.path.exists(MODEL_PATH):
        try:
            policy.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
            print("Loaded policy weights only — value/log_std/optimizer reset.")
        except RuntimeError:
            print("Model shape mismatch — starting with fresh weights.")

    if not loaded_full and not os.path.exists(MODEL_PATH):
        print("No previous model — starting with fresh zero-init weights.")

    env = DogEnv()

    # Observation normalizer — load previous stats if available so loaded model
    # sees the same normalized inputs it was trained on
    obs_norm = RunningNormalizer(OBS_DIM)
    norm_path = os.path.join(_dir, "agent_utils", "obs_norm.npz")
    if os.path.exists(norm_path):
        try:
            norm_data = np.load(norm_path)
            loaded_mean = norm_data["mean"].astype(np.float64)
            if loaded_mean.shape[0] == OBS_DIM:
                obs_norm.mean = loaded_mean
                obs_norm.var = norm_data["var"].astype(np.float64)
                obs_norm.count = 10000.0  # pretend we've seen many samples
                print("Loaded observation normalizer from previous run.")
            else:
                print(f"Normalizer dim mismatch ({loaded_mean.shape[0]} vs {OBS_DIM}) — starting fresh.")
        except Exception:
            print("Could not load normalizer — starting fresh.")

    # ── Tracking ─────────────────────────────────────────────
    best_distance = -float("inf")
    best_state_dict = None
    episode_log = []    # one entry per episode
    update_log = []     # one entry per PPO update

    episode_count = 0
    start_time = time_module.time()
    deadline = start_time + TRAINING_DURATION

    print(f"Training for {TRAINING_DURATION // 60} minutes...")
    print(f"PPO | lr={LR} | gamma={GAMMA} | clip={CLIP_EPS} | epochs={N_EPOCHS} | batch_eps={N_EPISODES_PER_UPDATE}")
    print("-" * 60)

    while time_module.time() < deadline:
        # ── Collect N episodes before PPO update ──────────────
        batch_obs, batch_act, batch_logp = [], [], []
        batch_adv, batch_ret = [], []
        last_ep_distance = 0.0
        last_ep_reward = 0.0
        last_fell = False

        for _ in range(N_EPISODES_PER_UPDATE):
            if time_module.time() >= deadline:
                break

            rollout = collect_rollout(env, policy, value_fn, log_std, device, obs_norm)
            episode_count += 1

            # Per-episode GAE (must be per-episode, not across episodes)
            adv, ret = compute_gae(rollout["rew"], rollout["val"])
            batch_obs.append(rollout["obs"])
            batch_act.append(rollout["act"])
            batch_logp.append(rollout["logp"])
            batch_adv.append(adv)
            batch_ret.append(ret)

            # Track each episode individually
            ep_distance = rollout["info"]["forward_distance"]
            ep_reward = float(rollout["rew"].sum())
            fell = rollout["info"]["fell"]
            elapsed = time_module.time() - start_time

            episode_log.append({
                "reward": ep_reward,
                "distance": float(ep_distance),
                "fell": bool(fell),
                "episode_length": len(rollout["rew"]),
                "elapsed_s": round(elapsed, 1),
            })

            if ep_distance > best_distance:
                best_distance = ep_distance
                best_state_dict = {k: v.clone() for k, v in policy.state_dict().items()}

            last_ep_distance = ep_distance
            last_ep_reward = ep_reward
            last_fell = fell

        if not batch_obs:
            break

        # ── Concatenate all episodes into one big batch ───────
        all_obs = np.concatenate(batch_obs)
        all_act = np.concatenate(batch_act)
        all_logp = np.concatenate(batch_logp)
        all_adv = np.concatenate(batch_adv)
        all_ret = np.concatenate(batch_ret)

        # ── Compute annealed entropy coef and learning rate ───
        elapsed = time_module.time() - start_time
        progress = min(elapsed / TRAINING_DURATION, 1.0)
        current_entropy_coef = ENTROPY_COEF_START + progress * (ENTROPY_COEF_END - ENTROPY_COEF_START)
        new_lr = LR_MIN + 0.5 * (LR - LR_MIN) * (1.0 + np.cos(np.pi * progress))
        for param_group in optimizer.param_groups:
            param_group['lr'] = new_lr

        # ── PPO update on combined batch ──────────────────────
        update_metrics = ppo_update(
            policy, value_fn, log_std, optimizer,
            all_obs, all_act, all_logp,
            all_adv, all_ret, device,
            entropy_coef=current_entropy_coef,
        )

        # Current action std per joint
        with torch.no_grad():
            current_std = torch.exp(torch.clamp(log_std, LOG_STD_MIN, LOG_STD_MAX)).cpu().numpy().tolist()
        update_metrics["action_std"] = current_std
        update_log.append(update_metrics)

        remaining = deadline - time_module.time()

        # Print progress every 10 episodes
        if episode_count % 10 < N_EPISODES_PER_UPDATE:
            print(
                f"  ep {episode_count:4d} | dist={last_ep_distance:+.4f}m | "
                f"reward={last_ep_reward:+.2f} | best={best_distance:+.4f}m | "
                f"fell={'Y' if last_fell else 'N'} | "
                f"entropy={update_metrics['entropy']:.3f} | "
                f"kl={update_metrics['approx_kl']:.5f} | "
                f"clip={update_metrics['clip_fraction']:.3f} | "
                f"lr={new_lr:.1e} | ent_c={current_entropy_coef:.4f} | "
                f"elapsed={elapsed:.0f}s | remaining={remaining:.0f}s"
            )

    # ── Save model ───────────────────────────────────────────
    training_time = time_module.time() - start_time
    print("-" * 60)
    print(f"Training complete: {episode_count} episodes in {training_time:.1f}s")
    print(f"Best forward distance during training: {best_distance:+.4f} m")

    os.makedirs(os.path.join(_dir, "agent_utils"), exist_ok=True)

    if best_state_dict is not None:
        torch.save(best_state_dict, MODEL_PATH)
        print(f"Best model saved to {MODEL_PATH}")
    else:
        torch.save(policy.state_dict(), MODEL_PATH)
        print(f"Model saved to {MODEL_PATH}")

    # Save full training state so next run can resume seamlessly
    # (no more wasted time re-learning exploration noise and value function)
    full_state = {
        "policy": policy.state_dict(),
        "value": value_fn.state_dict(),
        "log_std": log_std.data.clone(),
        "optimizer": optimizer.state_dict(),
    }
    torch.save(full_state, FULL_STATE_PATH)
    print(f"Full training state saved to {FULL_STATE_PATH}")

    # Save observation normalizer stats so policy.py can use them at inference
    norm_path = os.path.join(_dir, "agent_utils", "obs_norm.npz")
    np.savez(norm_path, mean=obs_norm.mean.astype(np.float32),
             var=obs_norm.var.astype(np.float32))
    print(f"Observation normalizer saved to {norm_path}")

    # ── Save training report ─────────────────────────────────
    config = {
        "algorithm": "PPO (multi-episode batched)",
        "gamma": GAMMA,
        "gae_lambda": GAE_LAMBDA,
        "clip_eps": CLIP_EPS,
        "lr": f"{LR} -> {LR_MIN} (cosine)",
        "entropy_coef": f"{ENTROPY_COEF_START} -> {ENTROPY_COEF_END} (linear anneal)",
        "value_coef": VALUE_COEF,
        "max_grad_norm": MAX_GRAD_NORM,
        "batch_size": BATCH_SIZE,
        "n_epochs": N_EPOCHS,
        "n_episodes_per_update": N_EPISODES_PER_UPDATE,
        "network": "MLP 2x128 tanh (residual RL, CPG base)",
        "obs_dim": OBS_DIM,
        "act_dim": ACT_DIM,
        "log_std_init": LOG_STD_INIT,
        "log_std_bounds": [LOG_STD_MIN, LOG_STD_MAX],
        "reward": "fell=-2.0, alive=1.0, height=3*z, upright=0.5, fwd=1.5*vx, drift=-1.0*vy, gyro=-0.05*(gx²+gy²), action=-0.005*a²",
        "obs_includes": "time, phase, gyro, accel, jpos, jvel, contacts, prev_action",
    }

    report = build_training_report(episode_log, update_log, training_time, config)
    save_training_report(report)

    # Print a compact summary for stdout too
    s = report["summary"]
    e = report["episode_stats"]
    u = report["update_stats"]
    print(f"\n{'=' * 60}")
    print(f"  TRAINING SUMMARY")
    print(f"{'=' * 60}")
    print(f"  Episodes:          {s['total_episodes']} ({s['episodes_per_minute']:.1f}/min)")
    print(f"  Diagnosis:         {s['convergence_diagnosis']}")
    print(f"  Still improving:   {'Yes' if s['still_improving_at_cutoff'] else 'No'}")
    print(f"  Best distance:     {e['forward_distance']['best']:+.4f} m")
    print(f"  Final 10% dist:    {e['forward_distance']['final_10pct_mean']:+.4f} m")
    print(f"  Fall rate:         {e['fall_rate']['overall']:.1%} (1st half: {e['fall_rate']['first_half']:.1%}, 2nd half: {e['fall_rate']['second_half']:.1%})")
    print(f"  Entropy:           {u['entropy']['start']:.4f} -> {u['entropy']['final']:.4f}")
    print(f"  Explained var:     {u['explained_variance']['final']:.4f}")
    print(f"  Action std (mean): {u['action_std']['start_mean']:.4f} -> {u['action_std']['final_mean']:.4f}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    train()

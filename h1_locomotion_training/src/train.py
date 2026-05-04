"""
SAC (Soft Actor-Critic) Training for H1 Humanoid Robot Locomotion
This script trains an H1 robot to walk and run using MuJoCo physics simulation.
"""

import gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from tqdm import trange
from collections import deque
import random
import os
from pathlib import Path
from scipy.spatial.transform import Rotation as R
import json
from datetime import datetime

# Configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


class Config:
    """Training configuration"""
    # Network
    actor_hidden_dim = 256
    critic_hidden_dim = 256
    
    # Training
    learning_rate = 1e-4
    target_entropy_scale = 1.0
    gamma = 0.99  # discount factor
    tau = 0.005  # target network update rate
    
    # SAC
    num_g = 8  # number of action components
    num_g_critic = 8
    log_std_min = -2
    log_std_max = 2
    
    # Replay buffer
    replay_buffer_size = int(1e6)
    batch_size = 256
    
    # Training loop
    max_iterations = 40000
    episode_duration = 1000
    num_updates_per_step = 20
    
    # Rendering
    render_every = 1000
    save_model_every = 100
    
    # Robot control
    act_limit_scale = 0.25  # Scale action limit
    
    # Stability constraints
    max_inclination = 35.0  # degrees
    max_yaw = 45.0  # degrees
    min_height = 0.6  # meters
    
    # Energy penalty
    energy_penalty_scale = 0.000001
    
    # Data collection
    save_rewards = True
    save_plots = True


class Actor(nn.Module):
    """Actor network for SAC"""
    def __init__(self, obs_dim, act_dim, hidden_dim=256, num_g=8):
        super().__init__()
        self.l1 = nn.Linear(obs_dim, hidden_dim)
        self.l2 = nn.Linear(hidden_dim, act_dim)
        self.l3 = nn.Linear(hidden_dim, act_dim)
        self.log_std_layer = nn.Linear(obs_dim, act_dim)
        self.num_g = num_g

    def forward(self, obs):
        x = F.relu(self.l1(obs))
        mean = self.l2(x)
        log_std = torch.clamp(
            self.log_std_layer(obs),
            min=Config.log_std_min,
            max=Config.log_std_max
        )
        std = torch.exp(log_std)
        return mean, std, log_std

    def sample(self, obs):
        mean, std, log_std = self(obs)
        normal = torch.distributions.Normal(mean, std)
        x_t = normal.rsample()
        y_t = torch.tanh(x_t)
        
        # Get action limit from config
        act_limit = Config.act_limit_scale
        act_limit_tensor = torch.tensor(act_limit, dtype=torch.float32, device=obs.device)
        action = act_limit_tensor * y_t
        
        log_prob = normal.log_prob(x_t) - torch.log(
            act_limit_tensor * (1 - y_t.pow(2)) + 1e-6
        )
        return action, log_prob.sum(1), log_std


class Critic(nn.Module):
    """Critic network for SAC"""
    def __init__(self, obs_dim, act_dim, hidden_dim=256, num_g_critic=8):
        super().__init__()
        self.l1 = nn.Linear(act_dim + obs_dim, hidden_dim)
        self.l2 = nn.Linear(hidden_dim, hidden_dim * 2)
        self.l3 = nn.Linear(hidden_dim * 2, hidden_dim)
        self.l4 = nn.Linear(hidden_dim, 1)

    def forward(self, obs, act):
        x_input = torch.cat([act, obs], dim=-1)
        x = F.relu(self.l1(x_input))
        x = F.relu(self.l2(x))
        x = F.relu(self.l3(x))
        q_value = self.l4(x)
        return q_value.squeeze(-1), None


class ReplayBuffer:
    """Experience replay buffer"""
    def __init__(self, size=int(1e6)):
        self.buffer = deque(maxlen=int(size))

    def add(self, obs, act, rew, next_obs, done):
        self.buffer.append((obs, act, rew, next_obs, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        obs, act, rew, next_obs, done = map(np.stack, zip(*batch))
        return (
            torch.tensor(obs, dtype=torch.float32, device=device),
            torch.tensor(act, dtype=torch.float32, device=device),
            torch.tensor(rew, dtype=torch.float32, device=device),
            torch.tensor(next_obs, dtype=torch.float32, device=device),
            torch.tensor(done, dtype=torch.float32, device=device)
        )

    def __len__(self):
        return len(self.buffer)


def create_networks(obs_dim, act_dim):
    """Initialize actor and critic networks"""
    actor = Actor(obs_dim, act_dim, Config.actor_hidden_dim, Config.num_g).to(device)
    critic1 = Critic(obs_dim, act_dim, Config.critic_hidden_dim, Config.num_g_critic).to(device)
    critic2 = Critic(obs_dim, act_dim, Config.critic_hidden_dim, Config.num_g_critic).to(device)
    target_critic1 = Critic(obs_dim, act_dim, Config.critic_hidden_dim, Config.num_g_critic).to(device)
    target_critic2 = Critic(obs_dim, act_dim, Config.critic_hidden_dim, Config.num_g_critic).to(device)
    
    target_critic1.load_state_dict(critic1.state_dict())
    target_critic2.load_state_dict(critic2.state_dict())
    
    return actor, critic1, critic2, target_critic1, target_critic2


def create_optimizers(actor, critic1, critic2):
    """Create Adam optimizers"""
    actor_opt = torch.optim.Adam(actor.parameters(), lr=Config.learning_rate)
    critic1_opt = torch.optim.Adam(critic1.parameters(), lr=Config.learning_rate)
    critic2_opt = torch.optim.Adam(critic2.parameters(), lr=Config.learning_rate)
    log_alpha = torch.tensor(0.0, requires_grad=True, device=device)
    alpha_opt = torch.optim.Adam([log_alpha], lr=Config.learning_rate)
    
    return actor_opt, critic1_opt, critic2_opt, log_alpha, alpha_opt


def update_networks(
    buffer, actor, critic1, critic2, target_critic1, target_critic2,
    actor_opt, critic1_opt, critic2_opt, alpha_opt, log_alpha, batch_size
):
    """Update actor and critic networks"""
    obs, act, rew, next_obs, done = buffer.sample(batch_size)
    
    # Update critics
    with torch.no_grad():
        next_act, next_logp, _ = actor.sample(next_obs)
        q1_target, _ = target_critic1(next_obs, next_act)
        q2_target, _ = target_critic2(next_obs, next_act)
        q_target = torch.min(q1_target, q2_target) - torch.exp(log_alpha) * next_logp
        y = rew + Config.gamma * (1 - done) * q_target
    
    q1, _ = critic1(obs, act)
    q2, _ = critic2(obs, act)
    critic1_loss = F.mse_loss(q1, y)
    critic2_loss = F.mse_loss(q2, y)
    
    critic1_opt.zero_grad()
    critic1_loss.backward()
    critic1_opt.step()
    
    critic2_opt.zero_grad()
    critic2_loss.backward()
    critic2_opt.step()
    
    # Update actor
    new_act, logp, _ = actor.sample(obs)
    q1_pi, _ = critic1(obs, new_act)
    q2_pi, _ = critic2(obs, new_act)
    q_pi = torch.min(q1_pi, q2_pi)
    actor_loss = (torch.exp(log_alpha) * logp - q_pi).mean()
    
    actor_opt.zero_grad()
    actor_loss.backward()
    actor_opt.step()
    
    # Update temperature
    target_entropy = -act_dim * Config.target_entropy_scale
    alpha_loss = -(log_alpha * (logp + target_entropy).detach()).mean()
    alpha_opt.zero_grad()
    alpha_loss.backward()
    alpha_opt.step()
    
    # Update target networks
    for target_param, param in zip(target_critic1.parameters(), critic1.parameters()):
        target_param.data.copy_(
            Config.tau * param.data + (1 - Config.tau) * target_param.data
        )
    for target_param, param in zip(target_critic2.parameters(), critic2.parameters()):
        target_param.data.copy_(
            Config.tau * param.data + (1 - Config.tau) * target_param.data
        )


def calculate_reward(state, action, model, config=Config):
    """Calculate reward based on forward velocity, stability, and energy"""
    # Reward for forward velocity
    forward_velocity = state.qvel[0]
    reward = forward_velocity
    
    # Optional: subtract energy penalty
    # energy_penalty = config.energy_penalty_scale * np.sum(np.square(action))
    # reward -= energy_penalty
    
    return reward


def check_episode_termination(state, model, config=Config):
    """Check if episode should terminate"""
    # Extract orientation from quaternion
    orientation_quat = state.qpos[3:7]
    rotation = R.from_quat([
        orientation_quat[1], orientation_quat[2],
        orientation_quat[3], orientation_quat[0]
    ])
    euler_angles = rotation.as_euler('xyz', degrees=True)
    pitch, roll, yaw = euler_angles[1], euler_angles[0], euler_angles[2]
    
    # Check termination conditions
    if abs(pitch) > config.max_inclination or abs(roll) > config.max_inclination:
        return True, "Exceeded inclination limit"
    
    if abs(yaw) > config.max_yaw:
        return True, "Exceeded yaw limit"
    
    if state.qpos[2] < config.min_height:
        return True, "Robot fell down"
    
    return False, ""


def run_training(model_path="robot_models/unitree_h1/scene.xml"):
    """Main training loop"""
    try:
        import mujoco
    except ImportError:
        print("Error: mujoco not installed. Install it with: pip install mujoco")
        return
    
    # Load model
    print(f"Loading model from: {model_path}")
    model = mujoco.MjModel.from_xml_path(str(model_path))
    data = mujoco.MjData(model)
    
    # Get dimensions
    obs_dim = model.nq + model.nv
    act_dim = model.nu
    
    print(f"Observation dimension: {obs_dim}")
    print(f"Action dimension: {act_dim}")
    
    # Create networks
    actor, critic1, critic2, target_critic1, target_critic2 = create_networks(obs_dim, act_dim)
    actor_opt, critic1_opt, critic2_opt, log_alpha, alpha_opt = create_optimizers(
        actor, critic1, critic2
    )
    
    # Create replay buffer
    buffer = ReplayBuffer(Config.replay_buffer_size)
    
    # Training statistics
    rewards_list = []
    buffer_sizes = []
    reward_averages = []
    x_positions = []
    
    # Create output directories
    os.makedirs("models", exist_ok=True)
    os.makedirs("plots", exist_ok=True)
    
    # Save configuration
    config_dict = {k: v for k, v in Config.__dict__.items() if not k.startswith('_')}
    with open("training_config.json", "w") as f:
        json.dump(config_dict, f, indent=2)
    
    print("\n" + "="*60)
    print("Starting H1 Locomotion Training")
    print("="*60 + "\n")
    
    total_frames = 0
    
    for iteration in trange(Config.max_iterations):
        # Reset environment
        mujoco.mj_resetData(model, data)
        obs = np.concatenate((data.qpos, data.qvel), axis=0)
        
        episode_reward = 0.0
        episode_x_positions = []
        
        done = False
        
        for t in range(Config.episode_duration):
            total_frames += 1
            
            # Select action
            obs_torch = torch.tensor(obs, dtype=torch.float32).unsqueeze(0).to(device)
            with torch.no_grad():
                action, _, _ = actor.sample(obs_torch)
                action = action.squeeze().cpu().numpy()
            
            # Execute action
            data.ctrl[:] = action
            mujoco.mj_step(model, data)
            
            # Calculate reward
            reward = calculate_reward(data, action)
            
            # Get next state
            next_obs = np.concatenate((data.qpos, data.qvel), axis=0)
            
            # Check termination
            is_done, reason = check_episode_termination(data, model)
            
            # Store experience
            buffer.add(obs, action, reward, next_obs, is_done)
            
            # Update statistics
            episode_reward += reward
            episode_x_positions.append(data.qpos[0])
            
            obs = next_obs
            
            if is_done:
                break
        
        # Update networks
        if len(buffer) >= Config.batch_size:
            for _ in range(Config.num_updates_per_step):
                update_networks(
                    buffer, actor, critic1, critic2, target_critic1, target_critic2,
                    actor_opt, critic1_opt, critic2_opt, alpha_opt, log_alpha,
                    Config.batch_size
                )
        
        # Track statistics
        rewards_list.append(episode_reward)
        buffer_sizes.append(total_frames)
        reward_averages.append(np.mean(rewards_list[-100:]))
        
        if episode_x_positions:
            x_positions.append(np.mean(episode_x_positions))
        
        # Periodic logging and saving
        if (iteration + 1) % Config.save_model_every == 0:
            print(f"\nIteration {iteration + 1}/{Config.max_iterations}")
            print(f"  Average Reward (last 100): {reward_averages[-1]:.3f}")
            print(f"  Buffer Size: {len(buffer)}")
            print(f"  Mean X Position: {x_positions[-1] if x_positions else 0:.3f}")
            
            # Save model
            torch.save({
                'actor': actor.state_dict(),
                'critic1': critic1.state_dict(),
                'critic2': critic2.state_dict(),
                'iteration': iteration
            }, f"models/sac_agent_{iteration}_h1.pth")
            
            # Save statistics
            if Config.save_rewards:
                np.save("rewards.npy", np.array(rewards_list))
                np.save("buffer_sizes.npy", np.array(buffer_sizes))
                np.save("x_positions.npy", np.array(x_positions))
            
            # Plot training progress
            if Config.save_plots and (iteration + 1) % (Config.save_model_every * 5) == 0:
                plt.figure(figsize=(12, 4))
                
                plt.subplot(131)
                plt.plot(buffer_sizes, rewards_list, alpha=0.5, label='Episode Reward')
                plt.plot(buffer_sizes, reward_averages, label='Avg (last 100)')
                plt.xlabel('Frames')
                plt.ylabel('Reward')
                plt.title('Training Progress')
                plt.legend()
                
                plt.subplot(132)
                plt.plot(x_positions)
                plt.xlabel('Iteration')
                plt.ylabel('Mean X Position')
                plt.title('Forward Progress')
                
                plt.subplot(133)
                plt.plot(reward_averages)
                plt.xlabel('Iteration')
                plt.ylabel('Average Reward')
                plt.title('Smoothed Reward')
                
                plt.tight_layout()
                plot_file = f"plots/training_{iteration}.png"
                plt.savefig(plot_file)
                plt.close()
    
    print("\n" + "="*60)
    print("Training completed!")
    print("="*60)
    
    return rewards_list, buffer_sizes, x_positions


if __name__ == "__main__":
    run_training()

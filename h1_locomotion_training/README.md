# H1 Humanoid Robot Locomotion Training

Train a H1 humanoid robot to walk and run in MuJoCo simulation using Soft Actor-Critic (SAC) reinforcement learning.

![H1 Robot](robot_models/unitree_h1/h1.png)

## Overview

This repository contains a complete training pipeline for teaching the Unitree H1 humanoid robot to perform locomotion tasks (walking and running) using SAC reinforcement learning. The training is performed in the MuJoCo physics simulator.

### Key Features
- **SAC Algorithm**: State-of-the-art off-policy RL algorithm with automatic entropy adjustment
- **Stable Training**: Temperature-based entropy regularization for stable convergence
- **Configurable**: Easy-to-modify training configuration
- **Monitoring**: Real-time training statistics and periodic checkpoints
- **Pre-trained Models**: Optional pre-trained model weights included

## Requirements

### System Requirements
- Python 3.8+
- 8GB+ RAM recommended
- GPU recommended for faster training (CUDA-compatible GPU)

### Dependencies

Install required packages:

```bash
pip install -r requirements.txt
```

### MuJoCo Installation

MuJoCo requires a valid license (free for users since version 2.1). Install it with:

```bash
pip install mujoco
```

For macOS with Apple Silicon:
```bash
pip install mujoco==2.3.7
```

## Project Structure

```
h1_locomotion_training/
├── src/
│   ├── train.py              # Main training script
│   └── utils.py              # Utility functions (optional)
├── robot_models/
│   └── unitree_h1/
│       ├── scene.xml         # MuJoCo scene configuration
│       ├── h1.xml            # H1 robot model
│       ├── assets/           # Robot mesh files
│       └── README.md         # Robot model documentation
├── models/                   # Trained model checkpoints (auto-created)
├── plots/                    # Training plots (auto-created)
├── training_config.json      # Configuration used for training (auto-created)
├── requirements.txt          # Python dependencies
└── README.md                 # This file
```

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run Training

Start training the H1 robot:

```bash
cd src
python train.py
```

The script will:
- Load the H1 robot model
- Initialize neural networks (Actor and Critic)
- Begin the training loop
- Save models every 100 iterations
- Generate training plots every 500 iterations

### 3. Monitor Training

Training progress is printed to console every 100 iterations showing:
- Average reward (last 100 episodes)
- Replay buffer size
- Mean forward position achieved

## Training Configuration

The training configuration is defined in `src/train.py` in the `Config` class. Key parameters:

```python
class Config:
    # Network sizes
    actor_hidden_dim = 256
    critic_hidden_dim = 256
    
    # Learning rates
    learning_rate = 1e-4
    
    # Training
    max_iterations = 40000
    episode_duration = 1000
    batch_size = 256
    
    # Rewards & Physics
    gamma = 0.99                    # Discount factor
    max_inclination = 35.0          # Max robot tilt (degrees)
    min_height = 0.6                # Minimum robot height (meters)
```

### Modifying Configuration

Edit `src/train.py` to modify:

1. **Network Architecture**: Change `actor_hidden_dim`, `critic_hidden_dim`
2. **Learning Rate**: Adjust `learning_rate` (typical: 1e-3 to 1e-5)
3. **Training Duration**: Change `max_iterations` and `episode_duration`
4. **Reward Function**: Modify `calculate_reward()` function
5. **Stability Constraints**: Adjust `max_inclination`, `max_yaw`, `min_height`

Example - To train longer with smaller learning rate:

```python
class Config:
    learning_rate = 5e-5          # Smaller learning rate
    max_iterations = 100000        # Train for more iterations
    episode_duration = 2000        # Longer episodes
```

## Understanding the Training

### SAC Algorithm

The Soft Actor-Critic algorithm consists of three components:

1. **Actor Network**: Learns the policy (action distribution) to maximize rewards
2. **Critic Networks**: Two identical networks that estimate the value of state-action pairs
3. **Temperature Parameter**: Automatically adjusts exploration vs. exploitation trade-off

### Reward Function

The robot receives reward based on:
- **Positive**: Forward velocity of the robot (encouraging locomotion)
- **Termination**: Episode ends if:
  - Robot tilts too much (pitch/roll > 35°)
  - Robot falls below 0.6m height
  - Robot rotates too much (yaw > 45°)

Modify the `calculate_reward()` function to change reward structure.

### Output Files

During training, the following files are created:

- `models/sac_agent_{iteration}_h1.pth`: Model checkpoint at each save point
- `training_config.json`: Configuration used for this training run
- `rewards.npy`: Array of episode rewards
- `buffer_sizes.npy`: Training progress (number of frames)
- `x_positions.npy`: Average forward position per episode
- `plots/training_{iteration}.png`: Training progress plots

## Using Trained Models

### Loading a Saved Model

```python
import torch
from src.train import Actor, Config

# Load model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
actor = Actor(obs_dim=58, act_dim=10).to(device)

checkpoint = torch.load("models/sac_agent_39999_h1.pth", map_location=device)
actor.load_state_dict(checkpoint['actor'])
actor.eval()

# Use for inference
obs_torch = torch.tensor(obs, dtype=torch.float32).unsqueeze(0).to(device)
with torch.no_grad():
    action, _, _ = actor.sample(obs_torch)
```

### Testing a Model

Create a simple evaluation script:

```python
import numpy as np
import torch
import mujoco
from pathlib import Path
from src.train import Actor, Config

def evaluate_model(model_path, num_episodes=5):
    # Load model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    actor = Actor(obs_dim=58, act_dim=10).to(device)
    checkpoint = torch.load(model_path, map_location=device)
    actor.load_state_dict(checkpoint['actor'])
    actor.eval()
    
    # Load environment
    model = mujoco.MjModel.from_xml_path("robot_models/unitree_h1/scene.xml")
    data = mujoco.MjData(model)
    
    episode_rewards = []
    
    for episode in range(num_episodes):
        mujoco.mj_resetData(model, data)
        obs = np.concatenate((data.qpos, data.qvel), axis=0)
        episode_reward = 0
        
        for t in range(Config.episode_duration):
            obs_torch = torch.tensor(obs, dtype=torch.float32).unsqueeze(0).to(device)
            with torch.no_grad():
                action, _, _ = actor.sample(obs_torch)
                action = action.squeeze().cpu().numpy()
            
            data.ctrl[:] = action
            mujoco.mj_step(model, data)
            
            next_obs = np.concatenate((data.qpos, data.qvel), axis=0)
            reward = data.qvel[0]  # Forward velocity
            episode_reward += reward
            obs = next_obs
        
        episode_rewards.append(episode_reward)
        print(f"Episode {episode + 1}: {episode_reward:.2f}")
    
    print(f"\nAverage: {np.mean(episode_rewards):.2f}")

if __name__ == "__main__":
    evaluate_model("models/sac_agent_39999_h1.pth")
```

## Troubleshooting

### MuJoCo License Error

```
RuntimeError: License initialization failed.
```

Solution: Free license is included since MuJoCo 2.1. Make sure you have the latest version:

```bash
pip install --upgrade mujoco
```

### CUDA/GPU Issues

If you want to force CPU:

```python
# Edit src/train.py
device = torch.device("cpu")  # Force CPU
```

### Out of Memory

If you get CUDA out of memory errors:

1. Reduce `batch_size` in Config (e.g., 128 or 64)
2. Reduce `replay_buffer_size`
3. Run on CPU instead
4. Use a machine with more GPU memory

### Slow Training

- Ensure you're using GPU (check `Using device: ...` output)
- Reduce `num_updates_per_step` to train faster but potentially less stable
- Reduce `episode_duration` for shorter episodes

## Advanced Usage

### Custom Reward Functions

Edit `calculate_reward()` in `src/train.py`:

```python
def calculate_reward(state, action, model, config=Config):
    """Calculate reward based on forward velocity, stability, and energy"""
    # Current forward velocity
    forward_velocity = state.qvel[0]
    reward = forward_velocity
    
    # Add bonus for running (high velocity)
    if forward_velocity > 2.0:
        reward += 0.1
    
    # Add energy penalty
    energy_penalty = config.energy_penalty_scale * np.sum(np.square(action))
    reward -= energy_penalty
    
    return reward
```

### Multi-Directional Locomotion

To train the robot to walk in multiple directions, modify the reward function to include directional targets:

```python
def calculate_reward_directional(state, action, target_direction, config=Config):
    # Get forward and sideways velocities
    forward_vel = state.qvel[0]
    sideways_vel = state.qvel[1]
    
    # Calculate velocity component in target direction
    vel_magnitude = np.sqrt(forward_vel**2 + sideways_vel**2)
    
    # Reward based on directional velocity
    reward = vel_magnitude
    
    return reward
```

### Curriculum Learning

Gradually increase training difficulty:

```python
if iteration < 10000:
    config.max_inclination = 40  # Easier balance
elif iteration < 30000:
    config.max_inclination = 35  # Medium difficulty
else:
    config.max_inclination = 30  # Hard
```

## Performance Tips

1. **Use GPU**: Training is 5-10x faster on NVIDIA GPUs
2. **Batch Processing**: Larger batch sizes can improve training stability
3. **Learning Rate**: Start with 1e-4 and reduce if training is unstable
4. **Warm-up**: Let the replay buffer collect some experiences before training

## References

- [Soft Actor-Critic Paper](https://arxiv.org/abs/1801.01290)
- [MuJoCo Documentation](https://mujoco.readthedocs.io/)
- [Unitree Robotics](https://www.unitree.com/)
- [PyTorch Documentation](https://pytorch.org/docs/)

## Citation

If you use this code in your research, please cite:

```bibtex
@article{haarnoja2018soft,
  title={Soft actor-critic: Off-policy deep reinforcement learning with a stochastic actor},
  author={Haarnoja, Tuomas and Zhou, Aurick and Abbeel, Pieter and Levine, Sergey},
  journal={International Conference on Machine Learning},
  pages={1861--1870},
  year={2018},
  organization={PMLR}
}
```

## License

This project is provided as-is for research and educational purposes.

## Support

For issues or questions:

1. Check the Troubleshooting section
2. Review the training output for error messages
3. Check MuJoCo and PyTorch documentation
4. Ensure all dependencies are correctly installed

## Authors

- Training pipeline and SAC implementation based on research at [Your Institution]
- H1 robot model provided by Unitree Robotics

---

**Happy Training! 🤖**

For the latest updates and pre-trained models, visit: [Your Repository URL]

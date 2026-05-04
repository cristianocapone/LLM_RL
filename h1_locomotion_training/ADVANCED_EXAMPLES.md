# Advanced Usage Examples

This document contains advanced usage examples and customization patterns for the H1 training pipeline.

## Table of Contents
1. [Custom Reward Functions](#custom-reward-functions)
2. [Multi-Task Learning](#multi-task-learning)
3. [Model Fine-Tuning](#model-fine-tuning)
4. [Curriculum Learning](#curriculum-learning)
5. [Advanced Analysis](#advanced-analysis)

## Custom Reward Functions

### Example 1: Encourage Running (High Velocity)

```python
# In src/train.py, modify the calculate_reward() function:

def calculate_reward(state, action, model, config=Config):
    """Reward high-speed forward locomotion"""
    forward_velocity = state.qvel[0]
    
    # Base reward for movement
    reward = forward_velocity
    
    # Bonus for running (velocity > 2 m/s)
    if forward_velocity > 2.0:
        reward += 0.5
    
    # Energy penalty (encourage efficiency)
    energy = np.sum(np.square(action))
    reward -= 0.0001 * energy
    
    return reward
```

### Example 2: Energy-Efficient Walking

```python
def calculate_reward(state, action, model, config=Config):
    """Reward forward progress while minimizing energy"""
    forward_velocity = state.qvel[0]
    energy = np.sum(np.square(action))
    
    # Smooth locomotion without wasting energy
    reward = forward_velocity - 0.001 * energy
    
    return reward
```

### Example 3: Multi-Directional Locomotion

```python
def calculate_reward_multi_direction(state, action, target_direction, config=Config):
    """Reward movement in a specific direction"""
    # target_direction: np.array([x_goal, y_goal, 0])
    
    # Current velocity
    vx, vy = state.qvel[0], state.qvel[1]
    current_velocity = np.array([vx, vy])
    
    # Target direction (normalized)
    target_dir_norm = target_direction / (np.linalg.norm(target_direction) + 1e-6)
    
    # Dot product (reward for moving in target direction)
    directional_reward = np.dot(current_velocity, target_dir_norm)
    
    # Penalize deviation
    speed = np.linalg.norm(current_velocity)
    reward = max(directional_reward, 0) - 0.1 * abs(speed - 2.0)
    
    return reward
```

### Example 4: Gait Learning

```python
def calculate_reward_with_gait_regularization(state, action, model, config=Config):
    """Reward smooth, symmetric gaits"""
    forward_velocity = state.qvel[0]
    
    # Get leg joint positions to analyze gait symmetry
    # Assuming joints are arranged: left_hip, left_knee, left_ankle, right_hip, ...
    left_leg = state.qpos[7:10]      # Left leg joints
    right_leg = state.qpos[10:13]    # Right leg joints
    
    # Encourage symmetric gait
    symmetry = -np.sum(np.square(left_leg - right_leg))
    
    reward = forward_velocity + 0.1 * symmetry
    
    return reward
```

## Multi-Task Learning

### Train on Multiple Tasks

```python
# Modified training loop to support multiple tasks

def run_training_multi_task(tasks=['walking', 'running', 'standing']):
    """Train agent on multiple locomotion tasks"""
    import mujoco
    from src.train import (
        Actor, Critic, ReplayBuffer, Config, update_networks
    )
    
    model = mujoco.MjModel.from_xml_path("robot_models/unitree_h1/scene.xml")
    data = mujoco.MjData(model)
    
    obs_dim = model.nq + model.nv
    act_dim = model.nu
    
    # Create separate actors and critics for each task
    actors = {task: Actor(obs_dim, act_dim) for task in tasks}
    critics = {task: (Critic(obs_dim, act_dim), Critic(obs_dim, act_dim)) 
               for task in tasks}
    
    buffers = {task: ReplayBuffer() for task in tasks}
    
    current_task = tasks[0]
    
    for iteration in range(40000):
        # Cycle through tasks
        if iteration % 1000 == 0:
            current_task = tasks[(iteration // 1000) % len(tasks)]
            print(f"Switching to task: {current_task}")
        
        # Standard training loop with task-specific networks...
        # [Training code similar to original but using task-specific networks]
```

## Model Fine-Tuning

### Transfer Learning from Pre-Trained Model

```python
# Fine-tune a pre-trained model for a new task

import torch
from src.train import Actor, Critic, Config

def fine_tune_model(pretrained_path, learning_rate=5e-5, num_iterations=10000):
    """Fine-tune a model on a new task"""
    
    # Load pre-trained model
    checkpoint = torch.load(pretrained_path)
    actor = Actor(obs_dim=58, act_dim=10)
    actor.load_state_dict(checkpoint['actor'])
    
    # Use lower learning rate for fine-tuning
    optimizer = torch.optim.Adam(actor.parameters(), lr=learning_rate)
    
    # Run training with new task but initialized from pre-trained weights
    # This typically converges much faster than training from scratch
    
    print(f"Starting fine-tuning from {pretrained_path}")
    print(f"Learning rate: {learning_rate}")
    print(f"Iterations: {num_iterations}")
    
    # Training loop here...
```

## Curriculum Learning

### Progressive Difficulty

```python
# Gradually increase difficulty during training

class AdaptiveConfig:
    """Configuration that changes with training progress"""
    
    def __init__(self):
        self.max_inclination = 40.0  # Start easy
        self.min_height = 0.5
        self.max_episode_duration = 500
    
    def update(self, iteration):
        """Update constraints based on training progress"""
        progress = iteration / 40000  # 0 to 1
        
        # Gradually make balance harder
        self.max_inclination = 40.0 - (10.0 * progress)
        
        # Gradually make episodes longer
        self.max_episode_duration = int(500 + (500 * progress))
        
        # Gradually increase minimum height
        self.min_height = 0.5 + (0.1 * progress)
        
        return self

def run_training_with_curriculum():
    """Training with progressive difficulty"""
    adaptive_config = AdaptiveConfig()
    
    for iteration in range(40000):
        # Update difficulty
        adaptive_config.update(iteration)
        
        if iteration % 1000 == 0:
            print(f"Iteration {iteration}: "
                  f"max_tilt={adaptive_config.max_inclination:.1f}°, "
                  f"max_duration={adaptive_config.max_episode_duration}, "
                  f"min_height={adaptive_config.min_height:.2f}m")
        
        # Training loop with updated constraints...
```

## Advanced Analysis

### Plot Training Convergence

```python
import matplotlib.pyplot as plt
import numpy as np

def plot_training_analysis(rewards_file='rewards.npy'):
    """Analyze training convergence"""
    
    rewards = np.load(rewards_file)
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    
    # Plot 1: Raw rewards
    axes[0, 0].plot(rewards)
    axes[0, 0].set_title('Episode Rewards')
    axes[0, 0].set_xlabel('Episode')
    axes[0, 0].set_ylabel('Reward')
    
    # Plot 2: Moving average
    window = 100
    moving_avg = np.convolve(rewards, np.ones(window)/window, mode='valid')
    axes[0, 1].plot(moving_avg)
    axes[0, 1].set_title(f'Moving Average (window={window})')
    axes[0, 1].set_xlabel('Episode')
    
    # Plot 3: Histogram
    axes[1, 0].hist(rewards, bins=50)
    axes[1, 0].set_title('Reward Distribution')
    axes[1, 0].set_xlabel('Reward')
    
    # Plot 4: Convergence rate
    recent = rewards[-1000:]
    old = rewards[:1000]
    axes[1, 1].boxplot([old, recent], labels=['First 1000', 'Last 1000'])
    axes[1, 1].set_title('Convergence Comparison')
    axes[1, 1].set_ylabel('Reward')
    
    plt.tight_layout()
    plt.savefig('training_analysis.png', dpi=150)
    print(f"Analysis saved to training_analysis.png")
    print(f"Mean reward (first 1000): {old.mean():.2f}")
    print(f"Mean reward (last 1000): {recent.mean():.2f}")
    print(f"Improvement: {(recent.mean() - old.mean()):.2f}")

# Run analysis
plot_training_analysis()
```

### Compare Multiple Models

```python
def compare_models(model_paths):
    """Evaluate and compare multiple trained models"""
    from src.evaluate import ModelEvaluator
    
    results = {}
    
    for path in model_paths:
        evaluator = ModelEvaluator(path)
        stats = evaluator.evaluate_multiple(num_episodes=20)
        results[path.stem] = stats
    
    # Print comparison table
    print("\nModel Comparison:")
    print("-" * 60)
    print(f"{'Model':<30} {'Reward':<12} {'Distance':<12} {'Success':<8}")
    print("-" * 60)
    
    for name, stats in results.items():
        print(f"{name:<30} "
              f"{stats['mean_reward']:<12.2f} "
              f"{stats['avg_distance']:<12.2f}m "
              f"{stats['success_rate']*100:<8.1f}%")

# Compare models
model_paths = [
    Path('models/sac_agent_23999_h1.pth'),
    Path('models/sac_agent_39999_h1.pth'),
]
compare_models(model_paths)
```

### Video Generation

```python
def generate_episode_video(model_path, output_path='episode.mp4', fps=30):
    """Record and save an episode to video"""
    import mujoco
    from pathlib import Path
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load model
    actor = Actor(obs_dim=58, act_dim=10).to(device)
    checkpoint = torch.load(model_path)
    actor.load_state_dict(checkpoint['actor'])
    actor.eval()
    
    # Load environment
    model = mujoco.MjModel.from_xml_path("robot_models/unitree_h1/scene.xml")
    data = mujoco.MjData(model)
    
    # Setup renderer
    renderer = mujoco.Renderer(model, height=480, width=640)
    
    frames = []
    mujoco.mj_resetData(model, data)
    obs = np.concatenate((data.qpos, data.qvel), axis=0)
    
    for t in range(1000):
        # Get action
        obs_torch = torch.tensor(obs, dtype=torch.float32).unsqueeze(0).to(device)
        with torch.no_grad():
            action, _, _ = actor.sample(obs_torch)
            action = action.squeeze().cpu().numpy()
        
        # Step simulation
        data.ctrl[:] = action
        mujoco.mj_step(model, data)
        
        # Render
        camera = mujoco.MjvCamera()
        mujoco.mjv_defaultFreeCamera(model, camera)
        camera.distance = 3.0
        camera.lookat[:] = data.qpos[:3]
        
        renderer.update_scene(data, camera)
        frames.append(renderer.render())
        
        obs = np.concatenate((data.qpos, data.qvel), axis=0)
    
    # Save video
    import mediapy as media
    media.write_video(output_path, frames, fps=fps)
    print(f"Video saved to {output_path}")

# Generate video
generate_episode_video('models/sac_agent_39999_h1.pth')
```

## Hyperparameter Sweep

```python
def run_hyperparameter_sweep():
    """Test different hyperparameters"""
    
    learning_rates = [1e-5, 5e-5, 1e-4, 5e-4]
    batch_sizes = [128, 256, 512]
    
    results = {}
    
    for lr in learning_rates:
        for bs in batch_sizes:
            print(f"Training with lr={lr}, batch_size={bs}")
            
            # Modify Config
            Config.learning_rate = lr
            Config.batch_size = bs
            
            # Run training
            from src.train import run_training
            rewards, _, _ = run_training()
            
            # Store results
            key = f"lr={lr}_bs={bs}"
            results[key] = np.mean(rewards[-1000:])  # Final performance
    
    # Print results
    print("\nHyperparameter Sweep Results:")
    for key, final_reward in sorted(results.items(), 
                                     key=lambda x: x[1], 
                                     reverse=True):
        print(f"{key}: {final_reward:.2f}")

# Run sweep
# run_hyperparameter_sweep()
```

---

For more information, see [README.md](README.md) and [QUICKSTART.md](QUICKSTART.md).

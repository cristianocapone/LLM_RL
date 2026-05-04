"""
Model Inference and Evaluation Script
Evaluate trained H1 models on locomotion tasks
"""

import numpy as np
import torch
import mujoco
from pathlib import Path
from scipy.spatial.transform import Rotation as R
import argparse
import json
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.train import Actor, Config


class ModelEvaluator:
    def __init__(self, model_path, config_path=None, use_gpu=True):
        """
        Initialize evaluator with a trained model
        
        Args:
            model_path: Path to saved .pth model
            config_path: Path to training_config.json (optional)
            use_gpu: Whether to use GPU
        """
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() and use_gpu else "cpu"
        )
        print(f"Using device: {self.device}")
        
        # Load configuration
        if config_path and Path(config_path).exists():
            with open(config_path) as f:
                self.config_dict = json.load(f)
        else:
            self.config_dict = {}
        
        # Initialize actor network
        self.obs_dim = 58  # nq=7 + nv=18 + other states
        self.act_dim = 10  # Number of actuators
        
        self.actor = Actor(self.obs_dim, self.act_dim).to(self.device)
        
        # Load weights
        checkpoint = torch.load(model_path, map_location=self.device)
        self.actor.load_state_dict(checkpoint['actor'])
        self.actor.eval()
        
        print(f"Model loaded successfully from {model_path}")
        
        # Load environment
        model_xml = Path("robot_models/unitree_h1/scene.xml")
        if not model_xml.exists():
            raise FileNotFoundError(f"Robot model not found at {model_xml}")
        
        self.model = mujoco.MjModel.from_xml_path(str(model_xml))
        self.obs_dim = self.model.nq + self.model.nv
        self.act_dim = self.model.nu
        
        print(f"Environment loaded: obs_dim={self.obs_dim}, act_dim={self.act_dim}")
    
    def evaluate_episode(self, max_steps=None, deterministic=False, verbose=False):
        """
        Run a single evaluation episode
        
        Args:
            max_steps: Maximum steps (default: Config.episode_duration)
            deterministic: Use mean action (no sampling)
            verbose: Print detailed info
            
        Returns:
            episode_reward: Total reward for episode
            episode_data: Dictionary with episode statistics
        """
        if max_steps is None:
            max_steps = Config.episode_duration
        
        data = mujoco.MjData(self.model)
        mujoco.mj_resetData(self.model, data)
        
        obs = np.concatenate((data.qpos, data.qvel), axis=0)
        
        episode_reward = 0.0
        episode_length = 0
        x_positions = []
        velocities = []
        tilts = []
        
        done = False
        
        for t in range(max_steps):
            # Get action from policy
            obs_torch = torch.tensor(obs, dtype=torch.float32).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                if deterministic:
                    # Use mean action without noise
                    mean, _, _ = self.actor(obs_torch)
                    action = mean.squeeze().cpu().numpy()
                else:
                    # Sample action with noise
                    action, _, _ = self.actor.sample(obs_torch)
                    action = action.squeeze().cpu().numpy()
            
            # Execute action
            data.ctrl[:] = action
            mujoco.mj_step(self.model, data)
            
            # Get reward (forward velocity)
            reward = data.qvel[0]
            episode_reward += reward
            episode_length += 1
            
            # Get next observation
            next_obs = np.concatenate((data.qpos, data.qvel), axis=0)
            
            # Record statistics
            x_positions.append(data.qpos[0])
            velocities.append(data.qvel[0])
            
            # Calculate robot tilt
            quat = data.qpos[3:7]
            rot = R.from_quat([quat[1], quat[2], quat[3], quat[0]])
            euler = rot.as_euler('xyz', degrees=True)
            tilt = np.sqrt(euler[0]**2 + euler[1]**2)
            tilts.append(tilt)
            
            # Check termination
            if abs(euler[0]) > Config.max_inclination or \
               abs(euler[1]) > Config.max_inclination or \
               data.qpos[2] < Config.min_height:
                if verbose:
                    print(f"Episode terminated at step {t+1}")
                done = True
            
            obs = next_obs
            
            if done:
                break
        
        episode_data = {
            'total_reward': episode_reward,
            'episode_length': episode_length,
            'avg_forward_velocity': np.mean(velocities),
            'max_forward_velocity': np.max(velocities),
            'total_distance': x_positions[-1] - x_positions[0] if x_positions else 0,
            'max_tilt': np.max(tilts),
            'avg_tilt': np.mean(tilts),
            'successful': episode_length == max_steps
        }
        
        return episode_reward, episode_data
    
    def evaluate_multiple(self, num_episodes=10, deterministic=False, verbose=True):
        """
        Evaluate model over multiple episodes
        
        Args:
            num_episodes: Number of episodes to run
            deterministic: Use mean actions
            verbose: Print progress
            
        Returns:
            stats: Dictionary with aggregated statistics
        """
        episode_rewards = []
        episode_data_list = []
        
        print(f"\nEvaluating over {num_episodes} episodes...")
        
        for ep in range(num_episodes):
            reward, data = self.evaluate_episode(
                deterministic=deterministic,
                verbose=verbose
            )
            episode_rewards.append(reward)
            episode_data_list.append(data)
            
            if verbose:
                print(f"Episode {ep+1:3d}: "
                      f"Reward={reward:7.2f} | "
                      f"Distance={data['total_distance']:6.2f}m | "
                      f"AvgVel={data['avg_forward_velocity']:5.2f} | "
                      f"Tilt={data['max_tilt']:5.1f}°")
        
        # Aggregate statistics
        stats = {
            'mean_reward': np.mean(episode_rewards),
            'std_reward': np.std(episode_rewards),
            'max_reward': np.max(episode_rewards),
            'min_reward': np.min(episode_rewards),
            'success_rate': sum(1 for d in episode_data_list if d['successful']) / num_episodes,
            'avg_distance': np.mean([d['total_distance'] for d in episode_data_list]),
            'avg_velocity': np.mean([d['avg_forward_velocity'] for d in episode_data_list]),
            'avg_max_tilt': np.mean([d['max_tilt'] for d in episode_data_list]),
        }
        
        return stats


def main():
    parser = argparse.ArgumentParser(description="Evaluate trained H1 locomotion models")
    parser.add_argument(
        "--model", type=str, required=True,
        help="Path to trained model (.pth file)"
    )
    parser.add_argument(
        "--episodes", type=int, default=10,
        help="Number of evaluation episodes (default: 10)"
    )
    parser.add_argument(
        "--deterministic", action="store_true",
        help="Use deterministic policy (mean actions only)"
    )
    parser.add_argument(
        "--no-gpu", action="store_true",
        help="Force CPU usage"
    )
    parser.add_argument(
        "--config", type=str,
        help="Path to training config file"
    )
    
    args = parser.parse_args()
    
    # Check if model file exists
    if not Path(args.model).exists():
        print(f"Error: Model file not found: {args.model}")
        return 1
    
    try:
        # Create evaluator
        evaluator = ModelEvaluator(
            args.model,
            config_path=args.config,
            use_gpu=not args.no_gpu
        )
        
        # Run evaluation
        stats = evaluator.evaluate_multiple(
            num_episodes=args.episodes,
            deterministic=args.deterministic
        )
        
        # Print results
        print("\n" + "="*60)
        print("EVALUATION RESULTS")
        print("="*60)
        print(f"Mean Reward:        {stats['mean_reward']:.3f} ± {stats['std_reward']:.3f}")
        print(f"Reward Range:       [{stats['min_reward']:.3f}, {stats['max_reward']:.3f}]")
        print(f"Success Rate:       {stats['success_rate']*100:.1f}%")
        print(f"Avg Distance:       {stats['avg_distance']:.3f} meters")
        print(f"Avg Velocity:       {stats['avg_velocity']:.3f} m/s")
        print(f"Max Tilt:           {stats['avg_max_tilt']:.1f}°")
        print("="*60)
        
        return 0
        
    except Exception as e:
        print(f"Error during evaluation: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit(main())

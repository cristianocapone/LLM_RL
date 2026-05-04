"""
H1 Locomotion Training Package
SAC-based reinforcement learning for humanoid robot locomotion in MuJoCo
"""

__version__ = "1.0.0"
__author__ = "H1 Training Team"

from .train import (
    Actor,
    Critic,
    ReplayBuffer,
    Config,
    create_networks,
    create_optimizers,
    update_networks,
    run_training
)

__all__ = [
    'Actor',
    'Critic',
    'ReplayBuffer',
    'Config',
    'create_networks',
    'create_optimizers',
    'update_networks',
    'run_training'
]

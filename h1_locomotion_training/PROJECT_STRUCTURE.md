# Project Structure and File Description

This document describes all files and folders in the H1 Locomotion Training package.

## Directory Layout

```
h1_locomotion_training/
├── README.md                      # Main documentation
├── QUICKSTART.md                  # Quick start guide
├── requirements.txt               # Python dependencies
├── setup.sh                       # Automated setup script (Linux/macOS)
├── Makefile                       # Convenient command shortcuts
├── .gitignore                     # Git ignore rules
│
├── src/                           # Source code
│   ├── train.py                   # Main training script
│   └── evaluate.py                # Model evaluation script
│
├── robot_models/                  # Robot definitions
│   └── unitree_h1/
│       ├── scene.xml              # Main MuJoCo scene
│       ├── h1.xml                 # H1 robot model definition
│       ├── assets/                # Robot mesh and texture files
│       ├── README.md              # Robot model documentation
│       ├── LICENSE                # Model license
│       └── CHANGELOG.md           # Model version history
│
├── models/                        # Trained neural network models (auto-created)
│   ├── sac_agent_23999_h1.pth     # Pre-trained model 1
│   └── sac_agent_48299_h1.pth     # Pre-trained model 2
│
└── plots/                         # Training visualization plots (auto-created)
    └── *.png                      # Training progress plots
```

## File Descriptions

### Root Configuration Files

| File | Purpose |
|------|---------|
| **README.md** | Comprehensive documentation, architecture, usage, and troubleshooting |
| **QUICKSTART.md** | 5-minute setup and basic usage guide |
| **requirements.txt** | All Python package dependencies with versions |
| **setup.sh** | Bash script for automated environment setup |
| **Makefile** | Command shortcuts: `make train`, `make eval`, `make clean` |
| **.gitignore** | Specifies files to exclude from Git |

### Source Code (`src/`)

#### `train.py` (Main Training Script)
**Purpose**: Core training loop for SAC algorithm
**Key Components**:
- `Config` class: All hyperparameters (network size, learning rates, episode duration)
- `Actor` class: Neural network that learns the policy
- `Critic` class: Two critic networks for value estimation
- `ReplayBuffer` class: Experience replay buffer
- `run_training()`: Main training function with:
  - Environment initialization
  - Network creation
  - Training loop (40,000 iterations by default)
  - Model checkpointing every 100 iterations
  - Plot generation every 500 iterations

**Key Functions**:
- `create_networks()`: Initialize Actor and Critic networks
- `create_optimizers()`: Create Adam optimizers for all networks
- `update_networks()`: Single training step updating all networks
- `calculate_reward()`: Compute reward (forward velocity)
- `check_episode_termination()`: Check if episode should end
- `run_training()`: Main training loop

**Configuration parameters** (in `Config` class):
- `max_iterations = 40000`: Total training iterations
- `episode_duration = 1000`: Steps per episode
- `learning_rate = 1e-4`: Network learning rate
- `batch_size = 256`: Training batch size
- `gamma = 0.99`: Discount factor

#### `evaluate.py` (Evaluation Script)
**Purpose**: Test trained models and calculate performance metrics
**Key Classes**:
- `ModelEvaluator`: Loads and evaluates saved models

**Key Methods**:
- `evaluate_episode()`: Run a single episode and collect statistics
- `evaluate_multiple()`: Run multiple episodes and aggregate results
- `main()`: Command-line interface

**Usage Examples**:
```bash
# Evaluate latest model for 10 episodes
python evaluate.py --model models/sac_agent_39999_h1.pth --episodes 10

# Use deterministic policy (no randomness)
python evaluate.py --model models/sac_agent_23999_h1.pth --deterministic

# Use CPU instead of GPU
python evaluate.py --model models/sac_agent_39999_h1.pth --no-gpu
```

**Output Metrics**:
- Total reward per episode
- Forward velocity achieved
- Distance traveled
- Robot tilt/inclination
- Success rate (episodes where robot didn't fall)

### Robot Models (`robot_models/unitree_h1/`)

#### `scene.xml`
MuJoCo physics scene definition:
- World properties (gravity, timestep)
- Floor/ground plane
- Camera setup
- Lighting configuration
- Scene reference to robot model

#### `h1.xml`
Detailed H1 humanoid robot model:
- Body segments (torso, limbs, head)
- Joint definitions (hips, knees, ankles)
- Actuators (motor controllers)
- Sensors (IMU, joint encoders)
- Collision geometries

#### `assets/`
Directory containing:
- Mesh files (.STL or .OBJ format)
- Texture files (for visualization)
- Material definitions

#### Supporting Files
- `README.md`: Robot model documentation
- `LICENSE`: Model usage license
- `CHANGELOG.md`: Version history and changes

### Auto-Generated Directories

#### `models/`
**Created**: Automatically during training
**Contents**: 
- `sac_agent_{iteration}_h1.pth`: PyTorch checkpoint containing:
  - Actor network weights
  - Critic1 network weights
  - Critic2 network weights
  - Training iteration number
- **Size**: ~100-200 MB per model
- **Frequency**: Saved every 100 iterations

#### `plots/`
**Created**: Automatically during training
**Contents**:
- `training_{iteration}.png`: Training progress visualization with 3 subplots:
  - Episode rewards and moving average
  - Forward distance achieved
  - Smoothed reward trend

### Auto-Generated Files (Root Directory)

| File | Purpose |
|------|---------|
| `training_config.json` | Configuration used for current training (human-readable) |
| `rewards.npy` | Numpy array of reward per episode |
| `buffer_sizes.npy` | Numpy array of replay buffer size progression |
| `x_positions.npy` | Numpy array of mean forward position per episode |

## Data Flow During Training

```
1. Initialization
   ↓
2. Episode Collection
   - Reset robot at origin
   - For each timestep:
     - Actor selects action based on observation
     - MuJoCo simulates physics
     - Compute reward (forward velocity)
     - Store (obs, action, reward, next_obs, done) in buffer
   ↓
3. Network Update (20 times per episode)
   - Sample batch from replay buffer
   - Update Critic networks (minimize TD error)
   - Update Actor network (maximize Q-value)
   - Update temperature parameter (entropy)
   - Update target networks (soft update)
   ↓
4. Checkpointing (every 100 episodes)
   - Save model weights
   - Generate plots
   - Print statistics
   ↓
5. Repeat (until max_iterations)
```

## Key Training Constants

| Constant | Value | Purpose |
|----------|-------|---------|
| `obs_dim` | 58 | Observation: 7 positions + 18 velocities + other states |
| `act_dim` | 10 | 10 actuators (motors) on H1 robot |
| `hidden_dim` | 256 | Neural network hidden layer size |
| `act_limit` | 0.25 | Scales action magnitude |
| `gamma` | 0.99 | Discount factor (importance of future rewards) |
| `tau` | 0.005 | Target network update rate |
| `max_inclination` | 35.0° | Termination: max robot tilt |
| `min_height` | 0.6m | Termination: minimum height before falling |

## Model Checkpoint Format

PyTorch `.pth` files contain:
```python
{
    'actor': <state_dict>,           # Actor network weights
    'critic1': <state_dict>,         # Critic 1 network weights
    'critic2': <state_dict>,         # Critic 2 network weights
    'iteration': <int>               # Training iteration
}
```

Load in your code:
```python
checkpoint = torch.load('models/sac_agent_39999_h1.pth')
actor.load_state_dict(checkpoint['actor'])
```

## Recommended Workflow

### For Training
1. Read `QUICKSTART.md`
2. Run `make setup` or `bash setup.sh`
3. Run `make train` to start training
4. Monitor progress with console output
5. Save best models manually if desired

### For Evaluation
1. Run `make eval` to evaluate latest model
2. Run `make eval-pretrained` to test pre-trained model
3. Use `src/evaluate.py` directly for custom evaluation

### For Development
1. Modify `Config` class in `src/train.py`
2. Edit `calculate_reward()` to change reward function
3. Modify `check_episode_termination()` for different constraints
4. Run training and check results

## Dependencies and Versions

See `requirements.txt` for exact versions. Core dependencies:
- **PyTorch** (1.10.0+): Neural networks
- **MuJoCo** (2.3.0+): Physics simulation
- **NumPy** (1.21.0+): Numerical computing
- **Matplotlib** (3.5.0+): Visualization
- **SciPy** (1.7.0+): Scientific computing
- **tqdm** (4.62.0+): Progress bars
- **mediapy** (1.1.0+): Video generation (optional)

## Troubleshooting File Locations

**Error**: "Module not found"
→ Check `src/` contains `train.py` and `evaluate.py`

**Error**: "MuJoCo model not found"
→ Check `robot_models/unitree_h1/scene.xml` exists

**Error**: "No such file or directory: models"
→ Run `mkdir -p models plots` or `make setup`

**Error**: "CUDA out of memory"
→ Delete old models: `rm models/*.pth` or `make clean-all`

---

For detailed information about each component, see [README.md](README.md).

# Quick Start Guide

## 5-Minute Setup

### 1. **Install Dependencies**

```bash
# On macOS/Linux
bash setup.sh

# On Windows (use Python prompt)
python -m pip install -r requirements.txt
```

### 2. **Start Training**

```bash
cd src
python train.py
```

The script will start training and save models every 100 iterations.

## Monitoring Training

Open another terminal and check the output:
- **Console Output**: Shows progress every 100 iterations
- **Models**: Saved in `models/` folder
- **Plots**: Training plots saved in `plots/` folder every 500 iterations
- **Data**: Statistics saved as `.npy` files

## Evaluate Trained Models

After training completes, evaluate your model:

```bash
python src/evaluate.py --model models/sac_agent_39999_h1.pth --episodes 20
```

Use pre-trained models:
```bash
python src/evaluate.py --model models/sac_agent_23999_h1.pth --episodes 10 --deterministic
```

## Configuration

Edit the `Config` class in `src/train.py` to:

- **Train longer**: Increase `max_iterations`
- **Adjust rewards**: Modify `calculate_reward()` function
- **Change network size**: Adjust `actor_hidden_dim`, `critic_hidden_dim`
- **Modify stability**: Change `max_inclination`, `min_height`

Example - Train with custom settings:

```python
# In src/train.py
class Config:
    max_iterations = 100000  # Train longer
    learning_rate = 5e-5     # Slower learning
    episode_duration = 1000  # Keep same
```

## Common Issues

### MuJoCo License Error
```bash
pip install --upgrade mujoco
```

### CUDA Out of Memory
Reduce batch size in `Config`:
```python
batch_size = 128  # Instead of 256
```

### Training is Slow
- Use GPU: Check if `Using device: cuda` is printed
- Reduce `num_updates_per_step`
- Use smaller network: reduce `hidden_dim`

## Output Interpretation

During training, you'll see:
```
Iteration 100/40000
  Average Reward (last 100): 45.123
  Buffer Size: 51200
  Mean X Position: 2.345
```

- **Reward**: Target >= 50+ for good walking
- **Buffer Size**: Increasing means more experience collected
- **X Position**: Should increase (robot moving forward)

## Next Steps

1. **Experiment**: Try different reward functions
2. **Train Longer**: Increase iterations for better results
3. **Multi-task**: Train for walking + running
4. **Deploy**: Use the trained model for control

See [README.md](README.md) for detailed documentation.

# Dog Robot — Sinusoidal Walking Gait

Simulates a quadruped dog robot with a sinusoidal trot gait in MuJoCo and records a video.

## Requirements

```bash
pip install mujoco mediapy matplotlib numpy
```

## Usage

```bash
python walk.py
```

Run from the folder containing `dog.xml` and the `meshes/` directory.

## What it does

1. Loads the MuJoCo model (`dog.xml`) and lets the robot settle for 0.5s
2. Runs a **trot gait** for 8 seconds using sinusoidal joint targets
3. Saves a video (`walking_gait.mp4`) and a joint trajectory plot (`walking_gait_joints.png`)

## Gait

The trot moves diagonal leg pairs in sync: **FL+RR** in phase, **FR+RL** in antiphase.
Each hip oscillates at `GAIT_FREQ` Hz; the knee oscillates at double frequency to
lift the foot during swing and extend during stance.

```
hip_target  = HIP_INIT  + HIP_AMP  * sin(ω·t + phase)
knee_target = KNEE_INIT + KNEE_BIAS + KNEE_AMP * sin(2ω·t + phase - π/2)
```

All joints are clipped to **±40° from the initial pose**.

## Key Parameters

| Parameter     | Default  | Description                        |
|---------------|----------|------------------------------------|
| `GAIT_FREQ`   | `2.0 Hz` | Step frequency                     |
| `HIP_AMP`     | `0.25 rad` | Hip swing amplitude (~14°)       |
| `KNEE_AMP`    | `0.20 rad` | Knee flex amplitude (~11°)       |
| `KNEE_BIAS`   | `-0.10 rad` | Base knee bend during stance    |

## Outputs

| File                    | Description                        |
|-------------------------|------------------------------------|
| `walking_gait.mp4`      | Simulation video (1920×1080, 60fps)|
| `walking_gait_joints.png` | Joint angle trajectories over time |

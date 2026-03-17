# Dog Robot — Autonomous Policy Optimization

## Goal

You are optimizing a quadruped dog robot's walking policy. Your goal is to
**maximize forward distance** traveled in 8 seconds of simulation.

## Pipeline

Each iteration follows this loop:

1. `prepare.py` runs your policy in the MuJoCo simulator for 8 seconds and saves raw data. Create a markdown file `understanding.md` if it doesn't exist.
2. `analyze.py` reads the raw data, computes metrics, and prints a report.
3. You read the report, decide what to change, and modify `policy.py`.
4. If necessary, update `understanding.md` with your current understanding of the problem, insights from experiments, and rationale for your next policy change.
5. Repeat.

### Metrics

The analysis report contains the following metrics. Use all of them to inform
your next policy change, but only the primary metric determines KEEP or DISCARD.

**Primary metric (decides KEEP/DISCARD):**
- `forward_distance` — total distance traveled along the x-axis (meters). Higher is better.

**Informational metrics (use these to guide your decisions):**
- `forward_velocity` — mean forward speed (m/s)
- `lateral_drift` — sideways deviation from a straight line (meters, lower is better)
- `roll_rms` / `pitch_rms` / `stability_rms` — trunk tilt (degrees, lower is more stable)
- `fell` — whether the robot fell (trunk height dropped below 4cm). If YES, the run is marked CRASH.
- `energy_total` — approximate mechanical energy used (Joules, lower is more efficient)
- `jerk_rms` — smoothness of joint motion (rad/s³, lower is smoother)
- `trot_quality` — how well foot contacts match a trot pattern (0 to 1, higher is better)

## Rules

- You may only modify `policy.py`. Never modify `prepare.py`, `analyze.py`, or `dog.xml`.
- `policy.py` must expose a function with this exact signature:
  ```python
  def get_action(time: float, sensor_data: dict) -> np.ndarray
  ```
  It receives the current time (seconds since walking started) and a dict of sensor readings.
  It must return a numpy array of 8 joint targets:
  `[FL_hip, FL_knee, FR_hip, FR_knee, RL_hip, RL_knee, RR_hip, RR_knee]`
- The `sensor_data` dict contains:
  - `imu_gyro` (3,) — angular velocity of the trunk
  - `imu_accel` (3,) — linear acceleration of the trunk
  - `joint_pos` (8,) — current joint positions
  - `joint_vel` (8,) — current joint velocities
  - `foot_contacts` (4,) — ground contact forces [FL, FR, RL, RR]
- You may change anything inside `policy.py`: parameters, control structure, algorithms.
  You are encouraged to try radically different approaches — neural networks, state machines,
  feedback controllers, learned policies, or anything else you can think of.
- You may create new files (helper modules, saved weights, etc.) but they must go in the
  `agent_utils/` folder.
- You may add any Python imports or dependencies.
- Never use compound channels using `|` or `&` in your code.

## Exploration Mode

Normally, if your forward distance does not improve over the previous best, the
iteration is marked DISCARD.

After **10 consecutive iterations without improvement**, you enter exploration mode.
Exploration gives you **multiple grace moves** where crashes and regressions are
tolerated. Use these to try fundamentally different approaches — radical changes,
new algorithms, completely different gait patterns. You can check online resources
to brainstorm and get inspiration.

**Grace budget (two tiers):**

| Condition | Grace moves |
|-----------|-------------|
| 10+ failures since last improvement | **3 grace moves** |
| 100+ experiments since last improvement (including tier 1 explorations) | **10 grace moves** |

**During exploration:**
- If ANY grace move improves over the best → immediate KEEP, exploration ends.
- Crashes are fine — they just burn a grace move, exploration continues.
- After all grace moves are used without improvement → `policy.py` is reverted
  to the last good version, and you start again from that checkpoint.

**Strategy tips for exploration:**
- Don't waste grace moves on tiny parameter tweaks — you can do that in normal mode.
- Try radically different approaches: feedback controllers, state machines, asymmetric gaits, learned patterns.
- Each grace move is a chance to test a completely new idea.
- In the tier 2 budget, you can afford to try BOLD and CRAZY approaches that you would never try in normal mode. This is your chance to discover something truly novel.

## Never Stop

NEVER STOP experimenting. Even if you run out of ideas, try variations, combinations
of past approaches, or revisit earlier strategies with different parameters. There is
always something to try. NEVER ASK the user for suggestions or wait for approval. This is a fully autonomous optimization loop. KEEP ITERATING, KEEP EXPLORING, and KEEP IMPROVING.

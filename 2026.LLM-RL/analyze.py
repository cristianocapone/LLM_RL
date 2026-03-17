# analyze.py — Post-simulation analysis for the dog robot.
# Reads sim_results.npz produced by prepare.py, computes performance
# metrics, prints a structured report, and logs the result to results.tsv.
# The KEEP/DISCARD decision is based on forward distance. Video can be
# rendered separately via prepare.render_video().
#
# Usage:
#   python analyze.py

import os
import json
import shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")  # non-interactive backend, no display needed
import matplotlib.pyplot as plt

# ─────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────
RESULTS_DIR     = "results"
RESULTS_FILE    = os.path.join(RESULTS_DIR, "results.tsv")
PROGRESS_PLOT   = os.path.join(RESULTS_DIR, "progress.png")
SIM_FILE        = "sim_results.npz"
POLICY_FILE     = "policy.py"
GOOD_POLICY_DIR = "checkpoints"       # stores last known good policy
GOOD_POLICY_FILE = os.path.join(GOOD_POLICY_DIR, "last_good_policy.py")

# After this many consecutive failures, exploration mode activates
EXPLORE_THRESHOLD = 10

# Grace move budgets for exploration mode
# Tier 1: after 10 failures since last KEEP → 3 grace moves
# Tier 2: after 100 experiments since last KEEP → 10 grace moves
GRACE_MOVES_TIER1 = 3
GRACE_MOVES_TIER2 = 10
TIER2_THRESHOLD   = 100

# qpos indices for the floating base (freejoint)
# qpos: [x, y, z, qw, qx, qy, qz, ...8 joints]
QX, QY, QZ = 0, 1, 2
QW, QQX, QQY, QQZ = 3, 4, 5, 6
JOINT_START = 7   # qpos[7:15] are the 8 joint positions

# qvel indices for the floating base
# qvel: [vx, vy, vz, wx, wy, wz, ...8 joint velocities]
VX, VY, VZ = 0, 1, 2
JOINT_VEL_START = 6  # qvel[6:14] are the 8 joint velocities

# Sensor indices in the flat sensordata array (matches dog.xml order)
GYRO_SLICE      = slice(0, 3)     # imu_gyro (3)
ACCEL_SLICE     = slice(3, 6)     # imu_acc (3)
JOINT_POS_SLICE = slice(6, 14)    # 8 joint positions
JOINT_VEL_SLICE = slice(14, 22)   # 8 joint velocities
TOUCH_SLICE     = slice(22, 26)   # 4 foot contacts [FL, FR, RL, RR]

# Fall detection: if trunk z drops below this, the robot fell
FALL_THRESHOLD = 0.04  # meters


def quat_to_roll_pitch(qw, qx, qy, qz):
    """Convert quaternion to roll and pitch angles (radians).

    Uses the ZYX Euler convention. Yaw is ignored since we don't
    penalize turning direction.
    """
    # Roll (rotation around x-axis)
    sinr = 2.0 * (qw * qx + qy * qz)
    cosr = 1.0 - 2.0 * (qx * qx + qy * qy)
    roll = np.arctan2(sinr, cosr)

    # Pitch (rotation around y-axis), clamped to avoid NaN
    sinp = 2.0 * (qw * qy - qz * qx)
    sinp = np.clip(sinp, -1.0, 1.0)
    pitch = np.arcsin(sinp)

    return roll, pitch


def compute_metrics(data):
    """Compute all performance metrics from simulation data.

    Args:
        data: dict-like from np.load("sim_results.npz")

    Returns:
        dict with all metric values
    """
    time = data["time"]
    qpos = data["qpos"]
    qvel = data["qvel"]
    ctrl = data["ctrl"]
    sensordata = data["sensordata"]

    dt = np.median(np.diff(time))  # control timestep
    n_steps = len(time)

    # ── 1. Forward distance (primary metric) ────────────────
    forward_distance = qpos[-1, QX] - qpos[0, QX]

    # ── 2. Forward velocity ─────────────────────────────────
    forward_velocity = np.mean(qvel[:, VX])

    # ── 3. Lateral drift ────────────────────────────────────
    lateral_drift = abs(qpos[-1, QY] - qpos[0, QY])

    # ── 4. Stability (roll/pitch RMS + fall detection) ──────
    rolls   = np.zeros(n_steps)
    pitches = np.zeros(n_steps)
    for i in range(n_steps):
        rolls[i], pitches[i] = quat_to_roll_pitch(
            qpos[i, QW], qpos[i, QQX], qpos[i, QQY], qpos[i, QQZ]
        )

    roll_rms  = np.sqrt(np.mean(rolls ** 2))
    pitch_rms = np.sqrt(np.mean(pitches ** 2))
    stability_rms = np.sqrt(np.mean(rolls ** 2 + pitches ** 2))

    # Fall detection: did the trunk z ever go below threshold?
    min_height = np.min(qpos[:, QZ])
    fell = min_height < FALL_THRESHOLD

    # ── 5. Energy cost (mechanical work proxy) ──────────────
    # Approximate energy as sum of |torque * joint_velocity| * dt
    # With PD control, torque ~ (ctrl - joint_pos), but we use
    # |ctrl * joint_vel| as a simpler proxy for mechanical power.
    joint_vel = qvel[:, JOINT_VEL_START : JOINT_VEL_START + 8]
    power = np.abs(ctrl * joint_vel)
    energy_total = np.sum(power) * dt

    # ── 6. Gait smoothness (RMS jerk of joint positions) ────
    # Jerk = 3rd derivative of position. Use finite differences.
    joint_pos = qpos[:, JOINT_START : JOINT_START + 8]
    if n_steps >= 4:
        # 1st derivative (velocity), 2nd (acceleration), 3rd (jerk)
        vel  = np.diff(joint_pos, axis=0) / dt
        acc  = np.diff(vel, axis=0) / dt
        jerk = np.diff(acc, axis=0) / dt
        jerk_rms = np.sqrt(np.mean(jerk ** 2))
    else:
        jerk_rms = 0.0

    # ── 7. Foot contact pattern (trot quality) ──────────────
    # In a trot, diagonal pairs should contact ground together:
    #   FL (idx 0) with RR (idx 3), and FR (idx 1) with RL (idx 2)
    # We measure correlation between diagonal pairs.
    touch = sensordata[:, TOUCH_SLICE]
    fl, fr, rl, rr = touch[:, 0], touch[:, 1], touch[:, 2], touch[:, 3]

    # Binarize contacts (touching = force > small threshold)
    contact_thresh = 0.1
    fl_c = (fl > contact_thresh).astype(float)
    fr_c = (fr > contact_thresh).astype(float)
    rl_c = (rl > contact_thresh).astype(float)
    rr_c = (rr > contact_thresh).astype(float)

    # Correlation of diagonal pairs: +1 means perfect trot
    # Use simple agreement ratio (fraction of timesteps where pairs match)
    diag1_agree = np.mean(fl_c == rr_c)  # FL + RR should be in phase
    diag2_agree = np.mean(fr_c == rl_c)  # FR + RL should be in phase
    trot_quality = (diag1_agree + diag2_agree) / 2.0

    return {
        "forward_distance": forward_distance,
        "forward_velocity": forward_velocity,
        "lateral_drift":    lateral_drift,
        "roll_rms":         roll_rms,
        "pitch_rms":        pitch_rms,
        "stability_rms":    stability_rms,
        "fell":             fell,
        "min_height":       min_height,
        "energy_total":     energy_total,
        "jerk_rms":         jerk_rms,
        "trot_quality":     trot_quality,
    }


def load_best_distance():
    """Read the best forward distance so far from results.tsv.

    Returns 0.0 if no previous results exist (any forward movement is KEEP).
    """
    if not os.path.exists(RESULTS_FILE):
        return 0.0

    best = 0.0
    with open(RESULTS_FILE, "r") as f:
        next(f)  # skip header
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 3 and parts[2] == "KEEP":
                dist = float(parts[1])
                best = max(best, dist)
    return best


def append_result(forward_distance, status, description):
    """Append one row to results.tsv, creating the file if needed."""
    header = "experiment\tforward_distance\tstatus\tdescription\n"
    os.makedirs(RESULTS_DIR, exist_ok=True)

    if not os.path.exists(RESULTS_FILE):
        with open(RESULTS_FILE, "w") as f:
            f.write(header)
        experiment_id = 1
    else:
        # Count existing rows to get next experiment ID
        with open(RESULTS_FILE, "r") as f:
            experiment_id = sum(1 for _ in f)  # includes header, so this = num_rows

    with open(RESULTS_FILE, "a") as f:
        f.write(f"{experiment_id}\t{forward_distance:.4f}\t{status}\t{description}\n")


def count_consecutive_failures():
    """Count how many consecutive non-KEEP results are at the end of results.tsv.

    Counts DISCARD and CRASH as failures. Stops counting when it hits a KEEP
    or the beginning of the file. Returns 0 if no results exist.
    """
    if not os.path.exists(RESULTS_FILE):
        return 0

    statuses = []
    with open(RESULTS_FILE, "r") as f:
        next(f)  # skip header
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 3:
                statuses.append(parts[2])

    # Count from the end — REVERTED also counts so the failure streak
    # survives across exploration bouts (needed to reach tier 2 at 100)
    count = 0
    for s in reversed(statuses):
        if s in ("DISCARD", "CRASH", "EXPLORING", "REVERTED"):
            count += 1
        else:
            break
    return count


def count_consecutive_exploring():
    """Count how many consecutive EXPLORING results are at the end of results.tsv.

    Used to track how many grace moves have been used in the current
    exploration bout. Stops counting when it hits any non-EXPLORING status.
    """
    if not os.path.exists(RESULTS_FILE):
        return 0

    statuses = []
    with open(RESULTS_FILE, "r") as f:
        next(f)  # skip header
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 3:
                statuses.append(parts[2])

    count = 0
    for s in reversed(statuses):
        if s == "EXPLORING":
            count += 1
        else:
            break
    return count


def count_experiments_since_last_keep():
    """Count total experiments since the last KEEP result.

    Counts everything (DISCARD, CRASH, EXPLORING, REVERTED) going backwards
    from the end until a KEEP is found. Used to determine if we've been
    stuck long enough to unlock the bigger grace budget (tier 2).
    """
    if not os.path.exists(RESULTS_FILE):
        return 0

    statuses = []
    with open(RESULTS_FILE, "r") as f:
        next(f)  # skip header
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 3:
                statuses.append(parts[2])

    count = 0
    for s in reversed(statuses):
        if s == "KEEP":
            break
        count += 1
    return count


def get_grace_budget():
    """Determine how many grace moves to grant based on how long we've been stuck.

    Tier 1 (default): 3 grace moves after 10 consecutive failures.
    Tier 2: 10 grace moves after 100 total experiments without a KEEP.
    """
    since_keep = count_experiments_since_last_keep()
    if since_keep >= TIER2_THRESHOLD:
        return GRACE_MOVES_TIER2
    return GRACE_MOVES_TIER1


def get_last_status():
    """Return the status of the most recent experiment, or None if no results."""
    if not os.path.exists(RESULTS_FILE):
        return None

    last_status = None
    with open(RESULTS_FILE, "r") as f:
        next(f)  # skip header
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 3:
                last_status = parts[2]
    return last_status


def save_good_policy():
    """Save the current policy.py as the last known good version."""
    os.makedirs(GOOD_POLICY_DIR, exist_ok=True)
    shutil.copy2(POLICY_FILE, GOOD_POLICY_FILE)
    print(f"  Policy saved to {GOOD_POLICY_FILE}")


def revert_policy():
    """Restore policy.py from the last known good version."""
    if not os.path.exists(GOOD_POLICY_FILE):
        print("  WARNING: No saved good policy found, cannot revert.")
        return False
    shutil.copy2(GOOD_POLICY_FILE, POLICY_FILE)
    print(f"  Policy reverted from {GOOD_POLICY_FILE}")
    return True


def get_experiment_id():
    """Return the next experiment ID (1-based) by counting rows in results.tsv."""
    if not os.path.exists(RESULTS_FILE):
        return 1
    with open(RESULTS_FILE, "r") as f:
        return sum(1 for _ in f)  # header counts as 1, so this = next ID


def save_experiment_artifacts(experiment_id, metrics, status, description):
    """Save all artifacts for this experiment into results/experiment_NNN/.

    Copies sim_results.npz and policy.py into the folder.
    Also saves a metrics.json with all metric values and the decision.
    """
    exp_dir = os.path.join(RESULTS_DIR, f"experiment_{experiment_id:03d}")
    os.makedirs(exp_dir, exist_ok=True)

    # Copy simulation artifacts
    for src in [SIM_FILE, POLICY_FILE]:
        if os.path.exists(src):
            shutil.copy2(src, exp_dir)

    # Save metrics as JSON (convert numpy types to plain Python for JSON)
    report = {
        "experiment": experiment_id,
        "status": status,
        "description": description,
    }
    for key, val in metrics.items():
        if isinstance(val, (np.floating, np.integer)):
            report[key] = float(val)
        elif isinstance(val, np.bool_):
            report[key] = bool(val)
        else:
            report[key] = val

    json_path = os.path.join(exp_dir, "metrics.json")
    with open(json_path, "w") as f:
        json.dump(report, f, indent=2)

    print(f"  Artifacts saved to {exp_dir}/")


def update_progress_plot():
    """Read results.tsv and update the forward distance progress graph.

    Shows each experiment as a colored dot (green=KEEP, gray=DISCARD,
    red=CRASH, yellow=EXPLORING, orange=REVERTED) with a running best line.
    """
    if not os.path.exists(RESULTS_FILE):
        return

    # Parse results.tsv
    ids, distances, statuses = [], [], []
    with open(RESULTS_FILE, "r") as f:
        next(f)  # skip header
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 3:
                ids.append(int(parts[0]))
                distances.append(float(parts[1]))
                statuses.append(parts[2])

    if not ids:
        return

    # Color map for statuses
    colors = {
        "KEEP":      "#2ecc71",  # green
        "DISCARD":   "#95a5a6",  # gray
        "CRASH":     "#e74c3c",  # red
        "EXPLORING": "#f1c40f",  # yellow
        "REVERTED":  "#e67e22",  # orange
    }
    dot_colors = [colors.get(s, "#95a5a6") for s in statuses]

    # Compute running best (only from KEEP results)
    running_best = []
    best_so_far = 0.0
    for dist, status in zip(distances, statuses):
        if status == "KEEP" and dist > best_so_far:
            best_so_far = dist
        running_best.append(best_so_far)

    # Plot
    fig, ax = plt.subplots(figsize=(12, 5))

    # Individual experiments as colored dots
    ax.scatter(ids, distances, c=dot_colors, s=40, zorder=3, edgecolors="white", linewidths=0.5)

    # Running best line
    ax.plot(ids, running_best, color="#2c3e50", linewidth=2, label="Running best", zorder=2)

    # Labels and formatting
    ax.set_xlabel("Experiment")
    ax.set_ylabel("Forward Distance (m)")
    ax.set_title("Policy Optimization Progress")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left")

    # Add a legend for the status colors
    from matplotlib.lines import Line2D
    legend_items = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=c, markersize=8, label=s)
        for s, c in colors.items()
    ]
    ax.legend(handles=legend_items + [Line2D([0], [0], color="#2c3e50", linewidth=2, label="Running best")],
              loc="upper left", fontsize=8)

    plt.tight_layout()
    plt.savefig(PROGRESS_PLOT, dpi=150)
    plt.close()
    print(f"  Progress plot updated: {PROGRESS_PLOT}")


def print_report(metrics, status, best_distance, consecutive_failures):
    """Print a structured report that the agent reads before modifying policy."""
    print("=" * 60)
    print("  SIMULATION ANALYSIS REPORT")
    print("=" * 60)

    print(f"\n  STATUS: {status}")
    print(f"  Previous best forward distance: {best_distance:.4f} m")
    print(f"  Consecutive failures: {consecutive_failures}")

    # Let the agent know when exploration mode is approaching or active
    grace_budget = get_grace_budget()
    exploring_count = count_consecutive_exploring()
    remaining = EXPLORE_THRESHOLD - consecutive_failures
    if status == "EXPLORING":
        print(f"  >> EXPLORATION MODE: grace move {exploring_count + 1}/{grace_budget}")
        print(f"  >> Try something bold! Crashes and regressions are tolerated.")
    elif status == "REVERTED":
        print(f"  >> Exploration over — reverted to last good policy")
    elif remaining <= 3 and remaining > 0:
        print(f"  >> Exploration mode in {remaining} more failures ({grace_budget} grace moves)")
    elif remaining <= 0:
        print(f"  >> Exploration mode available ({grace_budget} grace moves)")

    print(f"\n── Primary Metric ─────────────────────────────────────")
    print(f"  Forward distance:  {metrics['forward_distance']:+.4f} m")

    print(f"\n── Locomotion ─────────────────────────────────────────")
    print(f"  Forward velocity:  {metrics['forward_velocity']:+.4f} m/s")
    print(f"  Lateral drift:     {metrics['lateral_drift']:.4f} m")

    print(f"\n── Stability ──────────────────────────────────────────")
    print(f"  Roll RMS:          {np.rad2deg(metrics['roll_rms']):.2f} deg")
    print(f"  Pitch RMS:         {np.rad2deg(metrics['pitch_rms']):.2f} deg")
    print(f"  Combined RMS:      {np.rad2deg(metrics['stability_rms']):.2f} deg")
    print(f"  Min trunk height:  {metrics['min_height']:.4f} m")
    print(f"  Fell:              {'YES' if metrics['fell'] else 'No'}")

    print(f"\n── Efficiency ─────────────────────────────────────────")
    print(f"  Energy cost:       {metrics['energy_total']:.4f} J (approx)")

    print(f"\n── Gait Quality ───────────────────────────────────────")
    print(f"  Joint jerk RMS:    {metrics['jerk_rms']:.2f} rad/s³")
    print(f"  Trot quality:      {metrics['trot_quality']:.2f} (1.0 = perfect trot)")

    print("=" * 60)


def main():
    """Main analysis logic with multi-grace exploration mode.

    State machine:
        NORMAL:
            - improved     → KEEP (save good policy)
            - fell         → CRASH
            - not improved → DISCARD
            - 10 consecutive failures → enter EXPLORING with grace budget

        EXPLORING (multi-grace):
            - improved at any point       → KEEP (save good policy, exit exploration)
            - fell or not improved, but
              grace moves remaining       → EXPLORING (keep trying)
            - grace moves exhausted       → REVERTED (revert to last good policy)

        Grace budgets:
            - 10+ failures since last KEEP  → 3 grace moves
            - 100+ experiments since last KEEP → 10 grace moves
    """
    # Load simulation results
    if not os.path.exists(SIM_FILE):
        print(f"ERROR: {SIM_FILE} not found. Run prepare.py first.")
        return

    data = np.load(SIM_FILE)
    metrics = compute_metrics(data)

    # Read history
    best_distance = load_best_distance()
    consecutive_failures = count_consecutive_failures()
    last_status = get_last_status()

    improved = metrics["forward_distance"] > best_distance
    fell = metrics["fell"]

    # Exploration state
    exploring_count = count_consecutive_exploring()
    grace_budget = get_grace_budget()
    in_exploration = last_status == "EXPLORING"

    # ── Decision logic ──────────────────────────────────────
    if improved:
        # Improvement always wins — whether in exploration or not
        if in_exploration:
            status = "KEEP"
            description = f"Exploration succeeded on grace move {exploring_count}! Improved by {metrics['forward_distance'] - best_distance:.4f} m"
        else:
            status = "KEEP"
            description = f"Improved forward distance by {metrics['forward_distance'] - best_distance:.4f} m"
        save_good_policy()

    elif in_exploration:
        # We're in an exploration bout — check if we have grace moves left
        if exploring_count < grace_budget:
            # Still have grace moves — keep exploring (crashes are OK)
            status = "EXPLORING"
            if fell:
                description = f"Crash during exploration (grace {exploring_count + 1}/{grace_budget}) — keep going"
            else:
                description = f"Exploration grace move {exploring_count + 1}/{grace_budget}"
        else:
            # Used all grace moves without improvement — revert
            status = "REVERTED"
            description = f"Exploration exhausted {grace_budget} grace moves — reverting to last good policy"
            revert_policy()

    elif fell:
        status = "CRASH"
        description = "Robot fell over"

    elif consecutive_failures >= EXPLORE_THRESHOLD:
        # Stuck for too long — enter exploration with grace budget
        status = "EXPLORING"
        description = f"Entering exploration mode ({grace_budget} grace moves) after {consecutive_failures} consecutive failures"

    else:
        # Normal failure
        status = "DISCARD"
        description = f"Forward distance {metrics['forward_distance']:.4f} m <= best {best_distance:.4f} m"

    # ── First run: save baseline as the good policy ─────────
    if last_status is None:
        save_good_policy()

    # ── Ensure results directory exists ────────────────────
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # ── Determine experiment ID before logging ─────────────
    experiment_id = get_experiment_id()

    # Print report for the agent to read
    print_report(metrics, status, best_distance, consecutive_failures)

    # Log to results.tsv
    append_result(metrics["forward_distance"], status, description)

    # Save all artifacts into results/experiment_NNN/
    save_experiment_artifacts(experiment_id, metrics, status, description)

    # Update the progress graph
    update_progress_plot()

    print(f"\nResult logged to {RESULTS_FILE}  (experiment {experiment_id})")


if __name__ == "__main__":
    main()

# prepare.py — Simulation harness for the dog robot.
# Loads the MuJoCo model, imports the policy from policy.py,
# runs the simulation for a fixed duration, and saves raw data
# to sim_results.npz. Use render_video() to generate an MP4 separately.
#
# Usage:
#   python prepare.py              # run simulation only
#   python prepare.py --video      # run simulation + render video

import os
import sys
import numpy as np
import mujoco
from policy import get_action

# ─────────────────────────────────────────────────────────────
# CONSTANTS (not modifiable by the agent)
# ─────────────────────────────────────────────────────────────
SIM_DURATION = 8.0      # seconds of walking
SETTLE_TIME  = 0.5      # seconds to let the robot settle before walking
SUBSTEPS     = 5        # physics substeps per control step

# Initial pose: all hips at 0.30 rad, all knees at -0.80 rad
HIP_INIT  =  0.30
KNEE_INIT = -0.80
INIT_POSE = np.array([
    HIP_INIT, KNEE_INIT,   # FL
    HIP_INIT, KNEE_INIT,   # FR
    HIP_INIT, KNEE_INIT,   # RL
    HIP_INIT, KNEE_INIT,   # RR
])
TRUNK_HEIGHT = 0.10  # initial trunk z position


def build_sensor_map(model):
    """Build a mapping from sensor names to (start_index, length) in sensordata.

    MuJoCo stores all sensor readings in a flat array (data.sensordata).
    This function figures out where each named sensor lives in that array
    so we can extract them by name later.
    """
    sensor_map = {}
    adr = 0
    for i in range(model.nsensor):
        name = model.sensor(i).name
        dim  = model.sensor(i).dim[0]
        sensor_map[name] = (adr, dim)
        adr += dim
    return sensor_map


def read_sensor(data, sensor_map, name):
    """Extract a named sensor's values from the flat sensordata array."""
    start, dim = sensor_map[name]
    return data.sensordata[start : start + dim].copy()


def build_sensor_data(data, sensor_map):
    """Package all sensors into a dict that gets passed to the policy.

    Returns a dict with:
        imu_gyro:      (3,) angular velocity of trunk
        imu_accel:     (3,) linear acceleration of trunk
        joint_pos:     (8,) joint positions [FL_hip, FL_knee, FR_hip, ...]
        joint_vel:     (8,) joint velocities, same order
        foot_contacts: (4,) contact forces [FL, FR, RL, RR]
    """
    joint_pos_names = [
        "FL_hip_pos", "FL_knee_pos", "FR_hip_pos", "FR_knee_pos",
        "RL_hip_pos", "RL_knee_pos", "RR_hip_pos", "RR_knee_pos",
    ]
    joint_vel_names = [
        "FL_hip_vel", "FL_knee_vel", "FR_hip_vel", "FR_knee_vel",
        "RL_hip_vel", "RL_knee_vel", "RR_hip_vel", "RR_knee_vel",
    ]
    touch_names = ["FL_touch", "FR_touch", "RL_touch", "RR_touch"]

    return {
        "imu_gyro":      read_sensor(data, sensor_map, "imu_gyro"),
        "imu_accel":     read_sensor(data, sensor_map, "imu_acc"),
        "joint_pos":     np.array([read_sensor(data, sensor_map, n)[0] for n in joint_pos_names]),
        "joint_vel":     np.array([read_sensor(data, sensor_map, n)[0] for n in joint_vel_names]),
        "foot_contacts": np.array([read_sensor(data, sensor_map, n)[0] for n in touch_names]),
    }


def run_simulation():
    """Run the full simulation and save results.

    Steps:
    1. Load model and reset to initial pose
    2. Settle for 0.5s (no policy, just hold init pose)
    3. Run 8s of walking, calling policy.get_action() each control step
    4. Record all raw data and save to sim_results.npz
    """
    # ── Load model ──────────────────────────────────────────
    model = mujoco.MjModel.from_xml_path("dog.xml")
    data  = mujoco.MjData(model)
    sensor_map = build_sensor_map(model)

    ctrl_dt = model.opt.timestep * SUBSTEPS  # ~0.01s per control step

    # ── Reset to initial pose ───────────────────────────────
    mujoco.mj_resetData(model, data)
    data.qpos[7:15] = INIT_POSE
    data.qpos[2]    = TRUNK_HEIGHT
    mujoco.mj_forward(model, data)

    # ── Settle phase (hold init pose, no policy) ────────────
    for _ in range(int(SETTLE_TIME / model.opt.timestep)):
        data.ctrl[:] = INIT_POSE
        mujoco.mj_step(model, data)

    # ── Recording arrays ────────────────────────────────────
    rec_time    = []
    rec_qpos    = []
    rec_qvel    = []
    rec_sensor  = []
    rec_ctrl    = []

    # ── Main simulation loop ────────────────────────────────
    step = 0
    print(f"Simulating {SIM_DURATION}s of walking...")
    print(f"  ctrl_dt={ctrl_dt*1000:.1f}ms  |  substeps={SUBSTEPS}")

    while data.time < (SETTLE_TIME + SIM_DURATION):
        t = data.time - SETTLE_TIME  # policy sees time starting at 0

        # Build sensor dict and ask the policy for joint targets
        sensor_data = build_sensor_data(data, sensor_map)
        action = get_action(t, sensor_data)
        data.ctrl[:] = action

        # Record state
        rec_time.append(t)
        rec_qpos.append(data.qpos.copy())
        rec_qvel.append(data.qvel.copy())
        rec_sensor.append(data.sensordata.copy())
        rec_ctrl.append(action.copy())

        # Step physics
        for _ in range(SUBSTEPS):
            mujoco.mj_step(model, data)

        step += 1

    # ── Save raw data ───────────────────────────────────────
    out_file = "sim_results.npz"
    np.savez(
        out_file,
        time       = np.array(rec_time),
        qpos       = np.array(rec_qpos),
        qvel       = np.array(rec_qvel),
        sensordata = np.array(rec_sensor),
        ctrl       = np.array(rec_ctrl),
    )
    print(f"Raw data saved to {out_file}  ({step} steps)")


def render_video(output_file="walking_gait.mp4", fps=60):
    """Render an MP4 video from saved simulation data.

    Loads sim_results.npz and replays the recorded qpos trajectory
    through the MuJoCo renderer. Call this after run_simulation().

    Args:
        output_file: path for the output MP4 file (default "walking_gait.mp4")
        fps: video frame rate (default 60)
    """
    import mediapy as media  # only imported when video is needed

    sim_file = "sim_results.npz"
    if not os.path.exists(sim_file):
        print(f"ERROR: {sim_file} not found. Run run_simulation() first.")
        return

    saved = np.load(sim_file)
    time_arr = saved["time"]
    qpos_arr = saved["qpos"]

    # Load model
    model = mujoco.MjModel.from_xml_path("dog.xml")
    data  = mujoco.MjData(model)

    # Renderer + camera setup
    renderer = mujoco.Renderer(model, height=1080, width=1920)
    camera   = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(model, camera)
    camera.distance  = 0.6
    camera.elevation = -20

    # Figure out how often to sample frames from the recorded steps
    ctrl_dt = np.median(np.diff(time_arr))
    frame_every = max(1, int(1.0 / (fps * ctrl_dt)))

    frames = []
    for i in range(len(qpos_arr)):
        if i % frame_every == 0:
            # Set the model state to the recorded qpos and recompute
            data.qpos[:] = qpos_arr[i]
            mujoco.mj_forward(model, data)

            camera.lookat[0] = data.qpos[0]
            camera.lookat[1] = data.qpos[1]
            camera.azimuth   = (camera.azimuth + 0.15) % 360
            renderer.update_scene(data, camera)
            frames.append(renderer.render().copy())

    media.write_video(output_file, frames, fps=fps)
    print(f"Video saved to {output_file}  ({len(frames)} frames)")
    renderer.close()


if __name__ == "__main__":
    run_simulation()

    # Render video only if --video flag is passed
    if "--video" in sys.argv:
        render_video()

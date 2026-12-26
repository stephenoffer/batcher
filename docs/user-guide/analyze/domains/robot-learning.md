# From robot logs to training data

This guide covers turning recorded robot data into something a policy can train on: reading logs and demonstration datasets, putting sensors on one clock, attaching poses, cutting action chunks, and scoring the trajectories that come back.

The functions here live in `batcher.robotics`. Each one takes a {py:class}`Dataset <batcher.Dataset>` and returns one, built from the same joins and window functions you would otherwise write by hand. For rotations, coordinate frames and point clouds, start with {doc}`robotics`.

The two steps that decide what the training rows contain are matching the sensors and cutting the chunks. This is what each does to the examples further down:

![Two panels. The first shows a camera, an IMU and a gripper on one time axis. The camera has frames at 0, 100 and 200, each with a shaded tolerance of 20 ticks either side. The IMU readings at 2 and 98 match the first two frames; those at 52 and 149 match none, so the frame at 200 has no IMU value, because the last reading is 51 ticks old. The gripper readings at 10, 95 and 205 match all three frames. The second panel shows action chunks of horizon 3 for an episode whose actions are 1, 2 and 3. Step 0 gets 1, 2, 3. Step 1 gets 2, 3 and a padded 3. Step 2 gets 3 and two padded 3s. The column action_is_pad marks the repeats, and a chunk never crosses into the next episode.](/_static/diagrams/robot_log_windows.svg)

## Read the recording

{py:obj}`bt.read.mcap <batcher.api.io_namespace.reader.Reader.mcap>` reads MCAP, the format ROS 2 records into, as one row per message. Payloads stay encoded unless you ask for them. Pass `decode=True` and name topics that share one message type, and each payload becomes a typed `message` struct:

```python
# docs: skip
import batcher as bt

imu = bt.read.mcap("s3://drives/2026-07-18/", topics=["/imu"], decode=True)
message = bt.col("message").struct
turn = message.field("angular_velocity").struct.field("z")
imu.filter(turn.abs() > 0.5).select("log_time", yaw_rate=turn)
```

An MCAP file carries the definition of every message type in it, so decoding needs no ROS installation and no generated message classes. ROS 1 and ROS 2 (CDR) messages are supported. A ROS time becomes a nanosecond timestamp, a duration becomes integer nanoseconds, and a byte array such as `sensor_msgs/Image.data` stays binary.

{py:obj}`bt.read.lerobot <batcher.api.io_namespace.reader.Reader.lerobot>` reads a [LeRobot](https://github.com/huggingface/lerobot) dataset, version 2 or 3, as one row per timestep:

```python
# docs: skip
steps = bt.read.lerobot("s3://demos/pusht", episodes=range(50))
steps.columns
# ['observation.state', 'action', 'episode_index', 'frame_index', 'timestamp',
#  'next.reward', 'next.done', 'next.success', 'index', 'task_index', 'task',
#  'observation.image']
```

`task` is the instruction the episode was recorded under. Each camera is a struct holding the path of its video file and the frame's `timestamp` in that file, so a query over states and actions never opens a video.

## Put sensors on one clock

Sensors sample at different rates and never at the same instant. {py:func}`synchronize <batcher.robotics.synchronize>` keeps the timestamps of one reference stream and gives each of its rows the nearest reading of every other:

```python
import batcher as bt
from batcher.robotics import synchronize

camera = bt.from_pydict({"t": [0, 100, 200], "frame": [0, 1, 2]})
imu = bt.from_pydict({"t": [2, 52, 98, 149], "gyro": [0.1, 0.2, 0.3, 0.4]})
gripper = bt.from_pydict({"t": [10, 95, 205], "width": [0.08, 0.05, 0.02]})

aligned = synchronize(camera, {"imu": imu, "gripper": gripper}, on="t", tolerance=20)
print(aligned.sort("t").select("t", "imu_t", "imu_gyro", "gripper_width").to_pydict())
# {'t': [0, 100, 200], 'imu_t': [2, 98, None], 'imu_gyro': [0.1, 0.3, None], 'gripper_width': [0.08, 0.05, 0.02]}
```

The IMU dropped out before the last frame, and the `tolerance` is what makes that visible. Without one, the frame at 200 would take the reading at 149 and nothing would say it was 51 ticks stale. Each stream's own timestamp comes along as `<stream>_t`, so you can measure how far every match was. Pass `drop_incomplete=True` to keep only the rows where every stream matched.

When a table holds many recordings, name the column that tells them apart with `by=`. Otherwise one robot's camera can be paired with another robot's IMU.

Use a timestamp column with real units where you have one. `tolerance` then takes a string such as `"20ms"` or a `timedelta`.

## Attach the pose at each measurement

The nearest pose is good enough for a camera at walking pace and not for a lidar on a moving vehicle. {py:func}`interpolate_poses <batcher.robotics.interpolate_poses>` finds the logged poses on either side of each measurement and interpolates between them, linearly for the translation and spherically for the rotation:

```python
from batcher.robotics import interpolate_poses

track = bt.from_pydict(
    {
        "t": [0, 100, 200],
        "tx": [0.0, 10.0, 20.0],
        "ty": [0.0, 0.0, 0.0],
        "tz": [0.0, 0.0, 0.0],
        "qx": [0.0, 0.0, 0.0],
        "qy": [0.0, 0.0, 0.0],
        "qz": [0.0, 0.0, 0.0],
        "qw": [1.0, 1.0, 1.0],
    }
)
returns = bt.from_pydict({"t": [25, 100, 230]})
print(interpolate_poses(returns, track, on="t").sort("t").select("t", "tx").to_pydict())
# {'t': [25, 100, 230], 'tx': [2.5, 10.0, None]}
```

The measurement at 230 falls after the last pose, so it has none. Set `max_gap` to refuse interpolating across a localizer dropout as well. The seven columns that come back are the pose {py:func}`se3_transform <batcher.se3_transform>` takes.

## Cut training windows

A policy that predicts a chunk of actions trains on one observation paired with the next several actions. {py:func}`action_chunks <batcher.robotics.action_chunks>` builds that target for every step:

```python
from batcher.robotics import action_chunks

steps = bt.from_pydict(
    {
        "episode_index": [0, 0, 0, 1, 1],
        "frame_index": [0, 1, 2, 0, 1],
        "action": [1.0, 2.0, 3.0, 8.0, 9.0],
    }
)
chunks = action_chunks(steps, horizon=3).sort("episode_index", "frame_index").to_pydict()
print(chunks["action"])
# [[1.0, 2.0, 3.0], [2.0, 3.0, 3.0], [3.0, 3.0, 3.0], [8.0, 9.0, 9.0], [9.0, 9.0, 9.0]]
print(chunks["action_is_pad"][1])
# [False, False, True]
```

A chunk never crosses into the next episode. Past the end it repeats the last action, and `action_is_pad` marks the repeats so your loss can mask them. Use `pad="drop"` to keep only complete chunks, or `pad="null"` to leave the gaps as nulls.

{py:func}`delta_windows <batcher.robotics.delta_windows>` is the general form. Offsets are rows relative to the current step, and negative ones look back:

```python
from batcher.robotics import delta_windows

history = steps.with_columns(state=bt.col("action") * 10)
window = delta_windows(history, {"state": [-1, 0], "action": range(2)}, pad="drop")
print(window.sort("episode_index", "frame_index").select("state", "action").to_pydict())
# {'state': [[10.0, 20.0]], 'action': [[2.0, 3.0]]}
```

LeRobot writes its `delta_timestamps` in seconds. Pass `fps=` with the dataset's frame rate to use those numbers as they are.

The result is an ordinary dataset. {doc}`robot-policies` takes it from here: decoding the camera frames, scaling the vectors and feeding the loop.

## Give a policy a rotation it can predict

A quaternion is a poor training target. `q` and `-q` are the same rotation, and a network's four outputs almost never have length one. Policies that predict an end-effector pose usually predict six numbers instead, the first two rows of the rotation matrix. {py:func}`quat_to_rot6d <batcher.quat_to_rot6d>` writes that target, and {py:func}`quat_from_rot6d <batcher.quat_from_rot6d>` turns a prediction back into a rotation, orthonormalizing it on the way:

```python
predicted = bt.from_pydict(
    {"r0": [2.0], "r1": [0.0], "r2": [0.0], "r3": [1.0], "r4": [3.0], "r5": [0.0]}
)
six = ("r0", "r1", "r2", "r3", "r4", "r5")
print(predicted.select(**bt.quat_from_rot6d(six)).to_pydict())
# {'qx': [0.0], 'qy': [0.0], 'qz': [0.0], 'qw': [1.0]}
```

The rows follow PyTorch3D's layout. Code that stacks the first two columns instead wants the same call on {py:func}`quat_inverse <batcher.quat_inverse>`'s result. A controller that takes an axis-angle command gets one from {py:func}`quat_to_rotvec <batcher.quat_to_rotvec>`. {py:func}`quat_from_rotvec <batcher.quat_from_rotvec>` reads one back, such as the end-effector orientation a robot arm logs:

```python
import math

logged = bt.from_pydict({"rx": [0.0], "ry": [0.0], "rz": [math.pi]})
turned = logged.select(**bt.quat_from_rotvec("rx", "ry", "rz"))
print(turned.select(**{c: bt.col(c).round(6) for c in turned.columns}).to_pydict())
# {'qx': [0.0], 'qy': [0.0], 'qz': [1.0], 'qw': [0.0]}
```

## Score a trajectory

Three functions compare what a robot estimated or did with what it should have. Each returns one row per run:

| Function | Answers |
|---|---|
| {py:func}`absolute_trajectory_error <batcher.robotics.absolute_trajectory_error>` | How far is the estimate from the truth? |
| {py:func}`relative_pose_error <batcher.robotics.relative_pose_error>` | How much does the estimate drift per step? |
| {py:func}`path_length <batcher.robotics.path_length>` | How far did it travel, and how far did it get? |

```python
from batcher.robotics import absolute_trajectory_error, path_length

pose = ["tx", "ty", "tz", "qx", "qy", "qz", "qw"]
runs = track.with_columns(run=bt.lit("a"), est_x=bt.col("tx") + 0.3)
score = absolute_trajectory_error(runs, ["est_x", *pose[1:]], pose, by="run")
print(score.select("run", "poses", rmse=bt.col("translation_rmse").round(3)).to_pydict())
# {'run': ['a'], 'poses': [3], 'rmse': [0.3]}
print(path_length(runs, order_by="t", by="run").to_pydict())
# {'run': ['a'], 'length': [20.0], 'displacement': [20.0]}
```

The absolute error fits no alignment, so both trajectories must share a frame. If yours differ by a constant offset, the relative error is the one to read, because an offset costs it nothing.

## Requirements and limitations

- `read.mcap` needs the `robotics` extra. `read.lerobot` needs nothing extra.
- `decode=True` reads one message type per call. It refuses `wstring` fields and the XCDR2 and parameter-list encodings, and it does not decode Protobuf, JSON or FlatBuffers payloads.
- `read.lerobot` returns where each frame is, not its pixels. {py:func}`decode_frames <batcher.robotics.decode_frames>` turns them into pixels.
- Windows count rows, so `delta_windows` assumes evenly sampled episodes. Resample an irregular one first.
- When two readings are equally near a reference timestamp, which one `synchronize` takes is not defined.

## See also

- {doc}`robot-policies` for training on the result and scoring the policy.
- {doc}`robotics` for coordinate frames, box overlap, camera projection and point clouds.
- {doc}`/api/relational/domains/robotics` for the reference.
- {doc}`/user-guide/moving-data/specialized-formats` for the MCAP, MDF4 and point-cloud readers.
- {doc}`/getting-started/tutorials/paths/robotics-engineer` for the whole path in order.

---
name: build-a-robotics-pipeline
description: Turn robot and vehicle recordings into training or evaluation data on Batcher — bt.read.mcap (typed ROS 1/2 messages), bt.read.lerobot, mdf and point clouds, sensor alignment with batcher.robotics.synchronize, pose interpolation, coordinate-frame transforms, action chunks and observation windows, 3D box overlap, camera projection, and trajectory error. Invoke when a task involves a robot or drive log, ROS bags in MCAP, LeRobot or imitation-learning data, lidar, poses, quaternions, or a policy's training windows.
---

# Build a robotics pipeline

Everything here is ordinary relational Batcher with more functions, so read
`write-a-batcher-pipeline` for the basics. The guide with worked examples is
`docs/user-guide/analyze/domains/robot-learning.md`, then `robot-policies.md` beside it for
pixels, scaling, returns and evaluation; frames, boxes and cameras are in
`docs/user-guide/analyze/domains/robotics.md`.

## Pick the reader

| Data | Call | A row is |
|---|---|---|
| ROS 1/2 log in MCAP | `bt.read.mcap(path, topics=["/imu"], decode=True)` | a message |
| LeRobot dataset, v2 or v3 | `bt.read.lerobot(root, episodes=range(50))` | a timestep |
| CAN/MDF4 measurement | `bt.read.mdf(path, signals=[...])` | a sample |
| `.pcd`/`.ply`/`.bin` sweep | `bt.read.point_cloud(path)` | a point |

`decode=True` handles one message type per call. Read each type separately, then align.
Without it, payloads stay as bytes in `data`. Filter on `topic` and `log_time`: both are
answered from the file's index.

## The order that works

1. Read each stream on its own, projecting only the fields you need.
1. `synchronize(reference, {"imu": imu, ...}, on="log_time", by="run", tolerance="20ms")`,
   with the slowest sensor as the reference.
1. Move points or detections between frames with `bt.se3_transform`.
1. `VectorScaler("action", method="quantile").fit(steps)` from `batcher.ml.preprocessors`,
   before windowing, and save it with the checkpoint for `inverse_transform` on the robot.
1. `action_chunks(steps, horizon, by="run", order_by="log_time")`, or `delta_windows` when
   observations need history too. `fps=` makes its offsets seconds.
1. `decode_frames(steps, cameras, size=(224, 224))` last, so nothing sorts or joins pixels. A
   windowed camera also needs `window=`.
1. Stream into training with `iter_batches`, or write Parquet once and train from that.

## Traps

Each of these gives a plausible wrong answer rather than an error.

- **Quaternions are `(x, y, z, w)`, scalar last.** nuScenes, Waymo and Eigen's constructor
  put `w` first. Reorder at the read.
- **Always pass `by=` when a table holds several recordings.** Otherwise one run is aligned
  with, or chunked into, another.
- **Always pass `tolerance=` or `max_gap=`.** Without one, a sensor that dropped out is
  matched to a stale reading. Check `<stream>_t` against the reference time.
- **Mask the padding.** `pad="edge"` repeats the last action; the loss must use
  `<column>_is_pad`.
- **`se3_inverse_transform` goes into a frame, `se3_transform` comes out of it.** Name poses
  `target_from_source` and the direction reads off the name.
- **`camera_project` wants the optical frame** (Z forward, X right, Y down), not the camera
  body frame.
- **Box `z` is the middle.** KITTI's is the bottom.
- **Shuffle after `decode_frames`, not before.** Steps of one episode share a pass through its
  video; steps in random order mostly do not.
- **Pass `bootstrap=` to `advantages` when episodes hit a time limit.** Without it a cut-off
  episode counts as a finished one.
- **Read the interval, not the rate.** `success_rate` over twenty episodes rarely separates two
  policies.
- **`absolute_trajectory_error` fits no alignment.** Trajectories in different frames score
  their offset. Use `relative_pose_error` for drift.

## Before you call it done

- Plot or print the match gaps, and count rows `synchronize` left null.
- Check that chunk count equals step count for `pad="edge"`, and that no chunk crosses an
  episode.
- For a cluster run, see `run-a-distributed-job`. These functions are joins, windows and
  expressions, so nothing changes in the code.

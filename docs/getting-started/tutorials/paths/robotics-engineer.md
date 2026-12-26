# Robotics engineer learning path

Take robot and vehicle recordings to the tables you train and evaluate on: read logs, align sensors, move points between frames, and cut training windows.

## Reading order

1. {doc}`Getting started </getting-started/index>`: install and run a first query.
1. {doc}`Your first pipeline </getting-started/tutorials/foundations/first-pipeline>`: how a lazy query is built and run.
1. {doc}`Specialized formats </user-guide/moving-data/specialized-formats>`: MCAP logs, MDF4 measurements and point clouds.
1. {doc}`Robotics and autonomous driving </user-guide/analyze/domains/robotics>`: rotations, poses, coordinate frames, boxes and cameras.
1. {doc}`From robot logs to training data </user-guide/analyze/domains/robot-learning>`: sensor alignment, action chunks and trajectory scores.
1. {doc}`Train and evaluate a robot policy </user-guide/analyze/domains/robot-policies>`: camera frames, scaling, returns and evaluation scores.
1. {doc}`Joins </user-guide/analyze/joins>`: the as-of join underneath the alignment functions.
1. {doc}`Training </ml/training/index>`: feeding the result to a training loop.
1. {doc}`Robot log reference </api/relational/domains/robotics>` and {doc}`rigid-body reference </api/relational/domains/spatial>`.

## Example: align, then chunk

A camera at 10 Hz and an arm at 50 Hz become one row per frame, each carrying the actions that follow it:

```python
import batcher as bt
from batcher.robotics import action_chunks, synchronize

frames = bt.from_pydict({"demo": [0] * 4, "t": [0, 100, 200, 300], "frame": [0, 1, 2, 3]})
arm = bt.from_pydict(
    {"demo": [0] * 16, "t": [i * 20 + 1 for i in range(16)], "action": [i / 10 for i in range(16)]}
)

steps = synchronize(frames, {"arm": arm}, on="t", by="demo", tolerance=15)
train = action_chunks(steps, 2, action="arm_action", by="demo", order_by="t")
print(train.sort("t").select("frame", "arm_action").to_pydict())
# {'frame': [0, 1, 2, 3], 'arm_action': [[0.0, 0.5], [0.5, 1.0], [1.0, 1.5], [1.5, 1.5]]}
```

## Runnable examples

- [`examples/robotics/training_windows.py`](https://github.com/stephenoffer/batcher/blob/main/examples/robotics/training_windows.py) goes from two sensor streams to padded action chunks.
- [`examples/robotics/policy_training.py`](https://github.com/stephenoffer/batcher/blob/main/examples/robotics/policy_training.py) scales vectors, computes returns and compares two policies.
- [`examples/robotics/detection_scoring.py`](https://github.com/stephenoffer/batcher/blob/main/examples/robotics/detection_scoring.py) matches 3D boxes and projects them into a camera.
- [`examples/robotics/point_clouds.py`](https://github.com/stephenoffer/batcher/blob/main/examples/robotics/point_clouds.py) puts a lidar sweep in world coordinates and thins it.

## See also

- {doc}`/getting-started/tutorials/paths/ml-engineer` for inference and GPUs over the same data.
- {doc}`/user-guide/analyze/time-series` for smoothing and resampling a sensor feed.

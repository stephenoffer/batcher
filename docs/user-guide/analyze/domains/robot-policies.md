# Train and evaluate a robot policy

This guide covers the data work around training a policy: decoding camera frames for each step, scaling state and action vectors, feeding a training loop, computing returns for reinforcement learning, and scoring an evaluation. It starts where {doc}`robot-learning` stops, with episodes already read and aligned.

## Decode the camera frames

{py:obj}`bt.read.lerobot <batcher.api.io_namespace.reader.Reader.lerobot>` gives each camera as a video path and a timestamp. {py:func}`decode_frames <batcher.robotics.decode_frames>` replaces that with pixels, one `(height, width, 3)` uint8 RGB tensor per step:

```python
# docs: skip
import batcher as bt
from batcher.robotics import decode_frames

steps = bt.read.lerobot("s3://<your-bucket>/demos")
cameras = ["observation.images.top", "observation.images.wrist"]
images = decode_frames(steps, cameras, size=(224, 224))
```

Decoding needs PyAV, which the `video` extra installs. It runs on the CPU, so on a cluster this stage can use machines without GPUs while training holds the ones that have them.

A video file is opened once for a run of neighbouring steps rather than once per step. That works best while the steps of an episode are still together. Shuffle the episodes, or shuffle in the loader after decoding, instead of shuffling every row first. In episode order it decodes 3.0x to 5.5x faster than a PyAV thread per core, and fully shuffled it is level to 1.25x faster. {doc}`/benchmarks/results/multimodal-ingest` has the runs.

The frame you get is the one nearest the timestamp. If the nearest one is more than half a frame away, the query fails and names the file, because a video that has drifted from its states would otherwise train the policy on mismatched pairs.

For a policy that sees several past frames, window the camera first and say how many moments each step holds. The result is one `(n, height, width, 3)` tensor per step:

```python
# docs: skip
from batcher.robotics import delta_windows

history = delta_windows(steps, {cameras[0]: [-0.1, 0.0], "action": [0.0, 0.1, 0.2]}, fps=10)
images = decode_frames(history, cameras[0], size=(224, 224), window=2)
```

With `fps=`, the offsets are in seconds, the way LeRobot writes its `delta_timestamps`.

### Decode on a cluster

Pass `distributed=True` to `collect`, `iter_batches` or a write. The windows are cut first, and with `collect` or a write the workers then decode them. A write streams each worker's frames into its own file, so neither the driver nor a worker holds the decoded dataset:

```python
# docs: skip
images.write.parquet("s3://<your-bucket>/decoded", distributed=True)
```

`iter_batches(distributed=True)` cuts the windows on the workers and decodes on the machine that is reading, a few batches at a time. That suits a training loop that has its own cores. To decode on the workers instead, write first and read the frames back.

With `collect`, a worker reads whole Parquet row groups, so steps stored in one file with one row group are all decoded by one worker. A window or a sort before `decode_frames` divides the rows again: `steps.sort("index")` keeps the recorded order and spreads the decoding.

If you train on the same episodes for many epochs, decode once and write the result to local disk with `images.write.parquet(...)`. Pixels are far larger than the video they came from: 224 by 224 RGB is 147 KiB a frame before compression.

## Scale states and actions

The dimensions of an action have different units, so each needs its own scale. {py:class}`VectorScaler <batcher.ml.preprocessors.VectorScaler>` learns one per dimension:

```python
import batcher as bt
from batcher.ml.preprocessors import VectorScaler

steps = bt.from_pydict({"action": [[0.0, 100.0], [1.0, 300.0], [2.0, 200.0]]})
scaler = VectorScaler("action", method="min_max").fit(steps)
scaled = scaler.transform(steps)
print(scaled.to_pydict())
# {'action': [[-1.0, -1.0], [0.0, 1.0], [1.0, 0.0]]}
print(scaler.inverse_transform(scaled).to_pydict())
# {'action': [[0.0, 100.0], [1.0, 300.0], [2.0, 200.0]]}
```

`method="quantile"` maps the 1st to 99th percentile onto -1 to 1 instead of the full range, which is the better choice when a few recorded commands are far outside the rest. Fit before cutting chunks, so that padding isn't counted. Save the fitted scaler with {py:func}`save <batcher.ml.preprocessors.save>` next to the checkpoint: the robot needs `inverse_transform` with the same numbers.

## Feed the training loop

The result is an ordinary dataset, so every loader in {doc}`/ml/training/data-loaders` takes it. For several GPUs, {doc}`/ml/training/distributed-training` covers giving each rank its own share.

```python
# docs: skip
for batch in images.ml.iter_torch_batches(batch_size=64, device="auto", prefetch_batches=2):
    loss = policy(batch[cameras[0]], batch["action"])
```

The same dataset can go through a model instead of into one. {doc}`/ml/inference/index` covers running a perception model over the frames to label them, or a large policy to record the outputs a smaller one is distilled from.

## Compute returns and advantages

Reinforcement learning trains on rollouts, with a row per environment step. {py:func}`discounted_returns <batcher.robotics.discounted_returns>` adds what each step went on to earn:

```python
from batcher.robotics import discounted_returns

rollouts = bt.from_pydict(
    {
        "episode_index": [0, 0, 0],
        "frame_index": [0, 1, 2],
        "reward": [0.0, 0.0, 1.0],
        "value": [0.5, 0.5, 0.5],
    }
)
out = discounted_returns(rollouts, gamma=0.5).sort("frame_index")
print(out.select(r=bt.col("return").round(6)).to_pydict())
# {'r': [0.25, 0.5, 1.0]}
```

{py:func}`advantages <batcher.robotics.advantages>` computes generalized advantage estimates from the rewards and a critic's values, along with the targets to train that critic on:

```python
from batcher.robotics import advantages

out = advantages(rollouts, gamma=1.0, lam=1.0).sort("frame_index")
print(out.select("advantage", "value_target").to_pydict())
# {'advantage': [0.5, 0.5, 0.5], 'value_target': [1.0, 1.0, 1.0]}
```

An episode that hit a time limit didn't fail. Pass `bootstrap=` with a column holding the critic's value of the state after the last step, and zero where the episode really ended. Without it, every episode counts as finished. A null reward counts as zero, and a null value leaves the advantage null at that step and the ones before it.

## Score an evaluation

{py:func}`success_rate <batcher.robotics.success_rate>` turns one row per evaluated episode into a rate with a confidence interval:

```python
from batcher.robotics import success_rate

runs = bt.from_pydict(
    {
        "policy": ["new"] * 20 + ["old"] * 20,
        "success": [i < 17 for i in range(20)] + [i < 14 for i in range(20)],
    }
)
scores = success_rate(runs, by="policy").sort("policy")
print(scores.select("policy", "success_rate", low=bt.col("low").round(2), high=bt.col("high").round(2)).to_pydict())
# {'policy': ['new', 'old'], 'success_rate': [0.85, 0.7], 'low': [0.64, 0.48], 'high': [0.95, 0.85]}
```

Seventeen out of twenty looks better than fourteen, but the intervals overlap widely, so twenty episodes haven't settled which policy is better. Group by the scenario as well to find where a policy fails, and record the seed and the version of the scenario set as columns so that two runs can be compared later.

## Requirements and limitations

- `decode_frames` needs the `video` extra. It decodes on the CPU, and it refuses MPEG program streams (`.mpg`), which do not time every frame. It also refuses the few codecs that never mark a keyframe, such as QuickTime Animation.
- Videos need a constant offset between their own clock and the timestamps, which is what LeRobot writes.
- `VectorScaler` needs vectors of one length, turns one of another length into null, and scales single steps rather than chunks.
- `success_rate` treats episodes as independent. Repeating one seed many times doesn't narrow the true uncertainty, although the interval will say it does.

## See also

- {doc}`robot-learning` for reading logs, aligning sensors and cutting action chunks.
- {doc}`/api/relational/domains/robotics` for the reference.
- {doc}`/ml/training/index` for loaders, checkpoints and multi-GPU training.

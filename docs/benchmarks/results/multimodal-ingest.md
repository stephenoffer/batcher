# Multimodal ingest

This page reports how fast Batcher turns media files into model-ready tensors: camera frames, LiDAR sweeps, audio clips, video and robot logs. For robotics and physical-AI work that step, not the model, is often the hot path, because the accelerator waits on it.

Every run is correctness-gated: frame counts, point counts and output shapes must match across engines before a time is recorded. Image, point-cloud and audio decode ran on a single 96-core CPU node. The audio-model and video results ran on an 8xT4 Ray cluster, and the robot-log results on a 64-vCPU node.

## Image decode and resize

The benchmark decodes 2,000 JPEG frames and resizes them from 640x480 to 224x224, the standard vision-model preprocessing step. On an idle 96-core node, best of three warm (2026-07-11):

| Engine | Time | Throughput |
|---|---:|---:|
| **Batcher** | **351 ms** | **5,693 img/s** |
| Daft | 838 ms | 2,388 img/s |

A later run on the same node under load (a load average of 13 to 17) added Ray Data:

| Engine | Time | Throughput | Batcher's lead |
|---|---:|---:|---:|
| **Batcher** | 418 to 430 ms | 4,649 to 4,788 img/s | |
| Daft 0.7.23 | 780 to 845 ms | 2,368 to 2,565 img/s | **1.87x to 1.96x** |
| Ray Data 2.56 | 2,731 to 2,762 ms | 724 to 732 img/s | **6.35x to 6.61x** |

## Curation and augmentation

Screening and augmenting a corpus needs measures such as entropy and perceptual hashes. Neither Daft nor Ray Data has these natively, so their users write a per-row Pillow UDF. On the same 2,000 frames, Batcher's native entropy, perceptual hash and horizontal flip ran in 1,298 ms against 7,361 ms for a per-row Pillow loop, **5.7x** faster, because the native path fans every row across the machine.

## Point clouds and LiDAR

On the idle 96-core node, 20,000 frames of 4,096 by 3 points streamed to torch through {py:meth}`iter_torch_batches <batcher.api.dataset.ml.DatasetML.iter_torch_batches>`:

| Metric | Batcher |
|---|---:|
| Time | **932 ms** |
| Throughput | **21,467 frames/s** |

That falls out of the tensor-column representation and the concurrent file read, with no modality-specific code.

## Audio

Audio decodes natively through `col(...).audio.decode()`, with per-row fan-out across every core, even on a corpus smaller than one morsel. Against a per-clip `soundfile` loop on the 96-core node, decode is **19.8x** faster, 20.4 ms against 405.8 ms for 2,000 clips, and resampling to 16 kHz matches `soxr`, the resampler `librosa` calls.

The end-to-end audio pipeline, a torchaudio mel spectrogram followed by ResNet-18 on the GPU, sustains **38,546 clip/s** over 8xT4 with 16,384 clips and 100% prediction agreement.

## Video

Each row is a 16-frame clip of about 0.6 MB, run through per-frame ResNet-18, mean-pooled and labeled. On 8xT4 with 4,096 clips, Batcher runs at **2,074.8 clip/s** with no configuration and identical predictions. No batch size is needed because a morsel splits at 16,384 rows or 1 MiB, whichever trips first:

```python
import batcher as bt

cfg = bt.active_config().execution
print(cfg.morsel_rows, cfg.morsel_bytes)
# 16384 1048576
```

## Robot logs

Turning a robot log into training data takes four steps, and each is measured against the tool a robotics team is likely to run it with. The log holds 1,000,000 IMU messages (4.8 GB of MCAP). The alignment step matches 2,000,000 camera frames to 20,000,000 IMU readings from 200 robots, and the chunking step pairs 20,000,000 steps with their next 16 actions. Two runs on a 64-vCPU Xeon Platinum 8375C node with 45 of them available to the job, best of five in each (2026-12-25):

| Step | Batcher | Compared with | Result |
|---|---:|---:|---:|
| Read every message | **995 to 1,024 ms** | `mcap` library: 3,834 to 3,901 ms | **3.8x to 3.9x** faster |
| Decode the IMU payloads | **967 to 990 ms** | `mcap_ros2`: 8,980 to 9,335 ms | **9.1x to 9.7x** faster |
| Align the camera to the IMU | **52 ms** | DuckDB: 357 to 358 ms | **6.9x** faster |
| | | Polars: 565 to 575 ms | **10.9x to 11.0x** faster |
| Cut 16-action chunks | **617 to 642 ms** | DuckDB: 762 to 769 ms | **1.2x** faster |
| | | NumPy: 3,376 to 3,392 ms | **5.3x to 5.5x** faster |

Two things about the comparison matter when you read it. The `mcap` and `mcap_ros2` libraries run on one core and return Python objects, while Batcher uses every core and returns Arrow columns, so those rows compare what you would run, not one core with another. DuckDB has no nearest-match join, so its alignment is two joins, one in each direction, and Batcher and Polars each run one.

## Camera frames for a policy

A training step needs one frame per camera out of the middle of a video. The usual dataset class opens the file, seeks and decodes for every step. {py:func}`decode_frames <batcher.robotics.decode_frames>` groups the steps of a batch by file instead. This decodes 9,600 steps from 64 H.264 clips of 640x480, resized to 224x224, on the same kind of node. Every engine uses PyAV and returns identical pixels. The PyAV column runs the one-step function on a thread per core (2026-12-26, best of three in each of two runs):

| Steps arrive | Keyframe every | Batcher | PyAV, a thread per core | Result |
|---|---:|---:|---:|---:|
| In episode order | 30 frames | **3,014 to 3,018 frames/s** | 543 to 548 | **5.5x** faster |
| In episode order | 2 frames | **3,169 to 3,189 frames/s** | 1,066 to 1,074 | **3.0x** faster |
| Shuffled | 30 frames | **685 to 686 frames/s** | 544 to 547 | **1.25x** faster |
| Shuffled | 2 frames | 1,102 to 1,105 frames/s | 1,068 to 1,070 | level (1.03x) |

The gain comes from neighbouring steps sharing one pass through a file, so shuffling every row beforehand gives it away. Shuffle the episodes, or use the loader's shuffle buffer after decoding.

## What makes the image path fast

Image ingest went from about 350 img/s to 5,693 img/s through five engine changes, each of which applies beyond images:

- Media-decode kernels decode per row in parallel, and a plan containing media decode uses every core.
- The image reader emits `arrow.fixed_shape_tensor` metadata directly, so the decode stays native end to end.
- SIMD resize through `fast_image_resize`.
- DCT-scaled JPEG decode at 1/2, 1/4 or 1/8 when the source is at least twice the target size.
- One concurrent read wave over all files.

:::{tip}
Keep media steps native. A per-batch Python UDF in the middle of a native pipeline costs about half the throughput even when it does nothing, so write the step as an expression wherever you can.
:::

## Reproduce

```bash
python benchmarks/scenarios/image_decode.py
python benchmarks/scenarios/image_decode.py --suite curate
python benchmarks/scenarios/point_cloud_load.py
python benchmarks/scenarios/audio_decode.py
python benchmarks/scenarios/robotics/robot_log.py --messages 1000000 --rows 20000000 --runs 5
python benchmarks/scenarios/robotics/camera_frames.py --episodes 64
python benchmarks/scenarios/robotics/camera_frames.py --episodes 64 --gop 2
python benchmarks/cluster/gpu_audio.py
python benchmarks/cluster/gpu_video.py
```

## See also

- {doc}`/benchmarks/results/ai-and-gpu`: the ten GPU workload families.
- {doc}`/benchmarks/comparisons/vs-daft`: the engine the image pipeline is measured against.
- {doc}`/ml/preparing/multimodal/index`: how to write these pipelines.
- {doc}`/user-guide/analyze/domains/robot-learning`: the robot-log steps, from reading a log to training on it.
- {doc}`/user-guide/analyze/domains/robot-policies`: decoding camera frames and training on them.
- {doc}`/architecture/deep-dives/memory/tensor-columns`: the `fixed_shape_tensor` representation the image reader emits.
- {doc}`/architecture/deep-dives/operators/morsel-parallelism`: how the executor sizes its thread pool.
- {doc}`/user-guide/transform/columns/udfs`: the cost of the Python boundary, and how to avoid paying it.
- {doc}`/benchmarks/methodology`: the machines behind each table.

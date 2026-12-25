# Robot log reference

Functions over whole robot logs, imported from `batcher.robotics`. Each takes a {py:class}`Dataset <batcher.Dataset>` and returns one. To learn them, start with {doc}`/user-guide/analyze/domains/robot-learning`.

The per-row functions for rotations, poses, boxes and cameras are in {doc}`spatial`.

```{eval-rst}
.. currentmodule:: batcher.robotics
```

## Aligning sensors

`synchronize` takes the nearest reading. `interpolate_poses` computes the pose between two logged ones.

```{eval-rst}
.. autosummary::
   :toctree: generated
   :nosignatures:

   interpolate_poses
   synchronize
```

## Training windows

`action_chunks` is the common case of `delta_windows`: one column, this step and the ones after it.

```{eval-rst}
.. autosummary::
   :toctree: generated
   :nosignatures:

   action_chunks
   delta_windows
```

## Trajectory scores

Each returns one row per run. Distances are in the poses' own units and rotations in radians.

```{eval-rst}
.. autosummary::
   :toctree: generated
   :nosignatures:

   absolute_trajectory_error
   path_length
   relative_pose_error
```

## See also

- {doc}`spatial` for rotations, poses, box overlap and camera projection.
- {doc}`/api/symbols/readers-and-writers` for `read.mcap` and `read.lerobot`.

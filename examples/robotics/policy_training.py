"""From demonstrations to training batches, then scoring the policy that comes out.

Covers the numbers either side of a training run: scaling state and action vectors, cutting
action chunks with offsets in seconds, computing returns and advantages for reinforcement
learning, and comparing two policies on an evaluation without over-reading it.

Run:
    python examples/robotics/policy_training.py
"""

from __future__ import annotations

import math

import batcher as bt
from batcher import col
from batcher.ml.preprocessors import VectorScaler
from batcher.robotics import advantages, delta_windows, discounted_returns, success_rate

FPS = 10

# 1. Two episodes. The arm joint is in radians, the gripper in metres.
rows = [(e, i, [math.sin(i / 3 + e), 0.08 - 0.01 * i]) for e in range(2) for i in range(6)]
steps = bt.from_pydict(
    {
        "episode_index": [r[0] for r in rows],
        "frame_index": [r[1] for r in rows],
        "action": [r[2] for r in rows],
    }
)

# 2. Scale each dimension by its own statistics, then window. Fitting after windowing would
#    count the padded repeats.
scaler = VectorScaler("action", method="quantile").fit(steps)
scaled = scaler.transform(steps)
batches = delta_windows(scaled, {"action": [0.0, 0.1, 0.2]}, fps=FPS)
first = batches.sort("episode_index", "frame_index").limit(1).to_pydict()
assert len(first["action"][0]) == 3
assert len(first["action"][0][0]) == 2

# 3. The same scaler turns a prediction back into a command.
order = ("episode_index", "frame_index")
restored = scaler.inverse_transform(scaled).sort(*order).to_pydict()["action"]
for got, (_, _, want) in zip(restored, rows, strict=True):
    assert all(math.isclose(a, b, abs_tol=1e-12) for a, b in zip(got, want, strict=True))

# 4. A rollout that reaches the goal, and one a time limit cut off. The critic still expects
#    reward from the second, so its last step carries that value forward.
rollouts = bt.from_pydict(
    {
        "episode_index": [0, 0, 0, 1, 1, 1],
        "frame_index": [0, 1, 2, 0, 1, 2],
        "reward": [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        "value": [0.5, 0.7, 0.9, 0.5, 0.6, 0.7],
        "value_after": [0.0, 0.0, 0.0, 0.0, 0.0, 0.8],
    }
)
returns = discounted_returns(rollouts, gamma=0.5).sort(*order).to_pydict()["return"]
assert [round(r, 9) for r in returns] == [0.25, 0.5, 1.0, 0.0, 0.0, 0.0]

targets = advantages(rollouts, gamma=0.99, lam=0.95, bootstrap="value_after")
last = targets.filter(col("frame_index") == 2).sort("episode_index").to_pydict()["advantage"]
assert math.isclose(last[0], 1.0 - 0.9)
assert math.isclose(last[1], 0.99 * 0.8 - 0.7)

# 5. Two policies, twenty episodes each. 17 beats 14, but the intervals overlap, so twenty
#    episodes have not settled it.
runs = bt.from_pydict(
    {
        "policy": ["new"] * 20 + ["old"] * 20,
        "success": [i < 17 for i in range(20)] + [i < 14 for i in range(20)],
    }
)
scores = success_rate(runs, by="policy").sort("policy").to_pydict()
assert scores["success_rate"] == [0.85, 0.7]
assert scores["low"][0] < scores["high"][1]
for policy, rate, low, high in zip(
    scores["policy"], scores["success_rate"], scores["low"], scores["high"], strict=True
):
    print(f"{policy}: {rate:.0%} ({low:.0%} to {high:.0%})")

print("ok: robotics/policy_training")

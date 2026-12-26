#!/usr/bin/env python3
"""Draw `robot_log_windows.svg` -- a recorded log becoming training windows.

Source of truth: `docs/user-guide/analyze/domains/robot-learning.md`. The camera, IMU and
gripper timestamps are the page's own `synchronize` example with `tolerance=20`: the frame at
200 has no IMU reading within 20 ticks (the last is at 149), so its IMU value is null. The
lower band is the page's `action_chunks(steps, horizon=3)` example for episode 0, whose
actions are 1, 2, 3: a chunk past the end repeats the last action and is flagged as padding.

Drawn on a time axis because the two ideas are both about time: which reading counts as "at"
a frame, and where a chunk runs off the end of its episode.
"""

from __future__ import annotations

from _authoring import AMBER_DEEP, BLUE, GREY, band, label, note, pill, svg, write

W, H = 980, 520
X0, PX = 170, 2.6  # tick 0, and pixels per tick


def at(tick: int) -> float:
    return X0 + tick * PX


def dot(tick: int, y: float, color: str) -> str:
    return f'<circle cx="{at(tick)}" cy="{y}" r="7" fill="{color}"/>'


def lane(y: float, name: str) -> str:
    line = f'<path d="M {X0 - 20} {y} L {at(215)} {y}" stroke="{GREY}" stroke-width="1.2"/>'
    return label(38, y + 4, name) + line


body: list[str] = [
    band(20, 20, 940, 268, "SYNCHRONIZE: ONE ROW PER CAMERA FRAME, TOLERANCE 20"),
]
for frame in (0, 100, 200):
    left = max(at(frame - 20), X0 - 20)
    width = at(frame + 20) - left
    body.append(
        f'<rect x="{left}" y="62" width="{width}" height="156" rx="8" class="pill-blue" '
        f'opacity="0.55"/>'
    )
body += [lane(84, "camera"), lane(138, "imu"), lane(192, "gripper")]
body += [dot(t, 84, BLUE) for t in (0, 100, 200)]
body += [dot(t, 138, BLUE if t in (2, 98) else GREY) for t in (2, 52, 98, 149)]
body += [dot(t, 192, BLUE) for t in (10, 95, 205)]
body += [note(at(t) + 11, 128, f"t={t}") for t in (52, 149)]
body += [
    label(760, 108, "frame 200 has no IMU"),
    note(760, 128, "The last reading, at 149, is"),
    note(760, 145, "51 ticks old, so the value"),
    note(760, 162, "is null instead of stale."),
    note(38, 248, "Shaded: within the tolerance of a frame. Blue: matched. Grey: not matched."),
    note(
        38, 268, "Each stream keeps its own timestamp, so the size of every gap stays measurable."
    ),
    band(20, 306, 940, 196, "ACTION CHUNKS: HORIZON 3, EPISODE 0", "amber"),
]
for row, chunk in enumerate(((1, 2, 3), (2, 3, 3), (3, 3, 3))):
    y = 350 + row * 38
    body.append(label(38, y + 18, f"step {row}"))
    for col, action in enumerate(chunk):
        pad = row + col > 2
        x = X0 - 40 + col * 118
        style = (
            f'class="surface" stroke-dasharray="5 4" style="stroke:{AMBER_DEEP}"'
            if pad
            else 'class="band-blue"'
        )
        body.append(f'<rect x="{x}" y="{y}" width="106" height="28" rx="7" {style}/>')
        text = f"{action} (pad)" if pad else f"{action}"
        body.append(label(x + 53, y + 19, text, anchor="middle", size=12))
body += [
    pill(530, 372, "action_is_pad", "amber"),
    note(530, 400, "A chunk never crosses into the next episode. Past the end it"),
    note(530, 417, "repeats the last action, and the flag lets the loss skip it."),
    note(38, 484, "Dashed cells are repeats of the last action."),
]

write("robot_log_windows", svg(W, H, "".join(body)))
print("wrote robot_log_windows.svg")

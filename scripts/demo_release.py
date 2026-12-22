"""Build the offline reports from generated motion. Run with python -m scripts.demo_release."""

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from pyramid import analysis, pipeline, umi
from pyramid.annotation.config import Settings
from pyramid.annotation.driver import annotate
from pyramid.storage import save

TASKS = (
    "Lift the tray.",
    "Push the cube.",
    "Place the cup on the table.",
    "Open the drawer.",
)


def episode(index, *, spike=False):
    """A smooth trajectory in the Hy layout, with one optional position outlier."""
    fps = 20
    t = np.arange(5 * fps + 1) / fps
    n = len(t)
    style = index % len(TASKS)
    reach = (1 - np.cos(np.pi * np.clip(t / 2, 0, 1))) / 2
    move = (1 - np.cos(np.pi * np.clip((t - 2) / 2, 0, 1))) / 2
    travel = 0.08 + 0.005 * index
    dx, dy, dz = ((0, 0, 1), (1, 0, 0), (0, 1, -0.5), (-1, 0, 0))[style]
    hands, gaps = [], []
    for left in (True, False):
        # Only the tray uses both hands equally.
        scale = 0.1 if left and style else 1.0
        x = 0.3 + scale * (0.12 * reach + dx * travel * move)
        y = (0.16 if left else -0.16) + scale * dy * travel * move
        z = 0.2 + scale * (0.02 * np.sin(np.pi * reach) + dz * travel * move)
        yaw = scale * (0.05 + index / 100) * np.sin(np.pi * t / t[-1])
        # Write the source basis so the real adapter must undo this rotation.
        q = (
            Rotation.from_euler("z", yaw[:, None])
            * Rotation.from_matrix(umi.HY_C).inv()
        )
        hands.append(np.column_stack((x, y, z, q.as_quat())))
        gaps.append(0.06 - scale * 0.04 * np.clip((t - 1.7) / 0.4, 0, 1))
    pose = np.column_stack(hands)
    if spike:
        pose[n // 2, 7] += 0.35
    grip = np.column_stack(gaps)
    names = [s + k for s in ("left_", "right_") for k in umi.XYZQ]
    fingers = ["left_gripper", "right_gripper"]
    return {
        "unit": f"synthetic/episode_{index:03d}",
        "provenance": {"synthetic": True, "injected_position_spike": spike},
        "episode": {
            "episode_index": index,
            "length": n,
            "tasks": [f"[Synthetic] {TASKS[style]}"],
        },
        "info": {
            "robot_type": "umi_handheld_bimanual",
            "fps": fps,
            "features": {
                umi.STATE: {"names": names, "shape": [len(names)]},
                umi.ACTION: {"names": names, "shape": [len(names)]},
                umi.GRIP: {"names": fingers, "shape": [len(fingers)]},
            },
            "custom": {
                "source": {"dataset": umi.HY.repo, "synthetic": True},
                "eef": {"quat_order": "xyzw", "position_unit": "m"},
                "action_space": "eef_pose_absolute",
            },
        },
        "data": {
            "episode_index": [index] * n,
            "frame_index": list(range(n)),
            "timestamp": t.tolist(),
            umi.STATE: pose.tolist(),
            umi.ACTION: np.vstack((pose[1:], pose[-1])).tolist(),
            "action_is_pad": [False] * (n - 1) + [True],
            umi.GRIP: grip.tolist(),
        },
    }


def build_demo(output):
    """Reserve a fresh directory. A failed run keeps its partial files for inspection."""
    output.mkdir(parents=True, exist_ok=False)
    raw = output / "synthetic-input"
    raw.mkdir()
    for i in range(13):
        save(raw / f"sample-{i:02d}.json", episode(i, spike=i == 12))

    print("Converting synthetic trajectories and checking the saved Parquet files…")
    batch = pipeline.run([("umi", raw)], output)
    if batch["errors"]:
        raise RuntimeError(batch["errors"])
    statuses = [row["status"] for row in batch["rows"]]
    if statuses.count("pass") != 12 or statuses.count("review") != 1:
        raise RuntimeError(f"Unexpected QA outcome {statuses}")

    print("Measuring movement offline with visual inference disabled…")
    labels = annotate(output, Settings(mode="off", tracker="opencv"))
    if labels["errors"]:
        raise RuntimeError(labels["errors"])
    print("Verifying labels and comparing sampling recipes…")
    result = analysis.build(output)
    if result["proxy"]["status"] != "ok":
        raise RuntimeError(result["proxy"]["reason"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("demo-output"),
        help="New directory to create",
    )
    options = parser.parse_args()
    root = options.output.expanduser().absolute()
    try:
        build_demo(root)
    except FileExistsError as exc:
        parser.error(
            f"Path already exists ({exc.filename}). Choose a new --output path."
        )
    print("Synthetic example only. One injected jump was quarantined.")
    for page in ("index.html", "annotations/index.html", "analysis/index.html"):
        print((root / page).as_uri())


if __name__ == "__main__":
    main()

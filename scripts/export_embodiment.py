"""Project a verified Humanola RGB run for the bilingual project page.

From the repository root, after scripts.run_rgb_robot --work rgb-work:

    PYTHONPATH=third_party/ego2robot_blog .venv-e2r/bin/python \
        -m scripts.export_embodiment rgb-run rgb-work/hands.npz sample.js --errors-only

Use --errors-only for the video player. The optional offline diagram is lossy. It contains only integer screen coordinates
and scalar tracking diagnostics. It contains no frames, robot mesh, 3D poses,
joint angles, depth, instruction text or file paths.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def check(ok, message):
    if not ok:
        raise ValueError(message)


def verify_digest(path, expected):
    with path.open("rb") as stream:
        check(
            hashlib.file_digest(stream, "sha256").hexdigest() == expected,
            f"Input digest mismatch for {path.name}",
        )


def screen(points):
    """Preserve side-to-side distances with one scale for the whole sequence."""
    check(np.isfinite(points).all(), "Non-finite screen points")
    flat = points.reshape(-1, 2)
    extent = np.ptp(flat, axis=0)
    check(np.all(extent > 0), "Degenerate projection")
    origin = flat.min(axis=0) + extent / 2
    return np.rint((points - origin) * min([140, 78] / extent) + [80, 46]).astype(int)


def hand_diagram(uv):
    """Wrist, thumb, and two combined finger rays for the 2D diagram only."""
    check(uv.shape == (250, 2, 21, 2), "Expected 21 landmarks on both hands")
    return screen(
        np.concatenate(
            [
                uv[:, :, [0, 2, 3, 4]],
                0.7 * uv[:, :, 5:9] + 0.3 * uv[:, :, 9:13],
                0.5 * (uv[:, :, 13:17] + uv[:, :, 17:21]),
            ],
            axis=2,
        )
    )


def robot_diagram(signals):
    """Replay saved MuJoCo states and verify the end sites before projection."""
    from pyramid.e2r_worker import PlaybackTwin, mujoco

    twin = PlaybackTwin()
    model, data = twin.model, twin.data
    sides = ("left", "right")
    n = len(signals["source_frame_indices"])
    q = np.full((n, model.nq), np.nan)
    links, sites = [], []
    try:
        for side, i in zip(sides, (1, 0)):
            # The upstream model orders robot0 (right) before robot1 (left).
            prefix = f"robot{i}_"
            mount = signals["base_pos_" + side]
            check(np.allclose(mount, mount[0]), "Moving mount")
            model.body_pos[model.body(prefix + "mount").id] = mount[0]
            q[:, getattr(twin, f"_arm_joint_ids_{i}")] = signals[
                "actual_joints_" + side
            ]
            q[:, getattr(twin, f"_gripper_joint_ids_{i}")] = signals[
                "actual_gripper_" + side
            ]
            sites.append(getattr(twin, f"_eef_site_{i}"))
            names = (
                "link0",
                "link1",
                "link3",
                "link4",
                "link5",
                "link7",
                "hand",
                "left_finger",
                "right_finger",
            )
            links.append([model.body(prefix + name).id for name in names])
        check(np.isfinite(q).all(), "Incomplete configurations")
        xyz = np.empty((n, 2, 10, 3))
        for i, row in enumerate(q):
            data.qpos[:] = row
            mujoco.mj_forward(model, data)
            xyz[i, :, :9] = data.xpos[np.asarray(links)]
            xyz[i, :, 9] = data.site_xpos[sites]
        for j, side in enumerate(sides):
            check(
                np.allclose(
                    xyz[:, j, 9], signals["actual_pos_" + side], atol=1e-6, rtol=0
                ),
                "End-effector replay mismatch",
            )
    finally:
        twin.close()
    # Orthographic view down from behind both bases, independent of RGB camera.
    angle = np.deg2rad(42)
    return screen(xyz @ [[0, -np.sin(angle)], [-1, 0], [0, -np.cos(angle)]])


def tracking(signals, rows):
    check(
        len(rows) == 250
        and np.array_equal(signals["source_frame_indices"], np.arange(250)),
        "Incomplete source mapping",
    )
    check(
        all(
            row["source_frame"] == i and row["strict_state"] is True
            for i, row in enumerate(rows)
        ),
        "Incomplete simulation checks",
    )
    result = []
    for side in ("left", "right"):
        delta = signals["actual_pos_" + side] - signals["action_pos_" + side]
        error = np.linalg.norm(delta, axis=-1) * 1000
        recorded = [row[side]["position_error_mm"] for row in rows]
        check(
            np.allclose(error, recorded, rtol=0, atol=1e-5),
            "Inconsistent tracking errors",
        )
        result.append(error)
    return np.stack(result, axis=1)


def project(run, hands):
    report = json.loads((run / "verification.json").read_bytes())
    check(
        report["source"] == "RGB only"
        and report["trainable"] is False
        and report["calibrated"] is False
        and report["verified_target_pose"] is True
        and report["reconstruction"]["name"] == "humanola"
        and report["source_gaps"] == 0,
        "Expected an isolated Humanola RGB replay",
    )
    training = run / "training_data_Panda_bimanual.npz"
    quality = run / "quality.json"
    verify_digest(training, report["renderer"]["training_sha256"])
    verify_digest(quality, report["quality_sha256"])
    verify_digest(hands, report["reconstruction"]["hands_sha256"])
    verify_digest(
        run / "video_overlay_Panda_bimanual.mp4", report["renderer"]["overlay_sha256"]
    )
    with np.load(hands, allow_pickle=False) as raw:
        meta = json.loads(str(raw["metadata"]))
        check(
            meta["video_sha256"] == report["origin_sha256"]
            and meta["fps"] == 30
            and meta["side_order"] == ["left", "right"]
            and raw["valid"].all(),
            "Unmatched RGB detections",
        )
        palm = hand_diagram(raw["uv"])
    audit = json.loads(quality.read_bytes())
    with np.load(training, allow_pickle=False) as signals:
        errors = tracking(signals, audit["frames"])
        arms = robot_diagram(signals)
    preview = report["preview_warning"]
    worst = errors.max(axis=1)
    check(
        preview["limit_mm"] == 10
        and np.flatnonzero(worst > 10).tolist() == preview["frames"]
        and np.isclose(np.percentile(worst, 95), preview["p95_mm"]),
        "Mismatched preview diagnostics",
    )
    check(
        audit["limits"]["position_mm"] == 50
        and audit["summary"]["strict_actions"] == 249,
        "Unexpected simulation profile",
    )
    return {
        "fps": 30,
        "p95": round(float(np.percentile(worst, 95)), 2),
        "alerts": np.flatnonzero(worst > 10).tolist(),
        "frames": [
            [*e.tolist(), *p.reshape(-1).tolist(), *r.reshape(-1).tolist()]
            for e, p, r in zip(errors.round(2), palm, arms)
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("hands", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--errors-only",
        action="store_true",
        help="Write left/right tracking errors only, for the synchronized MP4 player",
    )
    args = parser.parse_args()
    data = project(args.run, args.hands)
    if args.errors_only:
        data["frames"] = [frame[:2] for frame in data["frames"]]
    lines = [
        json.dumps(frame, allow_nan=False, separators=(",", ":"))
        for frame in data.pop("frames")
    ]
    header = json.dumps(data, allow_nan=False)[:-1]
    with args.output.open("x", encoding="utf-8") as f:
        f.write(
            "window.EMBODIMENT = "
            + header
            + ', "frames": [\n'
            + ",\n".join(lines)
            + "\n]};\n"
        )

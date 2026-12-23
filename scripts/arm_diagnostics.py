"""Explore base placement or replay MuJoCo contact pairs from dual-arm RGB estimates.

These diagnostics never write training data or change the main renderer's search.
Run with the Ego2Robot environment from guides/arm-study.md.
"""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from scripts.run_rgb_robot import checksum


def candidate_offsets():
    """Base distance along x, drop along z and half-spacing along y, in metres."""
    for reach, drop in (
        (0.40, 0.34),
        (0.33, 0.41),
        (0.45, 0.43),
        (0.26, 0.38),
        (0.32, 0.25),
        (0.32, 0.16),
        (0.28, 0.20),
        (0.38, 0.16),
        (0.30, 0.03),
        (0.38, 0.04),
        (0.45, 0.10),
        (0.52, 0.07),
        (0.36, -0.12),
        (0.44, -0.15),
        (0.50, -0.10),
    ):
        for spacing in (0.27, 0.38, 0.44, 0.49, 0.53, 0.60):
            yield reach, drop, spacing


def measure(proc, center, offsets, ids):
    reach, drop, spacing = offsets
    proc.reset(center + [-reach, spacing, -drop], center + [-reach, -spacing, -drop])
    twin = proc.twin_robot
    values = []
    prev = None
    for k in ids:
        linked = prev is not None and k == prev + 1
        result = proc.solve(k, init=not linked)
        prev = k
        pos = 1000 * max(result[s + "_pos_err"] for s in ("left", "right"))
        angle = np.degrees(max(result[s + "_ori_err"] for s in ("left", "right")))
        values.append(
            (
                pos,
                angle,
                twin.detect_cross_contacts(),
                len(twin.data.contact),
                twin.raw_step or 0,
            )
        )
    mm, deg, cross, contacts, step = np.asarray(values).T
    score = mm / 50 + deg / 10 + 2 * contacts + 0.15 * step / 15
    return dict(
        offsets_m=offsets,
        score=float(score.mean() + np.percentile(score, 95) + 0.5 * score.max()),
        peak_mm=float(mm.max()),
        peak_deg=float(deg.max()),
        cross_contacts=int(cross.sum()),
        contact_frames=int((contacts > 0).sum()),
        peak_step_deg=float(step.max()),
    )


def search(proc, a):
    if not a["valid"].all():
        raise ValueError(
            "The exploratory score requires two visible hands at every frame"
        )
    center = np.median(a["pose"][:, :, :3].reshape(-1, 3), axis=0)
    n = len(a["valid"])
    sample = np.linspace(0, n - 1, min(n, 24), dtype=int)
    choices = [measure(proc, center, offset, sample) for offset in candidate_offsets()]
    choices.sort(key=lambda r: r["score"])
    finalists = [measure(proc, center, r["offsets_m"], range(n)) for r in choices[:8]]
    return dict(
        center_m=center.tolist(),
        sample=sample.tolist(),
        top_ten=choices[:10],
        full=finalists,
    )


def tracking(td):
    errors = 1000 * np.maximum(td["tracking_error_left"], td["tracking_error_right"])
    if (
        errors.shape != td["source_frame_indices"].shape
        or not np.isfinite(errors).all()
    ):
        raise ValueError("Invalid tracking error series")
    return dict(
        p95_mm=float(np.percentile(errors, 95)),
        peak_mm=float(errors.max()),
        peak_source_frame=int(td["source_frame_indices"][errors.argmax()]),
        frames_over_10mm=int((errors > 10).sum()),
    )


def inspect(proc, a, td):
    import mujoco

    if not np.array_equal(td["source_frame_indices"], a["source_frame_indices"]):
        raise ValueError("Mismatched source frames")
    proc.reset(td["base_pos_left"][0], td["base_pos_right"][0])
    twin = proc.twin_robot
    m = twin.model
    d = mujoco.MjData(m)
    counts = Counter()
    distances = {}
    for i in range(len(a["pose"])):
        for j, side in enumerate(("right", "left")):
            d.qpos[getattr(twin, f"_arm_joint_ids_{j}")] = td["actual_joints_" + side][
                i
            ]
            d.qpos[getattr(twin, f"_gripper_joint_ids_{j}")] = td[
                "actual_gripper_" + side
            ][i]
        mujoco.mj_forward(m, d)
        for c in d.contact:
            pair = tuple(
                sorted(m.body(m.geom_bodyid[g]).name for g in (c.geom1, c.geom2))
            )
            counts[pair] += 1
            distances[pair] = min(distances.get(pair, np.inf), float(c.dist))
    return dict(
        contacts=[
            dict(bodies=pair, points=n, minimum_m=distances[pair])
            for pair, n in counts.items()
        ],
        tracking=tracking(td),
        geometry_groups=Counter(m.geom_group.tolist()),
        initial_left_gripper=td["actual_gripper_left"][0].tolist(),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True, type=Path, help="RGB input.npz")
    p.add_argument("--robot", choices=("Panda", "IIWA", "UR5e"), required=True)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--search", action="store_true", help="Score 90 candidate mounts")
    mode.add_argument(
        "--inspect", type=Path, metavar="RUN", help="Renderer output directory"
    )
    args = p.parse_args()
    from scripts.e2r_rgb_render import Inpaint, arrays

    class DiagnosticTwin(Inpaint):
        def select_mounts(self, a):
            # Each diagnostic supplies its own pair before running the solver.
            pass

    with np.load(args.input, allow_pickle=False) as inputs:
        frames = len(inputs["mask"])
    a = arrays(args.input, frames)
    if not a["valid"].any(axis=0).all():
        p.error("Diagnostics require a bimanual take")
    height, width = a["mask"].shape[1:]
    proc = DiagnosticTwin(a, width, height, robot=args.robot)
    try:
        if args.search:
            report = search(proc, a)
        else:
            meta = json.loads((args.inspect / "render.json").read_bytes())
            training = args.inspect / f"training_data_{args.robot}_bimanual.npz"
            if (
                meta["robot"] != args.robot
                or meta["source_sha256"] != checksum(args.input)
                or meta["training_sha256"] != checksum(training)
            ):
                raise ValueError("Mismatched inputs, robot or stored trajectories")
            with np.load(training, allow_pickle=False) as data:
                report = inspect(proc, a, dict(data))
    finally:
        proc.twin_robot.close()
    print(
        json.dumps(dict(robot=args.robot, trainable=False, **report), allow_nan=False)
    )


if __name__ == "__main__":
    main()

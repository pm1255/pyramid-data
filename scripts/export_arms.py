"""Export one synchronized Humanola 004 replay from three audited MuJoCo runs.

See guides/arm-study.md for setup and commands. Only the montage, its poster
and scalar diagnostics are exported. No model meshes or raw trajectories.
"""

import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from scripts.run_rgb_robot import checksum, read_json, timeline
from scripts.verify_replay import COUNT, FPS, WIDTH, HEIGHT, REFERENCE_SHA256

STEM = "humanola-004-arms"
# Arm hinge count, modeled gripper joint count, maximum opening in mm.
MODELS = {"Panda": (7, 2, 80), "UR5e": (6, 8, 85), "IIWA": (7, 6, 85)}
SIDES = ("left", "right")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def checked_video(path, width, height, digest=None):
    info = timeline(path, COUNT, FPS)
    check((info["width"], info["height"]) == (width, height), "Unexpected resolution")
    check(digest is None or info["sha256"] == digest, "Video hash mismatch")
    return info["sha256"]


def diagnostics(errors):
    errors = np.asarray(errors, dtype=float)
    check(
        errors.shape == (COUNT, 2)
        and np.isfinite(errors).all()
        and (errors >= 0).all(),
        "Expected two finite distances per frame",
    )
    worst = errors.max(axis=1)
    return dict(
        p95_mm=round(float(np.percentile(worst, 95)), 6),
        peak_mm=round(float(worst.max()), 6),
        peak_frame=int(worst.argmax()),
        alerts=np.flatnonzero(worst > 10).tolist(),
        errors_mm=errors.round(6).tolist(),
    )


def one_run(name, run, source, common):
    dof, fingers, width_mm = MODELS[name]
    render = read_json(run / "render.json")
    quality = read_json(run / "quality.json")
    overlay = run / f"video_overlay_{name}_bimanual.mp4"
    packed = run / f"training_data_{name}_bimanual.npz"
    check(
        render.get("robot", "Panda") == name
        and render["simulated"]
        and render["trainable"] is False
        and render["active"] == list(SIDES)
        and render["source_sha256"] == common["source_sha256"]
        and render["background_sha256"] == common["background_sha256"]
        and render["training_sha256"] == checksum(packed)
        and render["quality"] == quality["summary"]
        and quality["limits"] == common["limits"],
        "Inconsistent render manifest",
    )
    checked_video(overlay, WIDTH, HEIGHT, render["overlay_sha256"])
    rows = quality["frames"]
    check(
        [r["source_frame"] for r in rows] == list(range(COUNT)),
        "Missing or reordered quality rows",
    )
    with np.load(packed, allow_pickle=False) as td:
        check(
            np.array_equal(td["source_frame_indices"], np.arange(COUNT)),
            "Missing or reordered source frames",
        )
        errors = []
        for i, side in enumerate(SIDES):
            pose = source["pose"][:, i]
            check(
                np.allclose(pose[:, :3], td["action_pos_" + side], atol=1e-6, rtol=0)
                and np.allclose(
                    pose[:, 3:], td["action_orixyzw_" + side], atol=1e-6, rtol=0
                )
                and np.allclose(
                    np.clip(source["grip"][:, i], 0, width_mm / 1000),
                    td["gripper_width_" + side],
                    atol=1e-6,
                    rtol=0,
                )
                and td["actual_joints_" + side].shape == (COUNT, dof)
                and td["actual_gripper_" + side].shape == (COUNT, fingers),
                "Wrong model or motion targets",
            )
            mm = 1000 * np.linalg.norm(pose[:, :3] - td["actual_pos_" + side], axis=1)
            check(
                np.allclose(
                    mm, [r[side]["position_error_mm"] for r in rows], atol=1e-5, rtol=0
                ),
                "Inconsistent tracking error",
            )
            errors.append(mm)
    result = diagnostics(np.column_stack(errors))
    peak = rows[result["peak_frame"]]
    summary = quality["summary"]
    interp = quality["interpolation"]
    check(
        interp["adjacent_pairs"] == COUNT - 1
        and interp["samples"] == 9 * (COUNT - 1)
        and interp["max_saved_fk_error_mm"] <= 0.001,
        "Incomplete replay audit",
    )
    # The position gate alone can miss a folded wrist contacting its own link.
    check(
        not any(r["contacts"] or r["self_contacts"] for r in rows)
        and not interp["pairs_with_contact"],
        "Model contacts in replay",
    )
    result.update(
        dof=dof,
        gripper_joints=fingers,
        max_opening_mm=width_mm,
        mounts_left_right_m=np.round(render["mounts_left_right"], 6).tolist(),
        strict_states=summary["strict_states"],
        strict_actions=summary["strict_actions"],
        contact_frames=summary["contact_frames"],
        self_contact_frames=summary["self_contact_frames"],
        interpolated_contact_samples=interp["cross_contact_samples"]
        + interp["self_contact_samples"],
        projection_attempts=summary["projection_attempts"],
        peak_initial_contacts=peak["initial_contacts"],
        peak_initial_step_deg=peak["initial_max_step_deg"],
        peak_final_step_deg=max(peak[s]["max_joint_step_deg"] or 0 for s in SIDES),
        overlay_sha256=render["overlay_sha256"],
        quality_sha256=checksum(run / "quality.json"),
    )
    return result, overlay


def export(work, panda, ur5e, iiwa, output):
    verification = read_json(panda / "verification.json")
    check(
        verification["origin_sha256"] == REFERENCE_SHA256["ego"]
        and verification["verified_target_pose"]
        and not verification["calibrated"]
        and verification["source"] == "RGB only"
        and verification["renderer"] == read_json(panda / "render.json")
        and verification["quality_sha256"] == checksum(panda / "quality.json"),
        "Expected the verified Humanola 004 run",
    )
    comparison = panda / "comparison.mp4"
    top = verification["timelines"][comparison.name]["sha256"]
    checked_video(comparison, 2 * WIDTH, HEIGHT, top)
    meta = dict(
        frames=COUNT,
        fps=FPS,
        layout=[["rgb", "panda"], ["ur5e", "iiwa"]],
        origin_sha256=verification["origin_sha256"],
        top_row_sha256=top,
        source_sha256=checksum(work / "input.npz"),
        background_sha256=checksum(work / "clean/clean.mp4"),
        limits=verification["limits_simulation"],
        trainable=False,
        calibrated=False,
        definition="Zero-based frames. Left and right Euclidean error from simulated tool "
        "sites to estimated RGB targets in mm. P95, peak and alerts (>10 mm) "
        "use the larger side per frame. DoF and gripper joint counts are per arm.",
        interior_samples_per_pair=9,
    )
    report = {"meta": meta}
    with np.load(work / "input.npz", allow_pickle=False) as data:
        check(
            np.array_equal(data["source_frame_indices"], np.arange(COUNT))
            and data["valid"].all()
            and data["fps"].item() == FPS,
            "Unmatched input",
        )
        source = dict(pose=data["pose"].reshape(COUNT, 2, 7), grip=data["grip"])
    clips = {}
    for name, run in zip(MODELS, (panda, ur5e, iiwa)):
        report[name.lower()], clips[name] = one_run(name, run, source, meta)

    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as tmp:
        dest = Path(tmp)
        movie = dest / (STEM + ".mp4")
        poster = dest / (STEM + ".jpg")
        ffmpeg = ["ffmpeg", "-nostdin", "-loglevel", "error", "-n"]
        subprocess.run(
            [
                *ffmpeg,
                "-i",
                comparison,
                "-i",
                clips["UR5e"],
                "-i",
                clips["IIWA"],
                "-filter_complex",
                "[1:v][2:v]hstack[b];[0:v][b]vstack[out]",
                "-map",
                "[out]",
                "-an",
                "-c:v",
                "libx264",
                "-crf",
                "20",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                movie,
            ],
            check=True,
        )
        meta["video_sha256"] = checked_video(movie, 2 * WIDTH, 2 * HEIGHT)
        subprocess.run(
            [*ffmpeg, "-i", movie, "-frames:v", "1", "-q:v", "2", poster], check=True
        )
        meta["poster_sha256"] = checksum(poster)
        (dest / (STEM + ".json")).write_text(
            json.dumps(report, separators=(",", ":"), allow_nan=False) + "\n"
        )
        for path in dest.iterdir():
            path.replace(output / path.name)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("work", "panda", "ur5e", "iiwa", "output"):
        cli.add_argument("--" + key, type=Path, required=True)
    print(export(**vars(cli.parse_args()))["meta"])

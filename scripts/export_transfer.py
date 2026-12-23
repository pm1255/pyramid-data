"""Prepare or export the three RGB-only replays in docs/media/transfer.

Use the full head-camera MP4 and its MediaPipe output for each take.
The preparation step checks decoded pixels before slicing the detections.
The export step checks rendered targets and retains failed states.
"""

import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from scripts.run_rgb_robot import checksum, read_json, timeline

# Original MP4 SHA-256, inclusive start frame, exclusive stop frame.
SAMPLES = {
    "001": (
        "a67ee40c29cbc1df9dd80ec1d2d35b4139175da17f78e2e9b8ed502ad6e52daa",
        1065,
        1185,
    ),
    "006": (
        "a4d88a2fec20aa9cc8a4a419ab647fac60692b7202416ee3a2b762931c03d1c5",
        465,
        615,
    ),
    "007": (
        "301e2a047c1f632bcbe384fbbf02dc4cf3b22ebcd87f2b8baf6bb16b19253306",
        1845,
        1965,
    ),
}
FPS = 30
FFMPEG = ["ffmpeg", "-v", "error", "-nostdin", "-n"]


def check(ok, message):
    if not ok:
        raise ValueError(message)


def pixels(path, start, n):
    return subprocess.check_output(
        [
            *FFMPEG,
            "-ss",
            str(start / FPS),
            "-i",
            path,
            "-an",
            "-frames:v",
            str(n),
            "-f",
            "hash",
            "-hash",
            "sha256",
            "-",
        ]
    )


def prepare(root, sample):
    digest, start, stop = SAMPLES[sample]
    prepare_clip(root / (sample + ".mp4"), root / (sample + ".npz"),
                 root / sample, start, stop, expected=digest)


def prepare_clip(source, detections, run, start, stop, *, expected=None):
    """Slice a contiguous 30 Hz clip and matched hand detections, with exclusive stop."""
    check(0 <= start and start + 2 <= stop, "Expected at least two frames")
    n = stop - start
    digest = checksum(source)
    check(expected is None or digest == expected, "Wrong source video")
    with np.load(detections, allow_pickle=False) as data:
        meta = json.loads(str(data["metadata"]))
        check(
            meta["video_sha256"] == digest
            and meta["fps"] == FPS
            and meta["source"] == "RGB only",
            "Unmatched hand tracks",
        )
        check(stop <= meta["frames"], "Excerpt exceeds source length")
        tracks = {
            key: data[key][start:stop]
            for key in ("uv", "local", "valid", "handedness_score")
        }
        for key, dims in (("uv", (21, 2)), ("local", (21, 3)), ("handedness_score", ())):
            check(tracks[key].shape == (n, 2, *dims) and np.isfinite(tracks[key]).all(),
                  f"Invalid hand data in {key}")
        check(
            tracks["valid"].shape == (n, 2) and tracks["valid"].all(),
            "Incomplete hands",
        )
    run.mkdir(parents=True, exist_ok=False)
    target = run / "rgb.mp4"
    subprocess.run(
        [
            *FFMPEG,
            "-ss",
            str(start / FPS),
            "-i",
            source,
            "-an",
            "-frames:v",
            str(n),
            "-c:v",
            "libx264",
            "-qp",
            "0",
            "-preset",
            "ultrafast",
            target,
        ],
        check=True,
    )
    timeline(target, n, FPS)
    check(pixels(source, start, n) == pixels(target, 0, n), "Source offset mismatch")
    meta.update(
        original_video_sha256=digest,
        start_frame=start,
        video_sha256=checksum(target),
        frames=n,
        left=n,
        right=n,
        both=n,
        identity_corrections=int((tracks["handedness_score"] * [-1, 1] < 0).sum()),
    )
    np.savez_compressed(
        run / "hands.npz",
        **tracks,
        metadata=json.dumps(meta),
        fps=FPS,
        timestamps=np.arange(n) / FPS,
    )


def summarize(run, sample):
    digest, start, stop = SAMPLES[sample]
    n = stop - start
    folder = run / "Panda"
    render = read_json(folder / "render.json")
    quality = read_json(folder / "quality.json")
    interpolation = quality["interpolation"]
    overlay = folder / "video_overlay_Panda_bimanual.mp4"
    training = folder / "training_data_Panda_bimanual.npz"
    movie = run / "rgb.mp4"
    with np.load(run / "hands.npz", allow_pickle=False) as tracks:
        meta = json.loads(str(tracks["metadata"]))
        check(
            meta["original_video_sha256"] == digest
            and meta["start_frame"] == start
            and meta["video_sha256"] == checksum(movie)
            and tracks["valid"].all(),
            "Unmatched excerpt",
        )
    plate = read_json(run / "clean/summary.json")
    check(
        plate["source_sha256"] == meta["video_sha256"]
        and plate["hands_sha256"] == checksum(run / "hands.npz")
        and render["background_sha256"] == checksum(run / "clean/clean.mp4")
        and render["source_sha256"] == checksum(run / "input.npz")
        and render["training_sha256"] == checksum(training)
        and render["overlay_sha256"] == checksum(overlay)
        and render["robot"] == "Panda"
        and render["simulated"]
        and not render["trainable"]
        and render["quality"] == quality["summary"],
        "Inconsistent run manifest",
    )
    rows = quality["frames"]
    check(
        [r["source_frame"] for r in rows] == list(range(n))
        and interpolation["samples"] == 9 * (n - 1),
        "Missing simulation checks",
    )
    with (
        np.load(training, allow_pickle=False) as td,
        np.load(run / "input.npz", allow_pickle=False) as inputs,
    ):
        check(
            np.array_equal(td["source_frame_indices"], np.arange(n))
            and np.array_equal(inputs["source_frame_indices"], np.arange(n)),
            "Frame mismatch",
        )
        side_mm = []
        for j, side in enumerate(("left", "right")):
            pose = inputs["pose"].reshape(n, 2, 7)[:, j]
            check(
                np.allclose(pose[:, :3], td["action_pos_" + side], atol=1e-6, rtol=0)
                and np.allclose(
                    pose[:, 3:], td["action_orixyzw_" + side], atol=1e-6, rtol=0
                ),
                "Pose targets changed",
            )
            mm = np.linalg.norm(pose[:, :3] - td["actual_pos_" + side], axis=1) * 1000
            check(
                np.allclose(
                    mm, [r[side]["position_error_mm"] for r in rows], atol=1e-5, rtol=0
                ),
                "Tracking discrepancy",
            )
            side_mm.append(mm)
    errors = np.column_stack(side_mm)
    worst = errors.max(axis=1)
    peak = int(worst.argmax())
    return dict(
        start=start,
        stop=stop,
        frames=n,
        fps=FPS,
        robot="Panda",
        trainable=False,
        source_sha256=digest,
        overlay_sha256=render["overlay_sha256"],
        shirt_refinement=plate.get("shirt_refinement", True),
        strict_states=sum(r["strict_state"] for r in rows),
        strict_actions=sum(r["strict_action_to_next"] for r in rows),
        failed_frames=[i for i, r in enumerate(rows) if not r["strict_state"]],
        position_failures=quality["summary"]["large_position_frames"],
        orientation_failures=quality["summary"]["large_angle_frames"],
        contact_frames=quality["summary"]["contact_frames"],
        interior_samples=interpolation["samples"],
        cross_contact_samples=interpolation["cross_contact_samples"],
        contact_intervals=[
            [r["start"], r["end"]] for r in interpolation["flagged_pairs"]
        ],
        p95_mm=round(float(np.percentile(worst, 95)), 6),
        peak_mm=round(float(worst[peak]), 6),
        peak_frame=peak,
        peak_initial_step_deg=rows[peak]["initial_max_step_deg"],
        peak_final_step_deg=max(
            rows[peak][s]["max_joint_step_deg"] or 0 for s in ("left", "right")
        ),
        errors_mm=errors.round(5).tolist(),
    )


def export(root, output):
    output.mkdir(parents=True, exist_ok=True)
    report = {}
    with TemporaryDirectory(dir=output) as tmp:
        dest = Path(tmp)
        for sample in SAMPLES:
            run = root / sample
            info = summarize(run, sample)
            movie = dest / (sample + ".mp4")
            poster = dest / (sample + ".jpg")
            overlay = run / "Panda/video_overlay_Panda_bimanual.mp4"
            for path in (run / "rgb.mp4", overlay):
                timeline(path, info["frames"], FPS)
            subprocess.run(
                [
                    *FFMPEG,
                    "-i",
                    run / "rgb.mp4",
                    "-i",
                    overlay,
                    "-filter_complex",
                    "[0:v]scale=768:480,setsar=1[a];[a][1:v]hstack[out]",
                    "-map",
                    "[out]",
                    "-an",
                    "-c:v",
                    "libx264",
                    "-crf",
                    "23",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    movie,
                ],
                check=True,
            )
            subprocess.run(
                [*FFMPEG, "-i", movie, "-frames:v", "1", "-q:v", "3", poster],
                check=True,
            )
            info["video_sha256"] = timeline(movie, info["frames"], FPS)["sha256"]
            info["poster_sha256"] = checksum(poster)
            report[sample] = info
        (dest / "metrics.json").write_text(
            json.dumps(report, allow_nan=False, separators=(",", ":")) + "\n"
        )
        for path in dest.iterdir():
            path.replace(output / path.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare", choices=tuple(SAMPLES))
    action.add_argument("--export", type=Path)
    args = parser.parse_args()
    if args.prepare:
        prepare(args.root, args.prepare)
    else:
        export(args.root, args.export)

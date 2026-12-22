"""Reproduce the Humanola tabletop RGB to dual Panda experiment offline.

All input paths are local. No dataset labels or published poses are used.
Run with the platform Python. The output directory must be new.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import shutil
import tempfile

import av
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
KEY = "Panda_bimanual"


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def write_json(path, data):
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )


def timeline(path, n, fps):
    with av.open(str(path)) as src:
        s = src.streams.video[0]
        if not s.average_rate or abs(float(s.average_rate) - fps) > 0.001:
            raise ValueError(f"{path}: frame rate mismatch")
        count = 0
        for i, frame in enumerate(src.decode(s)):
            if (
                frame.pts is None
                or abs(float(frame.pts * frame.time_base) - i / fps) > 0.001
            ):
                raise ValueError(f"{path}: presentation time mismatch at {i}")
            count += 1
        if count != n:
            raise ValueError(f"{path}: expected {n} frames, decoded {count}")
        return dict(
            width=s.codec_context.width,
            height=s.codec_context.height,
            fps=fps,
            frames=n,
            sha256=checksum(path),
        )


def finish(movie, job, folder):
    """Seal the pair only after decoding all streams and checking source frame identity."""
    clean = job / "clean"
    geom = read_json(job / "geometry.json")
    metrics = read_json(folder / "render.json")
    summary = read_json(clean / "summary.json")
    n, fps = geom["frames"], geom["fps"]
    overlay = folder / f"video_overlay_{KEY}.mp4"
    training = folder / f"training_data_{KEY}.npz"
    checks = [
        (movie, geom["rgb_sha256"]),
        (movie, summary["source_sha256"]),
        (job / "hands.npz", summary["hands_sha256"]),
        (job / "input.npz", metrics["source_sha256"]),
        (clean / "clean.mp4", metrics["background_sha256"]),
        (overlay, metrics["overlay_sha256"]),
        (training, metrics["training_sha256"]),
    ]
    if any(checksum(p) != sha for p, sha in checks):
        raise ValueError("Unmatched input, background or output")
    with (
        np.load(training, allow_pickle=False) as signals,
        np.load(job / "estimates.npz", allow_pickle=False) as source,
    ):
        if not np.array_equal(signals["source_frame_indices"], np.arange(n)):
            raise ValueError("Dropped or reordered source frames")
        for j, side in enumerate(["left", "right"]):
            target = source["commanded_pose"].reshape(n, 2, 7)[:, j]
            if not np.allclose(
                target[:, :3], signals["action_pos_" + side], atol=1e-6
            ) or not np.allclose(
                np.abs((target[:, 3:] * signals["action_orixyzw_" + side]).sum(axis=1)),
                1,
                atol=1e-6,
            ):
                raise ValueError("Rendered targets differ from the motion file")
    comparison = folder / "comparison.mp4"
    w, h = geom["resolution"]
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-n",
            "-i",
            movie,
            "-i",
            overlay,
            "-filter_complex",
            f"[0:v]scale={w}:{h},setsar=1[a];[a][1:v]hstack=inputs=2[out]",
            "-map",
            "[out]",
            "-an",
            "-c:v",
            "libx264",
            "-crf",
            "16",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            comparison,
        ],
        check=True,
    )
    files = {
        p.name: timeline(p, n, fps)
        for p in (movie, clean / "clean.mp4", overlay, comparison)
    }
    quality = read_json(folder / "quality.json")
    with np.load(training, allow_pickle=False) as signals:
        errors = (
            np.maximum(signals["tracking_error_left"], signals["tracking_error_right"])
            * 1000
        )
        warnings = np.flatnonzero(errors > 10).tolist()
    if (
        quality["summary"]["frames"] != n
        or quality["interpolation"]["adjacent_pairs"] != n - 1
    ):
        raise ValueError("Incomplete simulation checks")
    write_json(
        folder / "verification.json",
        dict(
            trainable=False,
            source="RGB only",
            calibrated=False,
            origin_sha256=geom["rgb_sha256"],
            timelines=files,
            geometry=geom,
            reconstruction=summary,
            renderer=metrics,
            quality=quality["summary"],
            quality_sha256=checksum(folder / "quality.json"),
            limits_simulation=quality["limits"],
            interpolation=quality["interpolation"],
            preview_warning=dict(
                limit_mm=10,
                frames=warnings,
                max_mm=float(errors.max()),
                p95_mm=float(np.percentile(errors, 95)),
            ),
            verified_target_pose=True,
            source_gaps=0,
            limits=[
                "estimated camera and background",
                "no object physics or scene collision validation",
            ],
        ),
    )
    write_json(
        folder / "rgb_source.json",
        dict(rgb_sha256=geom["rgb_sha256"], overlay_sha256=metrics["overlay_sha256"]),
    )
    return metrics["validation"]


def run(movie, output, cache=False, work=None):
    movie, output = movie.resolve(strict=True), output.absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    if movie.suffix.lower() != ".mp4":
        raise ValueError("Pass a local MP4")
    output.parent.mkdir(parents=True, exist_ok=True)
    if work is not None:
        work = work.absolute()
        work.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp)
        job = work or stage
        env = dict(
            os.environ,
            HF_HUB_OFFLINE="1",
            PYTHONDONTWRITEBYTECODE="1",
            PYTHONPATH=os.pathsep.join(
                map(str, [ROOT, ROOT / "third_party/ego2robot_blog"])
            ),
            TMPDIR=str(stage),
            MPLCONFIGDIR=str(stage / "mpl"),
        )

        def execute(venv, name, *argv):
            subprocess.run(
                [
                    ROOT / venv / "bin/python",
                    "-B",
                    "-m",
                    "scripts.e2r_rgb_" + name,
                    *argv,
                ],
                cwd=ROOT,
                env=env,
                check=True,
            )

        hands = job / "hands.npz"
        clean = job / "clean"
        digest = checksum(movie)
        if cache:
            saved = ROOT / "evidence/rgb-inference/humanola/hands.npz"
            with np.load(saved, allow_pickle=False) as data:
                if json.loads(str(data["metadata"]))["video_sha256"] != digest:
                    raise ValueError("RGB cache does not match this video")
            shutil.copyfile(saved, hands)
        else:
            execute(
                ".venv-hands",
                "hands",
                "--input",
                movie,
                "--output",
                hands,
                "--model",
                ROOT / ".models/hand_landmarker.task",
            )
        with np.load(hands, allow_pickle=False) as data:
            hand_meta = json.loads(str(data["metadata"]))
            if hand_meta["video_sha256"] != digest or not data["valid"].all():
                raise ValueError(
                    "Missing or mismatched hands. No robot output generated."
                )
            w, h = hand_meta["size"]
            if w * 5 != h * 8:
                raise ValueError("Humanola tabletop profile requires 16:10 input")
        execute(
            ".venv" if cache else ".venv-vision",
            "clean",
            "--profile",
            "humanola",
            "--movie",
            movie,
            "--hands",
            hands,
            "--output",
            clean,
            *(["--cache"] if cache else []),
        )
        execute(
            ".venv-e2r", "actions", "--hands", hands, "--clean", clean, "--output", job
        )
        folder = stage / "result"
        execute(
            ".venv-e2r",
            "render",
            "--input",
            job / "input.npz",
            "--background",
            clean / "clean.mp4",
            "--output",
            folder,
            "--supersample",
        )
        info = finish(movie, job, folder)
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        folder.rename(output)
        return info


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--movie", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument(
        "--cache",
        action="store_true",
        help="Reuse SHA-checked RGB detections for this sample",
    )
    cli.add_argument(
        "--work", type=Path, help="New directory in which to keep intermediate files"
    )
    print(run(**vars(cli.parse_args())))

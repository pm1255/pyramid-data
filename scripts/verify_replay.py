"""Verify the published Humanola episode 004 comparison entirely offline.

    python -m scripts.verify_replay
    python -m scripts.verify_replay --ego camera.mp4 --robot overlay.mp4

The released comparison must match the recorded SHA-256 exactly. With both
reference clips supplied, compare the left and right halves independently on
every frame. Each half must have a mean absolute RGB error of at most 3 on
the 0–255 scale. This allows for lossy H.264 encoding. The reference digests
indicate whether these are the exact files from the published run.
"""

import argparse
from contextlib import ExitStack
from fractions import Fraction
import hashlib
import json
from pathlib import Path

import av
import numpy as np

CLIP = Path(__file__).resolve().parents[1] / "docs/media/humanola-004-comparison.mp4"
SHA256 = "f6f9be05294d044f1e1c00d6ead9facc92f37c666afa58202bd172b324512b5d"
REFERENCE_SHA256 = {
    "ego": "cfe572a7f9ad55b08f734b5a0f7dda585857ed01ca7d72f6efbc60cc593ed095",
    "robot": "8a46e0fb728898b29ee72538b092b1a5667b18c4443320d576842f9486f5d1f4",
}
FPS, COUNT, WIDTH, HEIGHT = 30, 250, 768, 480
MAX_FRAME_MAE = 3.0


def decoded(movie, size):
    if len(movie.streams) != 1 or len(movie.streams.video) != 1:
        raise ValueError("Expected one video track and no audio or other tracks")
    stream = movie.streams.video[0]
    codec = stream.codec_context
    if (codec.width, codec.height) != size or stream.average_rate != FPS:
        raise ValueError("Unexpected dimensions or frame rate")
    if stream.duration is None or stream.duration * stream.time_base != Fraction(
        COUNT, FPS
    ):
        raise ValueError("Unexpected track duration")
    n = 0
    for frame in movie.decode(stream):
        if frame.pts is None or frame.pts * frame.time_base != Fraction(n, FPS):
            raise ValueError(f"Unexpected timestamp at frame {n}")
        if (frame.width, frame.height) != size:
            raise ValueError(f"Dimensions changed at frame {n}")
        n += 1
        yield frame
    if n != COUNT:
        raise ValueError(f"Expected {COUNT} frames, decoded {n}")


def frame_errors(frame, ego, robot, index):
    errors = []
    for name, half, reference in (
        ("left", frame[:, :WIDTH], ego),
        ("right", frame[:, WIDTH:], robot),
    ):
        delta = np.subtract(half, reference, dtype=np.int16)
        mae = float(np.abs(delta).mean())
        if not mae <= MAX_FRAME_MAE:
            raise ValueError(f"{name} frame {index} RGB error {mae:.3f} exceeds limit")
        errors.append(mae)
    return errors


def verify(path=CLIP, *, ego=None, robot=None):
    if (ego is None) != (robot is None):
        raise ValueError("Supply both --ego and --robot, or neither")
    result = dict(frames=COUNT, fps=FPS, size=[2 * WIDTH, HEIGHT], audio=False)

    with ExitStack() as stack:

        def video(file, name, size):
            stream = stack.enter_context(Path(file).open("rb"))
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if name == "comparison":
                if digest != SHA256:
                    raise ValueError("Published comparison SHA-256 mismatch")
                result["sha256"] = digest
            else:
                result[name + "_exact_bytes"] = digest == REFERENCE_SHA256[name]
            stream.seek(0)
            return decoded(stack.enter_context(av.open(stream)), size)

        movie = video(path, "comparison", (2 * WIDTH, HEIGHT))
        if ego is None:
            for _ in movie:
                pass
            return result

        camera = video(ego, "ego", (1920, 1200))
        overlay = video(robot, "robot", (WIDTH, HEIGHT))
        errors = []
        for i, (pair, left, right) in enumerate(
            zip(movie, camera, overlay, strict=True)
        ):
            # Match the bicubic scale before hstack in scripts/run_rgb_robot.py.
            left = left.reformat(width=WIDTH, height=HEIGHT, interpolation="BICUBIC")
            errors.append(
                frame_errors(
                    pair.to_ndarray(format="rgb24"),
                    left.to_ndarray(format="rgb24"),
                    right.to_ndarray(format="rgb24"),
                    i,
                )
            )
        result["max_allowed_frame_mae"] = MAX_FRAME_MAE
        for side, values in zip(("left", "right"), np.asarray(errors).T, strict=True):
            result[side] = dict(
                mean_mae=float(values.mean()),
                peak_mae=float(values.max()),
                peak_frame=int(values.argmax()),
            )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comparison", nargs="?", type=Path, default=CLIP)
    parser.add_argument("--ego", type=Path)
    parser.add_argument("--robot", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.comparison, ego=args.ego, robot=args.robot), indent=2))

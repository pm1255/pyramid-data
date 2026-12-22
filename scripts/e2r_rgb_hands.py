"""MediaPipe H.264 RGB -> per-frame left/right hand landmarks, without MANO.

Python 3.12: mediapipe==0.10.35 numpy==2.3.5 opencv-contrib-python==5.1.0.95
Pass --input path.mp4 (or a ZIP containing 0/input.mp4), --output path.npz,
and --model hand_landmarker.task. Obtain the public model at MODEL_URL below.
Inputs are unmirrored. No depth, annotations, substitution or gap filling.
"""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import zipfile

import cv2
import numpy as np

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
MODEL_SHA = "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def associate(uv, xyz, score, width, height):
    """Two-state assignment of observations, never propagating landmark coordinates.

    Each time step preserves or swaps the two detector slots (including a missing
    slot). Use the classifier's left/right probabilities plus wrist continuity.
    A missing wrist cannot contribute motion evidence to adjacent frames.
    """
    n = len(uv)
    slots = np.array([[0, 1], [1, 0]])
    observed = score != 0
    if not np.array_equal(observed, np.isfinite(uv).all(axis=(2, 3))) or not np.array_equal(
        observed, np.isfinite(xyz).all(axis=(2, 3))
    ):
        raise ValueError("Invalid landmark/status pairing")
    right = np.where(score > 0, score, 1 + score)
    right = np.where(observed, np.clip(right, 0.01, 0.99), 0.5)
    likelihood = np.stack((1 - right[:, slots[:, 0]], right[:, slots[:, 1]]), axis=-1)
    cost = -np.log(likelihood).sum(axis=2)
    back = np.zeros((n, 2), dtype=int)
    wrists = uv[:, slots, 0]
    for t in range(1, n):
        motion = np.linalg.norm(wrists[t - 1, :, None] - wrists[t, None, :], axis=-1)
        penalty = np.nansum(motion, axis=-1) / (0.025 * np.hypot(width, height))
        options = cost[t - 1, :, None] + penalty
        back[t] = options.argmin(axis=0)
        cost[t] += options.min(axis=0)
    order = np.empty(n, dtype=int)
    order[-1] = np.argmin(cost[-1])
    for t in reversed(range(n - 1)):
        order[t] = back[t + 1, order[t + 1]]
    index = (np.arange(n)[:, None], slots[order])
    valid = observed[index]
    local = xyz[index]
    local -= local[:, :, :1, :].copy()
    return dict(uv=uv[index], local=local, valid=valid, handedness_score=score[index])


def save(output, raw, video, size, fps, crop, version):
    width, height = size
    result = associate(raw["uv"], raw["xyz"], raw["score"], width, height)
    n = len(result["valid"])
    metrics = dict(
        frames=n,
        fps=fps,
        size=[width, height],
        crop=list(crop),
        left=int(result["valid"][:, 0].sum()),
        right=int(result["valid"][:, 1].sum()),
        both=int(result["valid"].all(axis=1).sum()),
        identity_corrections=int((result["handedness_score"] * [-1, 1] < 0).sum()),
    )
    metadata = dict(
        **metrics,
        video_sha256=sha(video),
        model_sha256=MODEL_SHA,
        model=MODEL_URL,
        mediapipe=version,
        source="RGB only",
        side_order=["left", "right"],
        joints="wrist, thumb, index, middle, ring, pinky (MediaPipe 21)",
        coordinates="source pixels (u right, v down); wrist-relative estimated metres, x right, y down, z away",
        score="MediaPipe handedness classifier, positive right, negative left, zero absent",
        temporal="MediaPipe VIDEO with left/right association, no gap filling",
    )
    with output.open("xb") as stream:
        np.savez_compressed(
            stream,
            **result,
            timestamps=np.arange(n) / fps,
            fps=fps,
            metadata=json.dumps(metadata, ensure_ascii=False),
        )
    print(output, json.dumps(metrics))


def detect(video, model, output, view):
    import mediapipe as mp

    if sha(model) != MODEL_SHA:
        raise ValueError(f"Model checksum mismatch. Expected {MODEL_URL}")
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    capture = cv2.VideoCapture(str(video))
    try:
        if not capture.isOpened():
            raise ValueError("Video could not be opened")
        width, height, count = (
            int(capture.get(k))
            for k in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FRAME_COUNT)
        )
        fps = capture.get(cv2.CAP_PROP_FPS)
        if count <= 0 or not 0 < fps <= 240:
            raise ValueError("Expected a nonempty constant-frame-rate clip")
        # A fixed central lower FOV gives a less downscaled detector input for
        # wide-angle headsets. Coordinates below are always in the full image.
        centered = view == "center" or (view == "auto" and width >= 1280)
        x, y, w, h = 0, 0, width, height
        if centered:
            w = h = min(width, round(height * 0.72))
            x, y = (width - w) // 2, round(height * 0.24)
        vision = mp.tasks.vision
        options = vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_path=str(model), delegate=mp.tasks.BaseOptions.Delegate.CPU
            ),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.27 if centered else 0.22,
            min_hand_presence_confidence=0.42 if centered else 0.33,
        )
        uv = np.full((count, 2, 21, 2), np.nan, dtype=np.float32)
        xyz = np.full((count, 2, 21, 3), np.nan, dtype=np.float32)
        score = np.zeros((count, 2), dtype=np.float32)
        with vision.HandLandmarker.create_from_options(options) as detector:
            for t in range(count):
                ok, frame = capture.read()
                if not ok or frame.shape[:2] != (height, width):
                    raise ValueError(f"Missing or resized video frame {t}")
                if abs(capture.get(cv2.CAP_PROP_POS_MSEC) - t * 1000 / fps) > 1:
                    raise ValueError("Input timestamps do not match the declared frame rate")
                rgb = cv2.cvtColor(frame[y : y + h, x : x + w], cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                result = detector.detect_for_video(image, round(t / fps * 1000))
                for slot, (points, world, label) in enumerate(
                    zip(
                        result.hand_landmarks,
                        result.hand_world_landmarks,
                        result.handedness,
                        strict=True,
                    )
                ):
                    if len(points) != 21 or len(world) != 21 or not label:
                        continue
                    sign = {"Left": -1, "Right": 1}[label[0].category_name]
                    uv[t, slot] = [(p.x * w + x, p.y * h + y) for p in points]
                    xyz[t, slot] = [(p.x, p.y, p.z) for p in world]
                    score[t, slot] = sign * label[0].score
        if capture.read()[0]:
            raise ValueError("Extra frames beyond the declared length")
        save(
            output,
            dict(uv=uv, xyz=xyz, score=score),
            video,
            (width, height),
            fps,
            (x, y, w, h),
            mp.__version__,
        )
    finally:
        capture.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--view", choices=("auto", "full", "center"), default="auto")
    args = parser.parse_args()
    if args.input.suffix.lower() == ".zip":
        with TemporaryDirectory(dir=args.output.parent) as tmp, zipfile.ZipFile(args.input) as z:
            video = Path(tmp) / "input.mp4"
            member = z.getinfo("0/input.mp4")
            if member.file_size > 256 * 1024**2:
                raise ValueError("Unexpectedly large demo clip")
            with z.open(member) as src, video.open("xb") as dst:
                shutil.copyfileobj(src, dst)
            detect(video, args.model, args.output, args.view)
    elif args.input.suffix.lower() == ".mp4":
        detect(args.input, args.model, args.output, args.view)
    else:
        parser.error("Only MP4 and ZIP/0/input.mp4 are supported")


if __name__ == "__main__":
    main()

"""One first-person MP4 per episode, with optional labels and timing from a JSON sidecar."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Iterable

import av
import numpy as np

from .model import Episode

_IDENTIFIER = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,119}")


def _key(relative: Path) -> str:
    if len(relative.parts) == 1 and _IDENTIFIER.fullmatch(relative.stem):
        return relative.stem
    # The path digest keeps non-ASCII names and e.g. worker_01/clip.mp4 distinct.
    return "clip_" + hashlib.sha256(relative.as_posix().encode()).hexdigest()[:20]


def _video_clock(path: Path) -> tuple[float, np.ndarray]:
    with av.open(str(path)) as container:
        if len(container.streams.video) != 1:
            raise ValueError(f"{path}: expected exactly one video stream")
        video = container.streams.video[0]
        fps = float(video.average_rate or video.guessed_rate or 0)
        times = np.fromiter(
            (
                frame.time if frame.pts is not None else np.nan
                for frame in container.decode(video=0)
            ),
            dtype=np.float64,
        )
    if not len(times):
        raise ValueError(f"{path}: no decodable frames")
    return fps, times


def _episode(path: Path, relative: Path) -> Episode:
    sidecar = path.with_suffix(".json")
    info = json.loads(sidecar.read_text(encoding="utf-8")) if sidecar.is_file() else {}
    if not isinstance(info, dict):
        raise ValueError(f"{sidecar}: expected a JSON object")
    dataset = info.get("dataset", "local_ego")
    key = info.get("key", _key(relative))
    for identifier in (dataset, key):
        if not isinstance(identifier, str) or not _IDENTIFIER.fullmatch(identifier):
            raise ValueError(f"{path}: unsafe dataset or episode identifier {identifier!r}")
    task = info.get("task", info.get("text", ""))
    if not isinstance(task, str):
        raise ValueError(f"{path}: task must be text")

    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if "sha256" in info and info["sha256"] != digest:
        raise ValueError(f"{path}: SHA-256 mismatch")
    measured, pts = _video_clock(path)
    fps = float(info.get("fps", measured))
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError(f"{path}: invalid fps")
    if "length" in info and info["length"] != len(pts):
        raise ValueError(f"{path}: declared length differs from decoded frame count")

    # Preserve presentation order and true intervals, including variable frame rates.
    supplied = "timestamps" in info
    seconds = np.asarray(info["timestamps"], dtype=np.float64) if supplied else pts
    if seconds.shape != pts.shape or not np.all(np.isfinite(seconds)):
        raise ValueError(f"{path}: expected one finite timestamp in seconds per decoded frame")
    mount = info.get("camera_mount", "unspecified")
    camera = "cam_aux_0" if mount == "chest" else "cam_head_0"
    meta = {
        "source": info.get("source", "local"),
        "source_video": info.get("source_video", relative.as_posix()),
        "url": info.get("url"),
        "license": info.get("license"),
        "sha256": digest,
        "camera_mount": mount,
        "video_fps": measured,
        "timestamp_source": "sidecar_seconds" if supplied else "mp4_pts",
        "time_origin_seconds": float(seconds[0]),
        "action_space": None,
        "robot_type": "human_ego",
    }
    for name in ("source_episode", "revision", "source_has_action", "source_index_sha256"):
        if name in info:
            meta[name] = info[name]
    json.dumps(meta, allow_nan=False)
    return Episode(
        kind="ego",
        dataset=dataset,
        key=key,
        fps=fps,
        timestamps=seconds - seconds[0],
        task=task.strip(),
        signals={},
        videos={camera: path},
        meta=meta,
    )


def load(path: Path) -> Iterable[Episode]:
    """Read a single clip or all MP4s under a root. Never infer robot state or action."""
    path = Path(path)
    root = path if path.is_dir() else path.parent
    files = sorted(
        file
        for file in (path.rglob("*") if path.is_dir() else [path])
        if file.is_file() and file.suffix.lower() == ".mp4"
    )
    if not files:
        raise FileNotFoundError(f"{path}: no MP4 input found")
    seen = set()
    for file in files:
        ep = _episode(file, file.relative_to(root))
        pair = (ep.dataset, ep.key)
        if pair in seen:
            raise ValueError(f"{file}: duplicate dataset/episode identifier {pair}")
        seen.add(pair)
        yield ep

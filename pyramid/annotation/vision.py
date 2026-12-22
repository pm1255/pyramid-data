"""Visual boundary proposals, time-domain fusion, and observed subgoal images.

No semantic or success label is implied by either a peak or an endpoint image.
"""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import json
import os
import re
import shutil
import subprocess

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks


ABD_SHA256 = "b9e3a2e22e99ad51362ad7290042a29a43d74a221753446a1f8bb0c4dfc95b8e"
MIN_INTERVAL_S = 0.40
MAX_INTERVAL_S = 5.0


def _clock(timestamps):
    t = np.asarray(timestamps, dtype=float)
    if t.ndim != 1 or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError("需要严格递增且有限的秒时间戳")
    return t


def _rgb(frame):
    if (
        not isinstance(frame, np.ndarray)
        or frame.dtype != np.uint8
        or frame.ndim != 3
        or frame.shape[-1] != 3
        or not all(frame.shape)
    ):
        raise ValueError("视频帧应为非空 RGB uint8 数组")
    return frame


def _pair(before, after, dt):
    """Moving-region speed and direction after robust camera translation removal."""
    a, b = (cv2.cvtColor(im, cv2.COLOR_RGB2GRAY) for im in (before, after))
    delta = cv2.absdiff(before, after)
    # A scene discontinuity can have little trackable optical flow.
    color_change = float(delta.mean()) / 255.0
    if delta.max() < 4:
        return 0.0, 0.0, 0.0, color_change
    flow = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 3, 13, 3, 5, 1.1, 0)
    vectors = flow[::2, ::2].reshape(-1, 2)
    # A median of near-zero corresponds to a fixed camera. For ego footage,
    # damp coherent translation while retaining some whole-frame movement.
    vectors = vectors - 0.9 * np.median(vectors, axis=0)
    speed = np.linalg.norm(vectors, axis=1)
    k = max(1, len(speed) // 15)
    moving = np.argpartition(speed, -k)[-k:]
    scale = max(a.shape) * dt
    vx, vy = vectors[moving].mean(axis=0) / scale
    motion = float(speed[moving].mean()) / scale
    return motion, float(vx), float(vy), color_change


def visual_events(frames, timestamps, *, camera="main"):
    """Local optical-flow and appearance-change heuristic, independent of VAGA-ABD."""
    t = _clock(timestamps)
    if len(frames) != len(t):
        raise ValueError("帧数与时间戳长度不一致")
    if not len(t):
        return []
    h, w = _rgb(frames[0]).shape[:2]
    ratio = min(1.0, 144.0 / max(h, w))
    size = (max(8, round(w * ratio)), max(8, round(h * ratio)))
    features = []
    previous = None
    for i, frame in enumerate(frames):
        if _rgb(frame).shape[:2] != (h, w):
            raise ValueError("同一视角分辨率改变")
        thumbnail = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        if previous is not None:
            features.append(_pair(previous, thumbnail, t[i] - t[i - 1]))
        previous = thumbnail
    if len(t) < 3:
        return []
    features = np.asarray(features)
    midpoint = (t[:-1] + t[1:]) / 2
    # Compare adjacent 200 ms neighborhoods instead of fixed frame counts.
    window = max(0.2, 1.5 * np.median(np.diff(t)))
    lo = np.searchsorted(midpoint, t - window)
    hi = np.searchsorted(midpoint, t + window, side="right")
    scores = np.zeros(len(t))
    reasons = [""] * len(t)
    for i in range(1, len(t) - 1):
        if lo[i] >= i or hi[i] <= i:
            continue
        left = np.median(features[lo[i] : i, :3], axis=0)
        right = np.median(features[i : hi[i], :3], axis=0)
        high = max(left[0], right[0])
        strength = min(1.0, high / 0.07)
        speed = abs(left[0] - right[0]) / (high + 0.02)
        turn = np.linalg.norm(left[1:] - right[1:]) / (left[0] + right[0] + 0.04)
        scores[i] = max(speed, turn) * strength
        reasons[i] = (
            "局部运动方向变化"
            if turn > speed
            else "局部运动加速"
            if right[0] > left[0]
            else "局部运动减速"
        )
    # Dampen alternating duplicate/novel frames in compressed head-camera video.
    scores = gaussian_filter1d(scores, min(8.0, 0.045 / np.median(np.diff(t))), mode="constant")
    peaks, _ = find_peaks(scores, height=0.36, prominence=0.16)
    candidates = {int(i): (float(min(0.98, scores[i])), reasons[i]) for i in peaks}
    change = features[:, 3]
    typical = float(np.median(change))
    # Reject uniform gradual exposure changes. Retain isolated hard cuts.
    threshold = max(0.16, typical + 5 * float(np.median(np.abs(change - typical))))
    for i in np.flatnonzero(change[:-1] >= threshold):
        if change[i] < 2.0 * typical and change[i] < 0.55:
            continue
        candidates[int(i + 1)] = (float(min(0.99, 0.60 + change[i])), "画面外观突变")
    return [
        dict(frame=i, score=s, source=f"visual:{camera}", reason=r)
        for i, (s, r) in sorted(candidates.items())
    ]


def _views(videos):
    """Map the platform's camera names to the official CLI's view slots."""
    names = {k.removeprefix("observation.images."): v for k, v in sorted(videos.items())}
    main = next(
        (k for k in ("main", "cam_head_0", "cam_ext_0", "cam_aux_0", "top", "front") if k in names),
        None,
    )
    if main is None:
        main = next((k for k in names if "wrist" not in k.lower()), None)
    if main is None:
        raise ValueError("VAGA-ABD 需要主视角视频")
    views = {"--main": names[main]}
    for side in ("left", "right"):
        match = next(
            (v for k, v in names.items() if side in k.lower() and "wrist" in k.lower()),
            None,
        )
        if match is not None:
            views[f"--{side}-wrist"] = match
    return views


def _abd_results(root, clock, clip="clip"):
    result = json.loads((root / f"{clip}.json").read_bytes())
    if (
        result.get("schema_version") != "vaga_abd.v1"
        or result.get("id") != clip
        or result.get("frame_count") != len(clock)
    ):
        raise ValueError("VAGA-ABD 结果版本、片段或帧数不匹配")
    with np.load(root / f"{clip}.npz", allow_pickle=False) as arrays:
        scores = arrays["scores"]
        times = _clock(arrays["timestamps"])
    if (
        scores.shape != clock.shape
        or not np.isfinite(scores).all()
        or np.any((scores < 0) | (scores > 1))
    ):
        raise ValueError("VAGA-ABD 概率无效")
    tol = 0.5 * np.median(np.diff(clock)) if len(clock) > 1 else 1e-4
    if len(times) != len(clock) or not np.allclose(
        times - times[0], clock - clock[0], rtol=0, atol=tol
    ):
        raise ValueError("VAGA-ABD 主视角时间轴与轨迹不同步")
    indices = result["boundaries"]
    if (
        not isinstance(indices, list)
        or any(type(i) is not int or not 0 < i < len(clock) - 1 for i in indices)
        or sorted(set(indices)) != indices
    ):
        raise ValueError("VAGA-ABD 边界越界、乱序或重复")
    return [
        dict(
            frame=i,
            score=float(scores[i]),
            source="vaga_abd",
            reason="VAGA-ABD 主视角边界概率局部峰值",
        )
        for i in indices
    ]


def abd_cached(ep, cache):
    """Use previously computed single-view ABD scores bound to this exact video."""
    views = _views(ep.videos)
    if set(views) != {"--main"}:
        raise ValueError("单视角的 VAGA 缓存不能复用于多视角")
    with Path(views["--main"]).open("rb") as stream:
        key = hashlib.file_digest(stream, "sha256").hexdigest()
    root = Path(cache)
    manifest = json.loads((root / "manifest.json").read_bytes())
    if manifest["model_sha256"] != ABD_SHA256:
        raise ValueError("VAGA-ABD 缓存权重不匹配")
    for filename in (key + ".json", key + ".npz"):
        with (root / filename).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != manifest["files"][filename]:
                raise ValueError("VAGA-ABD 缓存摘要不匹配")
    meta = json.loads((root / (key + ".json")).read_bytes())
    if meta.get("view_present") != [True, False, False] or meta.get("threshold") != 0.2:
        raise ValueError("VAGA-ABD 缓存视角或阈值不匹配")
    return _abd_results(root, _clock(ep.timestamps), key)


def abd_events(ep, model_dir):
    """Run the optional official vaga-abd CLI offline, without importing Torch here."""
    t = _clock(ep.timestamps)
    if not len(t):
        raise ValueError("缺少片段时间戳")
    views = _views(ep.videos)
    model = Path(model_dir).expanduser().resolve()
    config = json.loads((model / "config.json").read_bytes())
    if config.get("architecture") != "VAGA-ABD" or not config.get("multiview"):
        raise ValueError("需要 VAGA-ABD 多视角权重")
    with (model / "model.safetensors").open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != ABD_SHA256:
            raise ValueError("VAGA-ABD 官方权重 SHA-256 校验失败")
    local = Path(__file__).resolve().parents[2] / ".venv-vision/bin/vaga-abd"
    command = os.environ.get("VAGA_ABD_EXECUTABLE") or (
        str(local) if local.is_file() else shutil.which("vaga-abd")
    )
    if not command:
        raise RuntimeError("未安装官方 vaga[abd]，请配置 VAGA_ABD_EXECUTABLE")
    with TemporaryDirectory(prefix="abd-") as tmp:
        args = [
            command,
            "--model",
            str(model),
            "--id",
            "clip",
            "--output",
            tmp,
            "--device",
            os.environ.get("VAGA_ABD_DEVICE", "cpu"),
        ]
        for flag, path in views.items():
            args.extend((flag, str(Path(path).resolve(strict=True))))
        run = subprocess.run(
            args,
            capture_output=True,
            text=True,
            timeout=1800,
            env={**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
        )
        if run.returncode:
            detail = (run.stderr or run.stdout).strip()[-500:]
            raise RuntimeError(f"VAGA-ABD 推理失败 {detail}")
        return _abd_results(Path(tmp), t)


def fuse(timestamps, events):
    """Per-source de-duplication, cross-source support, and time-domain suppression."""
    t = _clock(timestamps)
    if len(t) < 2:
        return list(range(len(t)))
    votes = []
    required = {0, len(t) - 1}
    for e in events:
        i = e["frame"]
        score = float(e["score"])
        source = e["source"]
        if (
            isinstance(i, bool)
            or not isinstance(i, (int, np.integer))
            or not 0 <= i < len(t)
            or not 0 <= score <= 1
            or not isinstance(source, str)
        ):
            raise ValueError("事件帧号、分数或来源无效")
        if i == 0 or i == len(t) - 1:
            continue
        if source == "validity":
            # A short dropout must still break the motion estimate on each side.
            required.add(int(i))
            continue
        # The official probability scale differs from local heuristic scores.
        if source == "vaga_abd":
            score = 0.45 + 0.55 * score
        if score >= 0.25:
            votes.append((int(i), score, source))
    votes.sort()
    frame_times = np.array([t[i] for i, _, _ in votes])
    ranked = []
    for i, score, source in votes:
        start, end = np.searchsorted(frame_times, [t[i] - 0.18, t[i] + 0.18])
        support = {}
        for j, other, name in votes[start:end]:
            if name != source:
                agree = other * (1.0 - abs(t[j] - t[i]) / 0.18)
                support[name] = max(support.get(name, 0.0), agree)
        confidence = score + min(0.36, 0.32 * sum(support.values()))
        if confidence >= 0.44:
            ranked.append((-confidence, i))
    # Suppress weaker neighbors, always retaining the original winning frame.
    kept = sorted(required)
    for _, i in sorted(ranked):
        if all(abs(t[i] - t[j]) >= MIN_INTERVAL_S - 1e-9 for j in kept):
            kept.append(i)
    kept.sort()
    # Time windows bound downstream context even in an unobserved/static gap.
    out = [0]
    for a, b in zip(kept, kept[1:]):
        count = min(b - a, int(np.ceil((t[b] - t[a]) / MAX_INTERVAL_S)))
        for value in np.linspace(t[a], t[b], count + 1)[1:-1]:
            j = int(np.searchsorted(t, value))
            i = min((j - 1, j), key=lambda x: abs(t[x] - value))
            if t[i] - t[out[-1]] >= MIN_INTERVAL_S and t[b] - t[i] >= MIN_INTERVAL_S:
                out.append(i)
        out.append(b)
    return out


def goal_images(videos, subtasks, output):
    """Encode observed terminal states, not predictions or proof of success."""
    if not videos:
        return []
    root = Path(output).resolve()
    n = len(next(iter(videos.values())))
    if not n or any(len(frames) != n for frames in videos.values()):
        raise ValueError("子目标图像需要同步的非空视频")
    ids = [s["id"] for s in subtasks]
    for name in [*ids, *videos]:
        if not isinstance(name, str) or not re.fullmatch(r"[\w][\w.-]{0,119}", name):
            raise ValueError("子任务或相机标识无效")
    if len(set(ids)) != len(ids):
        raise ValueError("子任务标识重复")
    items = []
    for task in subtasks:
        a, b, sid = task["start"], task["end"], task["id"]
        if type(a) is not int or type(b) is not int or not 0 <= a < b < n:
            raise ValueError("子任务区间越界或为空")
        images = {}
        for name, frames in videos.items():
            rgb = _rgb(frames[b])
            relative = Path("goals") / sid / f"{name}.jpg"
            target = root / relative
            if not target.resolve().is_relative_to(root):
                raise ValueError("子目标图像路径超出输出目录")
            target.parent.mkdir(parents=True, exist_ok=True)
            ok, jpeg = cv2.imencode(
                ".jpg",
                cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, 95],
            )
            if not ok:
                raise ValueError("子目标图像编码失败")
            target.write_bytes(jpeg.tobytes())
            images[name] = relative.as_posix()
        items.append(dict(subtask_id=sid, frame=b, images=images))
    return items

"""Validate paired Ego2Robot hand reconstructions for local replay.

The upstream HandSequence stores per-frame, camera-relative points. Recover
the shared world positions first. Then re-express both hands in one static
coordinate frame, the *initial* camera, regardless of later camera motion.
"""

from __future__ import annotations

from pathlib import Path
import hashlib
import json

import av
import numpy as np

from .e2r_import import _archive, _camera, _checked, _video
from .storage import digest

# Source index for each ViTRA output keypoint. EgoDex HandSequence is already
# reduced to MANO-21 by egodex_helpers, never the original 25-joint layout.
ORDER = {
    "vitra": tuple(range(21)),
    "egodex": (0, 17, 18, 19, 20, *range(1, 17)),
}


def _continuous(ids, n, label):
    if (
        ids is None
        or ids.dtype.kind not in "iu"
        or ids.shape != (n,)
        or not np.array_equal(ids, np.arange(n))
    ):
        raise ValueError(f"{label} 帧号需要从 0 连续递增并与视频逐帧对应")


def _hand(path, layout):
    data = _archive(path)
    points = data.get("kpts_3d")
    detected = data.get("hand_detected")
    if (
        points is None
        or points.dtype.kind not in "fiu"
        or points.ndim != 3
        or points.shape[1:] != (21, 3)
        or len(points) < 2
        or not np.isfinite(points).all()
    ):
        raise ValueError(f"{path.name} 缺少有效的 (T,21,3) 三维手部关键点")
    n = len(points)
    _continuous(data.get("frame_indices"), n, path.name)
    if (
        detected is None
        or detected.shape not in ((n,), (n, 1))
        or not np.all(detected == 1)
    ):
        raise ValueError(f"{path.name} 需要全程有效的 hand_detected 标记，不插值或补帧")
    xyz = points[:, ORDER[layout], :].astype(np.float64)
    reach = np.linalg.norm(xyz[:, [4, 8, 12]] - xyz[:, :1], axis=2)
    if np.any(reach.max(axis=1) < 0.001) or np.any(reach > 0.5):
        raise ValueError(f"{path.name} 腕到指尖尺度异常，输入必须以米为单位")
    # Fail a wholly degenerate demo here instead of letting the downstream
    # ViTRA retargeter abort a batch of otherwise valid clips. Near-closed
    # intervals may still reuse the last orientation, as in ActionProcessor.
    finger = 0.7 * xyz[:, 8] + 0.3 * xyz[:, 12]
    direction = finger - xyz[:, 4]
    width = np.linalg.norm(direction, axis=1)
    jaw = direction / (width[:, None] + 1e-8)
    forward = finger - xyz[:, 0]
    if not np.any(
        (width >= 0.01) & (np.linalg.norm(np.cross(jaw, forward), axis=1) >= 0.001)
    ):
        raise ValueError(f"{path.name} 整段缺少可确定抓取方向的手势")
    return xyz


def _extrinsics(root, n, files):
    path = _checked(root / "cam_extrinsics.npz")
    # _camera verifies the rotations, selects source frames, broadcasts single
    # fixed calibrations and reads optional intrinsics, but allows frame subsets.
    # Here the input is the whole video, so also check the raw map and inverse.
    signals = {}
    camera = _camera(root, np.arange(n), signals, files)
    if not camera["extrinsics"]:
        raise ValueError("缺少相机外参")
    r = signals["observation.cam_extrinsics.R_w2c"].reshape(n, 3, 3)
    t = signals["observation.cam_extrinsics.t_w2c"].astype(np.float64)
    if not np.isfinite(t).all():
        raise ValueError("相机外参平移包含非有限值")
    raw = _archive(path)
    size = 1 if raw["R_w2c"].shape == (3, 3) else len(raw["R_w2c"])
    if size not in (1, n):
        raise ValueError("相机外参帧数与手部序列不一致")
    if "frame_indices" in raw:
        _continuous(raw["frame_indices"], size, "相机外参")
    inv = r.transpose(0, 2, 1)
    origin = -np.einsum("tij,tj->ti", inv, t)
    if "R_c2w" in raw or "t_c2w" in raw:
        if not {"R_c2w", "t_c2w"} <= raw.keys():
            raise ValueError("反向相机外参不完整")
        rc, tc = raw["R_c2w"], raw["t_c2w"]
        if (
            rc.size != size * 9
            or tc.size != size * 3
            or not np.allclose(rc.reshape(size, 3, 3), inv, atol=1e-5, rtol=1e-5)
            or not np.allclose(tc.reshape(size, 3), origin, atol=1e-5, rtol=1e-5)
        ):
            raise ValueError("相机外参正向和反向矩阵不一致")
    return r, t, inv, origin, camera


def load(folder: Path, layout: str):
    """Return the (clip, movie, work, extra) tuple consumed by ego2robot.build."""
    if layout not in ORDER:
        raise ValueError("需要显式指定 vitra 或 egodex 手部关键点顺序")
    folder = Path(folder)
    hand_dir = folder / "hand_processor"
    if (
        any(p.is_symlink() or not p.is_dir() for p in (folder, hand_dir))
        or folder.parent.is_symlink()
    ):
        raise ValueError("需要有效的手部目录，拒绝符号链接")
    if (folder / "cam_intrinsics.json").is_symlink():
        raise ValueError("相机内参不能是符号链接")
    root = folder.resolve()
    movie = _checked(root / "video_L.mp4")
    files = {movie.name: digest(movie)}
    tracks = []
    for side in ("left", "right"):
        path = _checked(root / "hand_processor" / f"hand_data_{side}.npz")
        files[path.relative_to(root).as_posix()] = digest(path)
        tracks.append(_hand(path, layout))
    n = len(tracks[0])
    if len(tracks[1]) != n:
        raise ValueError("双手序列帧数不一致")
    try:
        times, fps, resolution = _video(movie, n)
    except av.FFmpegError as exc:
        raise ValueError("无法完整解码 video_L.mp4") from exc
    if not np.allclose(times, np.arange(n) / fps, rtol=0, atol=1e-4):
        raise ValueError("手部视频时间轴不连续或帧间隔不均匀")

    r, t, inv, origin, camera = _extrinsics(root, n, files)
    cam = np.stack(tracks, axis=1)
    world = np.einsum("tij,thkj->thki", inv, cam) + origin[:, None, None, :]
    hands = np.einsum("ij,thkj->thki", r[0], world) + t[0]
    if not np.isfinite(hands).all():
        raise ValueError("相机外参转换后出现非有限手部坐标")

    key = hashlib.sha256(
        json.dumps([layout, files], sort_keys=True).encode()
    ).hexdigest()[:20]
    anchor = np.eye(4)
    anchor[:3, :3], anchor[:3, 3] = r[0], t[0]
    provenance = dict(
        source_files=files,
        layout=layout,
        output_layout="vitra",
        hand_order=["left", "right"],
        source_keypoint_indices=list(ORDER[layout]),
        position_unit="m",
        unit_source="upstream_schema_and_scale_check",
        camera=camera,
        resolution=resolution,
        reference_frame="first_camera",
        world_to_first_camera=anchor.tolist(),
        axes=["x right", "y down", "z forward"],
        gravity_verified=False,
        note="双手共用首帧相机静态坐标系。−Y 仅作为预览上方，未标定真实重力方向。二维像素未核验。",
        timestamp_source="video_L_pts",
        license="unknown",
    )
    clip = dict(
        id=f"ego/Ego2Robot/{layout}-{key}",
        kind="ego",
        dataset="Ego2Robot",
        title=f"{root.name} · {layout}",
        instruction="",
        frames=n,
        fps=fps,
        mode="hands",
        source="review",
        tasks=[],
        motions=[],
        provenance=provenance,
        grip_unit="m",
        trainable=False,
    )
    return clip, movie, {"hands": hands}, {}

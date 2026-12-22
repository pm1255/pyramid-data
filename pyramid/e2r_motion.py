"""In-memory bridge to the authors' Ego2Robot ViTRA motion processors.

Requires third_party/ego2robot_blog on PYTHONPATH. Input samples must already
share one right-handed metric reference frame and a uniform, gap-free timeline.
No camera transforms, missing-hand imputation, robot IK or joint limits here.
"""

from __future__ import annotations

from contextlib import redirect_stdout
from functools import cache
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import warnings

import numpy as np
from scipy.spatial.transform import Rotation

_UPSTREAM = Path(__file__).resolve().parents[1] / "third_party" / "ego2robot_blog"


@cache
def _action_processor():
    from ego2robot.processors.action_processor import ActionProcessor
    from omegaconf import OmegaConf

    cfg = OmegaConf.load(_UPSTREAM / "configs" / "vitra.yaml")
    # BaseProcessor normally creates and scans an output folder at construction.
    # These two in-memory kernels need no demo files, extrinsics or image data.
    with TemporaryDirectory(prefix="e2r-motion-") as root, redirect_stdout(StringIO()):
        cfg.data_root_dir = cfg.processed_data_root_dir = root
        cfg.camera_extrinsics = str(Path(root) / "unused.json")
        proc = ActionProcessor(cfg)
    if (proc.KPT_THUMB_TIP, proc.KPT_INDEX_TIP, proc.KPT_MIDDLE_TIP) != (4, 8, 12):
        raise RuntimeError("上游 ActionProcessor 关键点顺序与 ViTRA 接口不一致")
    if proc.grasp_finger_mode != "index_middle":
        raise RuntimeError("需要上游 ViTRA 默认的 index_middle 抓取模式")
    return proc


def _numeric(x, name):
    a = np.asarray(x)
    if a.dtype.kind not in "iuf" or not np.isfinite(a).all():
        raise ValueError(f"{name} 必须是有限实数")
    return a.astype(np.float64, copy=False)


def _quats(matrices):
    """Reject invalid orientations before SciPy can project them onto SO(3)."""
    r = _numeric(matrices, "旋转矩阵")
    # Upstream divides by (jaw_width + 1e-8), with jaw_width >= 0.01 m.
    if (r.ndim != 3 or r.shape[1:] != (3, 3)
            or not np.allclose(r.transpose(0, 2, 1) @ r, np.eye(3), atol=3e-6, rtol=0)
            or not np.allclose(np.linalg.det(r), 1, atol=3e-6, rtol=0)):
        raise ValueError("末端姿态需要正交右手旋转矩阵")
    q = Rotation.from_matrix(r).as_quat()
    # A sign flip leaves the rotation unchanged but can introduce training jumps.
    flips = np.sum(q[1:] * q[:-1], axis=1) < 0
    q[1:] *= np.cumprod(np.where(flips, -1, 1))[:, None]
    return q


def smooth(pose: np.ndarray, grip: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Apply the ViTRA bimanual filters, independently per hand.

    pose is (T,14) or (T,7), xyz in metres then unit xyzw per hand. Each
    gripper column keeps its input units, including signed UMI angles in rad.
    Values are filtered without hardware limits or any angle-to-width mapping.
    """
    p = _numeric(pose, "pose")
    g = _numeric(grip, "grip")
    if p.ndim != 2 or p.shape[1] not in (7, 14) or len(p) == 0:
        raise ValueError("pose 需要非空 (T,7) 或 (T,14)")
    n, count = len(p), p.shape[1] // 7
    if g.shape != (n, count) and not (count == 1 and g.shape == (n,)):
        raise ValueError("grip 与位姿帧数或手数不一致")
    hands = p.reshape(n, count, 7)
    if not np.allclose(np.linalg.norm(hands[:, :, 3:], axis=-1), 1, atol=1e-3, rtol=0):
        raise ValueError("末端姿态需要 xyzw 单位四元数")
    # The upstream module installs global warning filters at import.
    with warnings.catch_warnings():
        from ego2robot.processors.smoothing_processor import SmoothingProcessor

    out = np.empty_like(hands)
    for hand in range(count):
        x = hands[:, hand]
        out[:, hand, :3] = SmoothingProcessor.gaussian_process_smoothing(x[:, :3])
        rotations = SmoothingProcessor.gaussian_slerp_smoothing(
            Rotation.from_quat(x[:, 3:]).as_matrix(), sigma=10.0, kernel_size=21
        )
        out[:, hand, 3:] = _quats(rotations)
    # The upstream Savitzky–Golay filter processes each column independently.
    widths = SmoothingProcessor.gaussian_process_smoothing(g.copy())
    return _numeric(out.reshape(p.shape), "smooth_pose"), _numeric(widths, "smooth_grip")


def retarget(hands: np.ndarray) -> dict[str, np.ndarray]:
    """Convert valid ViTRA (T,2,21,3) left/right world keypoints in metres.

    Uses the world-space stage of ActionProcessor directly. The original
    frame builder holds the previous orientation for near-closed or singular
    grasps, starting at identity. No fabricated pose for a wholly unusable hand.
    """
    xyz = _numeric(hands, "hands")
    if xyz.ndim != 4 or xyz.shape[1:] != (2, 21, 3) or not len(xyz):
        raise ValueError("hands 需要非空 (T,2,21,3)，左手在前")
    # Relative distances catch common mm/cm inputs without constraining the
    # world origin. Units, handedness and alignment still require provenance.
    reach = np.linalg.norm(xyz[:, :, [4, 8, 12]] - xyz[:, :, :1], axis=-1)
    if np.any(reach.max(axis=2) < 1e-3) or np.any(reach > 0.5):
        raise ValueError("腕部到指尖的尺度异常，需要以米为单位的有效手部关键点")

    proc = _action_processor()
    detected = np.ones(len(xyz), dtype=bool)
    pose = np.empty((len(xyz), 2, 7), np.float64)
    grip = np.empty((len(xyz), 2), np.float64)
    for side in (0, 1):
        center, z, width, forward = proc._extract_human_grasp_metrics(
            xyz[:, side], is_left=(side == 0), finger_mode=proc.grasp_finger_mode
        )
        # Same degeneracy criteria as the upstream frame builder.
        if not np.any((width >= .01) & (np.linalg.norm(np.cross(z, forward), axis=1) >= 1e-3)):
            raise ValueError("整段缺少可确定末端方向的手部关键点")
        matrices = proc._build_universal_gripper_frame(
            center, z, forward, detected, human_widths=width
        )
        pose[:, side, :3] = center
        pose[:, side, 3:] = _quats(matrices)
        grip[:, side] = width

    pose = pose.reshape(len(xyz), 14)
    smooth_pose, smooth_grip = smooth(pose, grip)
    return dict(pose=pose, grip=grip, smooth_pose=smooth_pose, smooth_grip=smooth_grip)

"""Lift two RGB hand tracks on an approximately horizontal work surface.

No dataset poses, metric depth maps, calibration or object tracks are read.
The scene scale is inferred from the apparent size of the detected hands.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.spatial.transform import Rotation

from pyramid.e2r_motion import retarget


def filtered(x, sigma=2.0):
    return gaussian_filter1d(x, sigma, axis=0, mode="nearest")


def estimate_roots(rays, local):
    # ray_xy * (Zwrist + local_z) = wrist_xy + local_xy
    # Centre across joints to remove the unknown 2-D intercept.
    residual = local[..., :2] - rays * local[..., 2:]
    residual -= residual.mean(axis=2, keepdims=True)
    delta = rays - rays.mean(axis=2, keepdims=True)
    denom = (delta * delta).sum(axis=(2, 3))
    if np.any(denom < 1.0e-7):
        raise ValueError("Degenerate hand projection")
    z = (residual * delta).sum(axis=(2, 3)) / denom
    if np.any(z <= 0) or not np.isfinite(z).all():
        raise ValueError("Non-positive wrist depth")
    return z


def lift(uv, local, transforms, K):
    """Use image-to-reference similarities to estimate camera roll, scale and translation."""
    if not all(np.isfinite(a).all() for a in (uv, local, transforms, K)):
        raise ValueError("Missing measurements")
    n = len(uv)
    if (
        uv.shape != (n, 2, 21, 2)
        or local.shape != (n, 2, 21, 3)
        or transforms.shape != (n, 2, 3)
    ):
        raise ValueError("Inconsistent timelines")
    if n < 2 or K.shape != (3, 3) or min(K[0, 0], K[1, 1]) <= 0:
        raise ValueError("Invalid camera")
    centre = K[:2, 2]
    f = K.diagonal()[:2]
    rays = (uv - centre) / f
    roots = estimate_roots(rays, local)
    A = np.tile(np.eye(3), (n, 1, 1))
    A[:, :2] = transforms
    if np.any(np.linalg.det(A) <= 1.0e-4):
        raise ValueError("Invalid frame registration")
    T = np.linalg.inv(A[0]) @ A
    scale = filtered(np.linalg.norm(T[:, :2, 0], axis=1), 1)
    roll = filtered(np.unwrap(np.arctan2(T[:, 1, 0], T[:, 0, 0])), 1)
    offset = filtered((T @ np.r_[centre, 1.0])[:, :2] - centre, 1)
    # In a tabletop clip the wrists occupy a thin layer above a common plane.
    # Use the whole sequence for metric scale and regularize noisy monocular z.
    base = np.median(roots / scale[:, None])
    if not 0.15 < base < 2.5:
        raise ValueError("Hand scale outside tabletop working range")
    plane = scale * (base + 0.075)
    deviation = median_filter(
        roots - base * scale[:, None], size=(7, 1), mode="nearest"
    )
    z = scale[:, None] * base + 0.35 * filtered(np.clip(deviation, -0.12, 0.12), 3)
    d = z[:, :, None, None] + filtered(local[..., 2:], 1.5)
    if d.min() <= 0:
        raise ValueError("Hand behind camera")
    cam = np.concatenate([rays * d, d], axis=-1)
    # OpenCV x right, y down, z forward -> tabletop x forward, y left, z up.
    B = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
    R = (B @ Rotation.from_euler("z", roll[:, None]).as_matrix()).transpose(0, 2, 1)
    origins = np.column_stack((offset / f * (base + 0.075), -plane)) @ B.T
    t = -np.einsum("tij,tj->ti", R, origins)
    world = np.einsum("tji,thkj->thki", R, cam - t[:, None, None, :])
    return world, R, t, plane, z, roots


def tabletop_approach(pose, minimum_down):
    """Tilt the wrist just enough for above-table approaches, keeping the grasp centre."""
    if not 0 <= minimum_down <= 75:
        raise ValueError("Invalid tabletop tilt in degrees")
    if minimum_down == 0:
        return pose.copy()
    out = pose.copy().reshape(-1, 2, 7)
    for hand in out.transpose(1, 0, 2):
        r = Rotation.from_quat(hand[:, 3:])
        direction = r.as_matrix()[:, :, 0]
        axis = np.cross(direction, [0, 0, -1])
        length = np.linalg.norm(axis, axis=1)
        if (length < 1e-6).any():
            raise ValueError("Ambiguous vertical approach")
        delta = np.maximum(
            0, np.arcsin(np.clip(direction[:, 2], -1, 1)) + np.deg2rad(minimum_down)
        )
        tilt = Rotation.from_rotvec(axis * (delta / length)[:, None])
        q = (tilt * r).as_quat()
        q[1:] *= np.cumprod(np.where((q[:-1] * q[1:]).sum(1) < 0, -1.0, 1.0))[:, None]
        hand[:, 3:] = q
    return out.reshape(pose.shape)


def separate(pose, minimum):
    """Split any XY clearance correction equally between the two tools."""
    if not 0 <= minimum <= 0.2:
        raise ValueError("Invalid minimum XY separation in metres")
    out = pose.copy().reshape(-1, 2, 7)
    diff = out[:, 0, :2] - out[:, 1, :2]
    dist = np.linalg.norm(diff, axis=1)
    if minimum > 0 and np.any(dist < 0.01):
        raise ValueError("Ambiguous tool separation")
    if minimum > 0:
        offset = 0.5 * diff * np.maximum(0.0, minimum / dist - 1.0)[:, None]
        out[:, 0, :2] += offset
        out[:, 1, :2] -= offset
    return out.reshape(pose.shape)


def run(hands, clean, output, hfov=94.0, minimum_down=0.0, separation=0.0):
    with np.load(hands, allow_pickle=False) as pack:
        m = json.loads(str(pack["metadata"]))
        valid = pack["valid"]
        fps = float(pack["fps"])
        n = len(valid)
        if (
            valid.shape != (n, 2)
            or not valid.all()
            or m["side_order"] != ["left", "right"]
        ):
            raise ValueError(
                "Dual-arm synthesis requires two detected hands on every frame"
            )
        if fps <= 0 or not np.allclose(
            pack["timestamps"], np.arange(n) / fps, atol=0.001
        ):
            raise ValueError("Nonuniform hand timeline")
        uv, local = pack["uv"], pack["local"]
    mask = np.load(clean / "mask.npy", mmap_mode="r", allow_pickle=False)
    summary = json.loads((clean / "summary.json").read_text())
    with hands.open("rb") as f:
        key = hashlib.file_digest(f, "sha256").hexdigest()
    if summary["source_sha256"] != m["video_sha256"] or summary["hands_sha256"] != key:
        raise ValueError("Different RGB sources")
    if len(mask) != n or abs(summary["fps"] - fps) > 0.001 or summary["frames"] != n:
        raise ValueError("Different source timelines")
    if not 35.0 <= hfov <= 130.0:
        raise ValueError("Invalid assumed field of view")
    _, h, w = mask.shape
    uv = uv * (np.array([w, h]) / np.array(m["size"]))
    f = 0.5 * w / np.tan(np.deg2rad(hfov / 2))
    K = np.array([[f, 0.0, w / 2], [0.0, f, h / 2], [0.0, 0.0, 1.0]])
    T = np.load(clean / "T.npy", allow_pickle=False)
    world, R, t, plane, z, roots = lift(uv, local, T, K)
    motion = retarget(world)
    pose = separate(tabletop_approach(motion["smooth_pose"], minimum_down), separation)
    change = (pose - motion["smooth_pose"]).reshape(n, 2, 7)[:, :, :3]
    output.mkdir(parents=True, exist_ok=True)
    common = dict(
        source_frame_indices=np.arange(n), valid=valid, fps=fps, K=K, R_w2c=R, t_w2c=t
    )
    np.savez_compressed(
        output / "estimates.npz",
        **common,
        **motion,
        estimated_xyz=world,
        commanded_pose=pose,
        raw_root_z=roots,
        root_z=z,
        plane_z=plane,
        rgb_sha256=m["video_sha256"],
    )
    # A 1x1 plane broadcasts to the image at render time. No measured depth.
    np.savez(
        output / "input.npz",
        **common,
        pose=pose,
        grip=motion["smooth_grip"],
        mask=mask,
        depth=plane[:, None, None],
    )
    data = dict(
        rgb_sha256=m["video_sha256"],
        frames=n,
        fps=fps,
        resolution=[w, h],
        camera="SIFT planar similarity, fronto-parallel tabletop",
        assumed_hfov_deg=hfov,
        source="RGB only",
        calibrated=False,
        minimum_down_deg=minimum_down,
        minimum_xy_separation_m=separation,
        max_tool_translation_m=float(np.linalg.norm(change, axis=2).max()),
        depth="apparent hand scale and shared plane",
        median_wrist_depth_m=np.median(z, axis=0).tolist(),
        trainable=False,
    )
    (output / "geometry.json").write_text(json.dumps(data, indent=2))
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("hands", "clean", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--hfov", type=float, default=94.0)
    p.add_argument("--minimum-down", type=float, default=0.0)
    p.add_argument("--separation", type=float, default=0.0)
    print(run(**vars(p.parse_args())))

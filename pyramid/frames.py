"""Episode reference for poses that already have a verified local tool basis."""

from dataclasses import replace

import numpy as np
from scipy.spatial.transform import Rotation

from .umi import ACTION, STATE, SYNTHETIC_HY, _mask, audit_actions


def canonical(ep):
    if ep.kind != "umi":
        return ep
    frame = dict(ep.meta.get("frame", {}))
    if frame.get("status") != "verified":
        return ep
    if frame.get("scope") != "tool_axes_only":
        raise ValueError("禁止二次坐标变换或未声明的坐标系")
    if ep.dataset not in ("HiFi-UMI-2K", "Hy-UMI", SYNTHETIC_HY):
        raise ValueError("需要注册双手共用参考系的证据")
    if ACTION in ep.signals and ep.meta.get("action_semantics") != "absolute_next_pose":
        raise ValueError("此坐标变换仅接受绝对目标")
    C = np.asarray(frame["C"])
    if (
        C.shape != (3, 3)
        or not np.allclose(C.T @ C, np.eye(3), atol=1e-7)
        or not np.isclose(np.linalg.det(C), 1)
    ):
        raise ValueError("非法坐标变换矩阵")
    s = ep.signals
    valid = np.flatnonzero(_mask(s, STATE))
    if not len(valid) or s[STATE].shape[1] != 14:
        raise ValueError("双手参考位姿缺失")
    i = int(valid[0])
    anchor = s[STATE][i, 7:]
    R = Rotation.from_quat(anchor[3:])
    p = anchor[:3]
    T = np.eye(4)
    T[:3, :3] = R.as_matrix()
    T[:3, 3] = p
    signals = dict(s)
    xyz_err = deg_err = 0.0
    for key in (STATE, ACTION):
        if key not in s:
            continue
        mask = _mask(s, key)
        if not mask.any():
            continue
        src = s[key][mask].reshape(-1, 7)
        if not np.isfinite(src).all() or np.max(abs(np.linalg.norm(src[:, 3:], axis=1) - 1)) > 1e-3:
            raise ValueError("有效帧存在非有限值或非单位四元数")
        pos = np.einsum("ij,nj->ni", R.as_matrix().T, src[:, :3] - p)
        rot = R.inv() * Rotation.from_quat(src[:, 3:])
        # Round-trip the actual serialized precision. Retain invalid sentinels.
        dst = np.column_stack([pos, rot.as_quat()]).astype("float32")
        out = np.array(s[key], copy=True, dtype="float32")
        out[mask] = dst.reshape(-1, 14)
        # Choose a continuous quaternion sign for each hand, without changing SO(3).
        for start in (3, 10):
            qs = out[mask, start : start + 4]
            flips = (qs[1:] * qs[:-1]).sum(1) < 0
            qs[1:] *= np.cumprod(np.where(flips, -1, 1))[:, None]
            out[mask, start : start + 4] = qs
        signals[key] = out
        xyz_err = max(
            xyz_err,
            float(
                np.linalg.norm(
                    np.einsum("ij,nj->ni", R.as_matrix(), dst[:, :3]) + p - src[:, :3], axis=1
                ).max()
            ),
        )
        err = (R * Rotation.from_quat(dst[:, 3:])) * Rotation.from_quat(src[:, 3:]).inv()
        deg_err = max(deg_err, float(np.rad2deg(err.magnitude().max())))
    frame.update(
        scope="episode_right_anchor",
        anchor_index=i,
        world_from_episode=T.tolist(),
        position_roundtrip_m=xyz_err,
        rotation_roundtrip_deg=deg_err,
        output_reference="首个有效帧的标准右手记录点，双手共用",
        physical_tip_aligned=ep.dataset == "HiFi-UMI-2K",
        origin_shifted=False,
        world_aligned=False,
    )
    return replace(
        ep,
        signals=signals,
        meta={
            **ep.meta,
            "frame": frame,
            "action_audit": audit_actions(signals, ep.meta["action_semantics"]),
        },
    )


def to_source(poses, frame):
    """Recover valid source XYZ and orientation (before both changes of basis)."""
    if frame.get("scope") != "episode_right_anchor":
        raise ValueError("无可逆的锚点记录")
    T = np.asarray(frame["world_from_episode"])
    C = np.asarray(frame["C"])
    if T.shape != (4, 4) or not np.isfinite(T).all() or not np.allclose(T[-1], [0, 0, 0, 1]):
        raise ValueError("参考变换需要齐次矩阵")
    for m in (C, T[:3, :3]):
        if (
            m.shape != (3, 3)
            or not np.allclose(m.T @ m, np.eye(3), atol=1e-8, rtol=0)
            or np.linalg.det(m) < 0
        ):
            raise ValueError("坐标系必须为正交右手系")
    r = Rotation.from_matrix(T[:3, :3])
    x = poses.reshape(-1, 7)
    q = (
        r * Rotation.from_quat(x[:, 3:]) * Rotation.from_matrix(np.asarray(frame["C"]).T)
    ).as_quat()
    return np.column_stack([np.einsum("ij,nj->ni", T[:3, :3], x[:, :3]) + T[:3, 3], q]).reshape(
        poses.shape
    )

"""Measured closures, image-space associations and externally supplied contacts.

A mask establishes 2D proximity only. A tactile/simulator event can establish
contact independently of vision, but does not establish a successful grasp.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter
from scipy.spatial.transform import Rotation

from ..storage import slug
from .motion import GRIP, POSE, _grip_change, _grip_scale, _read, _runs

_ANCHOR = "episode_right_anchor"
_STATE_MASKS = ("valid.state", "valid.frame", "frame_valid", "in_valid_range",
                "valid.source_state_right_left")


def finite(v, shape):
    a = np.asarray(v)
    if a.shape != shape or a.dtype.kind not in "iuf" or not np.isfinite(a).all():
        raise ValueError("标定、坐标维度或数值无效")
    return a.astype(float, copy=False)


def _pose(v):
    p = finite(v, (7,))
    if abs(np.linalg.norm(p[3:]) - 1) > 1e-3:
        raise ValueError("末端姿态需要 xyzw 单位四元数")
    return p


def _reference(meta):
    ref = meta.get("reference_frame")
    if not isinstance(ref, str) or not ref.strip():
        raise ValueError("缺少坐标参考系")
    return ref


def _camera(cal):
    """Only rectified pinhole imagery and proper SE(3) extrinsics are supported."""
    K = finite(cal.get("K"), (3, 3))
    T = finite(cal.get("camera_from_reference"), (4, 4))
    R = T[:3, :3]
    if not (np.allclose(T[3], [0, 0, 0, 1], rtol=0, atol=1e-7)
            and np.allclose(R.T @ R, np.eye(3), rtol=0, atol=1e-5)
            and np.isclose(np.linalg.det(R), 1, rtol=0, atol=1e-5)
            and np.allclose(K[2], [0, 0, 1], rtol=0, atol=1e-8)
            and np.isclose(K[1, 0], 0) and K[0, 0] > 0 and K[1, 1] > 0):
        raise ValueError("需要右手刚体矩阵与有效相机内参")
    if (cal.get("model", "pinhole") not in ("pinhole", "pinhole_undistorted")
            or any(np.any(cal.get(k, [])) for k in ("distortion", "dist_coeffs", "D"))):
        raise ValueError("投影需要无畸变针孔相机")
    return K, T


def project(pose, cal):
    """Project a tool-local tip offset. Translation and offset are in metres."""
    p = _pose(pose)
    K, T = _camera(cal)
    offset = finite(cal.get("tip_offset_m"), (3,))
    tip = p[:3] + Rotation.from_quat(p[3:]).apply(offset)
    xyz = T[:3, :3] @ tip + T[:3, 3]
    if xyz[2] <= 0:
        return None
    uv = K @ xyz
    return finite(uv[:2] / uv[2], (2,)).tolist()


def _sides(ep):
    if POSE in ep.signals:
        shape = np.shape(ep.signals[POSE])
        if shape not in ((len(ep.timestamps), 7), (len(ep.timestamps), 14)):
            raise ValueError("末端位姿必须为 7 或 14 维且与时间轴同步")
        n = shape[1] // 7
    elif GRIP in ep.signals:
        shape = np.shape(ep.signals[GRIP])
        n = shape[1] if len(shape) == 2 else 1
    else:
        return tuple(ep.meta.get("hands") or ("single", "left", "right"))
    names = ("left", "right") if n == 2 else ("single",)
    if n not in (1, 2) or (ep.meta.get("hands") and tuple(ep.meta["hands"]) != names):
        raise ValueError("手别顺序或数量与标准布局不符")
    return names


def _native_reference(ep):
    f = ep.meta.get("frame", {})
    if POSE in ep.signals and f.get("status") == "verified" and f.get("scope") == _ANCHOR:
        if f.get("quaternion_order", "xyzw") != "xyzw" or f.get("position_unit", "m") != "m":
            raise ValueError("需要米和 xyzw 四元数")
        return _ANCHOR
    return None


def _contacts(ep, e):
    """Validate positive sensor events before they can also affect segmentation."""
    seen = set()
    names = _sides(ep)
    contacts = e.get("contacts", [])
    if not isinstance(contacts, list):
        raise ValueError("接触事件需要列表")
    for src in contacts:
        if (not isinstance(src, dict) or src.get("side") not in names
                or src.get("source") not in ("simulator", "tactile")):
            raise ValueError("不支持的接触传感器或手别")
        i, obj = src.get("frame"), src.get("object_id")
        if type(i) is not int or not 0 <= i < len(ep.timestamps):
            raise ValueError("接触帧越界")
        if not ((isinstance(obj, str) and obj.strip()) or (type(obj) is int and obj >= 0)):
            raise ValueError("缺少传感器物体编号")
        if any(src.get(k, True) is not True for k in ("valid", "contact", "in_contact", "is_contact")):
            raise ValueError("接触记录必须为有效的正事件")
        key = (i, src["side"], src["source"], obj)
        if key in seen:
            raise ValueError("重复接触记录")
        seen.add(key)
        record = dict(frame=i, type="sensor_contact", side=src["side"], source=src["source"],
                      object_id=obj, evidence="sensor")
        if "point_m" in src:
            record.update(point_m=finite(src["point_m"], (3,)).tolist(), point_frame=_reference(e))
        yield record


def load_evidence(ep, cfg, source_sha):
    if not cfg.evidence:
        return {}
    root = Path(cfg.evidence).resolve()
    path = (root / (slug(ep) + ".json")).resolve()
    if not path.is_relative_to(root):
        raise ValueError("传感器文件路径无效")
    if not path.exists():
        return {}
    raw = path.read_bytes()
    e = json.loads(raw)
    if (not isinstance(e, dict) or e.get("episode_id") != slug(ep)
            or e.get("data_sha256") != source_sha):
        raise ValueError("标定或接触传感器记录与轨迹版本不匹配")
    list(_contacts(ep, e))
    e["digest"] = hashlib.sha256(raw).hexdigest()
    return e


def pose_at(ep, i, side, e):
    if (not isinstance(i, (int, np.integer)) or isinstance(i, bool)
            or not 0 <= i < len(ep.timestamps)):
        raise ValueError("位姿帧越界")
    if side not in _sides(ep):
        return None
    if any(k in ep.signals and not np.all(np.asarray(ep.signals[k][i]) == 1) for k in _STATE_MASKS):
        return None
    ref = _native_reference(ep)
    if ref:
        p = np.asarray(ep.signals[POSE][i]).reshape(-1, 7)[_sides(ep).index(side)]
    elif side in e.get("eef_poses_m_xyzw", {}):
        seq = e["eef_poses_m_xyzw"][side]
        if len(seq) != len(ep.timestamps):
            raise ValueError("同步末端位姿长度不符")
        p, ref = seq[i], _reference(e)
        if p is None:
            return None
    else:
        return None
    p = _pose(p)
    return dict(xyz_m=p[:3].tolist(), xyzw=p[3:].tolist(), reference_frame=ref,
                rotvec_rad=Rotation.from_quat(p[3:]).as_rotvec().tolist())


def _resolution(obj):
    size = obj.get("resolution")
    if (not isinstance(size, (tuple, list)) or len(size) != 2
            or any(type(d) is not int or d <= 0 for d in size)):
        raise ValueError("需要整数分辨率 [宽, 高]")
    return tuple(size)


def nearest_mask(out, tracking, frame, pixel, max_px=6.0):
    """Nearest foreground pixel at the same frame, never the bounding box."""
    import cv2

    u, v = finite(pixel, (2,))
    width, height = _resolution(tracking)
    if not np.isfinite(max_px) or max_px < 0:
        raise ValueError("掩码距离阈值无效")
    if not (0 <= u < width and 0 <= v < height):
        return None
    root = Path(out).resolve()
    best = None
    for track in tracking["tracks"]:
        obs = next((o for o in track["observations"] if o["frame"] == frame), None)
        if obs is None:
            continue
        path = (root / obs["mask"]).resolve()
        if not path.is_relative_to(root) or path.suffix.lower() != ".png":
            raise ValueError("掩码路径无效")
        mask = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if (mask is None or mask.shape != (height, width) or mask.dtype != np.uint8
                or not np.all((mask == 0) | (mask == 1) | (mask == 255))):
            raise ValueError("掩码丢失、非二值或分辨率错误")
        # Only the local search window can contain an eligible foreground pixel.
        x0, y0 = max(0, int(u - max_px)), max(0, int(v - max_px))
        y, x = np.nonzero(mask[y0:int(v + max_px) + 1, x0:int(u + max_px) + 1])
        if not len(x):
            continue
        x, y = x + x0, y + y0
        d = np.hypot(x - u, y - v)
        j = int(d.argmin())
        if d[j] <= max_px and (best is None or d[j] < best["error_px"]):
            best = dict(track=track["id"], uv=[int(x[j]), int(y[j])],
                        error_px=float(d[j]), box=obs["box"])
    return best


def _grip_data(ep):
    """Use the same validity and padding rules as motion measurements."""
    n = len(ep.timestamps)
    tr = _read(ep, 0, n - 1)
    if tr is not None:
        return tr.time, tr.g, tr.names, tr.pair
    # A gripper-only recording can still support a measured closing stroke.
    t = np.asarray(ep.timestamps, float)
    names = _sides(ep)
    g = np.asarray(ep.signals[GRIP], float).reshape(n, len(names))
    valid = np.isfinite(t) & np.isfinite(g).all(axis=1)
    for key in _STATE_MASKS:
        if key in ep.signals:
            valid &= (np.asarray(ep.signals[key]).reshape(n, -1) == 1).all(axis=1)
    pair = valid[:-1] & valid[1:]
    for key in ("valid.action", "valid.source_action_right_left", "action_is_pad"):
        if key in ep.signals:
            a = np.asarray(ep.signals[key]).reshape(n, -1)
            pair &= (a[:-1] == (0 if key == "action_is_pad" else 1)).all(axis=1)
    return t, g, names, pair


def closures(ep):
    """One candidate per closing stroke. Never bridge a masked or missing interval."""
    spec = ep.meta.get("gripper", {})
    scale = _grip_scale(spec)
    sign = {"positive": 1, "negative": -1}.get(spec.get("open_direction"))
    if (ep.kind == "ego" or len(ep.timestamps) < 2 or GRIP not in ep.signals
            or not sign or not scale or not np.isfinite(scale)):
        return
    t, g, names, pair = _grip_data(ep)
    dt = np.diff(t)
    for start, stop in _runs(pair & (dt > 0) & (dt <= 1.6 / ep.fps)):
        time = t[start:stop + 1]
        width = min(11, max(3, 2 * int(0.085 / np.median(np.diff(time))) + 1))
        for j, name in enumerate(names):
            raw = g[start:stop + 1, j]
            x = median_filter(raw, size=width, mode="nearest")
            rate = -sign * np.diff(x) / np.diff(time) / scale
            active = rate >= 0.12
            # Bridge brief stalls only when there is no appreciable reopening.
            for a, b in _runs(~active):
                if a and b < len(active) and time[b] - time[a] <= 0.10 and min(rate[a:b]) > -0.12:
                    active[a:b] = True
            for a, b in _runs(active):
                delta = raw[b] - raw[a]
                if (-sign * (x[b] - x[a]) < 0.065 * scale
                        or _grip_change(spec, delta) != "close"):
                    continue
                # Normalized encoders in FastUMI also show 8–11% flicker for
                # two or three frames with the gripper held continuously open.
                if (spec.get("unit") == "normalized" and time[b] - time[a] < 0.12
                        and abs(delta) < 0.15 * scale):
                    continue
                # A one-sample jump at the edge has no evidence of persistence.
                if b - a == 1 and (a == 0 or b == len(raw) - 1):
                    continue
                yield dict(frame=int(start + b), start=int(start + a), side=name,
                           type="closure_candidate", gripper_start=float(raw[a]),
                           gripper_end=float(raw[b]), unit=spec.get("unit", "unknown"))


def _check_geometry(ep, tracks, e):
    names = _sides(ep)
    ref = _native_reference(ep)
    for side, poses in e.get("eef_poses_m_xyzw", {}).items():
        if side not in names or len(poses) != len(ep.timestamps):
            raise ValueError("同步末端位姿手别或长度不符")
        supplied_ref = _reference(e)
        if ref and ref != supplied_ref:
            raise ValueError("同步末端位姿参考系与轨迹不匹配")
        ref = supplied_ref
        for p in poses:
            if p is not None:
                _pose(p)
    for name, cal in e.get("calibration", {}).items():
        _camera(cal)
        camera_ref = _reference(cal)
        if (name not in tracks or _resolution(cal) != _resolution(tracks[name])
                or (ref and camera_ref != ref)):
            raise ValueError("相机名称、参考系或分辨率不匹配")
        for side, offset in cal.get("tip_offsets_m", {}).items():
            if side not in names:
                raise ValueError("工具尖端手别无效")
            finite(offset, (3,))
    for name, tips in e.get("tip_pixels", {}).items():
        if name not in tracks:
            raise ValueError("缺少同步相机")
        w, h = _resolution(tracks[name])
        for side, values in tips.items():
            if side not in names:
                raise ValueError("工具尖端手别无效")
            for key, tip in values.items():
                if (not isinstance(key, str) or not key.isdecimal()
                        or str(int(key)) != key or not 0 <= int(key) < len(ep.timestamps)):
                    raise ValueError("尖端像素帧越界")
                u, v = finite(tip, (2,))
                if not (0 <= u < w and 0 <= v < h):
                    raise ValueError("尖端像素越界")


def spatial(ep, tracks, out, e):
    _check_geometry(ep, tracks, e)
    candidates = list(closures(ep))
    events = list(_contacts(ep, e))
    for item in events + candidates:
        i, side = item["frame"], item["side"]
        pose = pose_at(ep, i, side, e)
        item["pose_at_event"] = pose
        projections = item["projections"] = {}
        for camera, result in tracks.items():
            cal = e.get("calibration", {}).get(camera)
            uv = e.get("tip_pixels", {}).get(camera, {}).get(side, {}).get(str(i))
            source = "tip_pixels"
            if uv is not None:
                uv = finite(uv, (2,)).tolist()
            elif pose and cal and side in cal.get("tip_offsets_m", {}):
                source = "calibration"
                uv = project(pose["xyz_m"] + pose["xyzw"],
                             dict(cal, tip_offset_m=cal["tip_offsets_m"][side]))
            if uv is not None:
                match = nearest_mask(Path(out) / camera, result, i, uv)
                projections[camera] = dict(tip=uv, source=source, nearest_object=match)
        sensor = item["type"] == "sensor_contact"
        if not sensor:
            match = any(p["nearest_object"] for p in projections.values())
            item["evidence"] = "projection_candidate" if match else "closure_only"
        # Contact and closing must overlap on the same hand. No inference of
        # grasp success, transported object identity or contact point from RGB.
        closing = sensor and any(c["side"] == side and c["start"] <= i <= c["frame"]
                                 for c in candidates)
        item["grasp_pose"] = pose if closing else None
        item["grasp_pose_status"] = "candidate" if item["grasp_pose"] else None
    return sorted(events + candidates, key=lambda x: x["frame"])

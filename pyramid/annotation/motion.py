"""State-based motion measurements and time-aware candidate boundaries.

All indices are original state indices. A span [a,b) contains b-a transitions
and therefore needs b-a+1 valid states. Never replace missing states by targets.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import median_filter
from scipy.spatial.transform import Rotation

from ..model import Episode

POSE = "observation.state.eef_pose"
JOINT = "observation.state.joint_position"
GRIP = "observation.state.gripper"
SIDE = {"left": "左手", "right": "右手", "single": "单臂"}


@dataclass
class _Track:
    time: np.ndarray
    x: np.ndarray
    g: np.ndarray | None
    names: tuple
    frame: str
    valid: np.ndarray
    pair: np.ndarray
    issues: list[str]


def _read(ep, a, b):
    s, meta = ep.signals, ep.meta
    if ep.kind == "ego" or not (POSE in s or JOINT in s):
        return None
    n = len(ep.timestamps)
    sl = slice(a, b + 1)
    t = np.asarray(ep.timestamps[sl], dtype=float)

    def array(k):
        arr = np.asarray(s[k])
        if arr.ndim not in (1, 2) or len(arr) != n:
            raise ValueError(f"{k} 与时间轴不匹配")
        return arr[sl].astype(float).reshape(len(t), -1)

    issues = []
    g = array(GRIP) if GRIP in s else None
    pose = POSE in s
    if pose:
        x = array(POSE)
        if x.shape[1] not in (7, 14):
            raise ValueError("末端位姿必须为 7 或 14 维")
        count = x.shape[1] // 7
        frame = meta.get("frame", {})
        if (
            frame.get("quaternion_order", "xyzw") != "xyzw"
            or frame.get("position_unit", "m") != "m"
        ):
            raise ValueError("需要米和 xyzw 四元数")
        ref = "source_native"
        if (
            frame.get("status") == "verified"
            and frame.get("scope") == "episode_right_anchor"
        ):
            ref = "episode_right_anchor"
        else:
            issues.append("保留源坐标轴，不推断世界方向或双手相对位置")
    else:
        x, ref = array(JOINT), "joint_space"
        names = meta.get("joint_names") or []
        count = len(meta.get("hands") or []) or (g.shape[1] if g is not None else 1)
        if (
            names
            and len(names) == x.shape[1]
            and all(str(k).startswith("left_") for k in names[: len(names) // 2])
            and all(str(k).startswith("right_") for k in names[len(names) // 2 :])
        ):
            count = 2
        if count not in (1, 2) or x.shape[1] < count or x.shape[1] % count:
            raise ValueError("无法按手别拆分关节")
        if not meta.get("unit_verified", True) or meta.get("joint_unit") not in (
            "rad",
            "deg",
        ):
            issues.append("关节单位未核实，仅描述记录值")
    if g is not None and g.shape[1] != count:
        raise ValueError("夹爪维度与手数不符")
    if g is not None and meta.get("gripper", {}).get("open_direction") not in (
        "positive",
        "negative",
    ):
        issues.append("夹爪方向未确认，不推断开合")
    names = ("left", "right") if count == 2 else ("single",)
    if meta.get("hands") and tuple(meta["hands"]) != names:
        raise ValueError("手别顺序与标准布局不符")
    x = x.reshape(len(t), count, -1)
    valid = np.isfinite(t) & np.isfinite(x).all(axis=(1, 2))
    if pose:
        valid &= (abs(np.linalg.norm(x[:, :, 3:], axis=2) - 1) <= 1e-3).all(axis=1)
    if g is not None:
        valid &= np.isfinite(g).all(axis=1)
    for k in (
        "valid.state",
        "valid.frame",
        "frame_valid",
        "in_valid_range",
        "valid.source_state_right_left",
    ):
        if k in s:
            valid &= (array(k) == 1).all(axis=1)
    dt = np.diff(t)
    pair = valid[:-1] & valid[1:] & (dt > 0) & (dt <= max(0.30, 4 / ep.fps))
    for k, expected in (
        ("valid.action", 1),
        ("valid.source_action_right_left", 1),
        ("action_is_pad", 0),
    ):
        if k in s:
            pair &= (array(k)[:-1] == expected).all(axis=1)
    return _Track(t, x, g, names, ref, valid, pair, issues)


def _grip_scale(spec):
    span = spec.get("range")
    ref = (
        abs(float(span[1]) - float(span[0]))
        if span is not None and len(span) == 2
        else 0.0
    )
    # An observed range does not establish the calibrated stroke.
    floor = {"m": 0.03, "rad": 0.2, "mm": 30.0, "normalized": 1.0}.get(
        spec.get("unit"), 0.0
    )
    return (
        max(ref, floor if not ref or spec.get("range_kind") == "observed" else 0.0)
        or None
    )


def _grip_change(spec, dg):
    scale = _grip_scale(spec)
    # In normalized captures, open jaws can jitter by 7% of full stroke.
    deadband = 0.08 if spec.get("unit") == "normalized" else 0.025
    if abs(dg) <= (deadband * scale if scale else 1e-8):
        return "stable"
    opening = spec.get("open_direction")
    if opening not in ("positive", "negative"):
        return "increase" if dg > 0 else "decrease"
    return "open" if (dg > 0) == (opening == "positive") else "close"


def _gripper(g, spec, parts, tags):
    if g is None:
        return {
            "change": "unknown",
            "start": None,
            "end": None,
            "unit": "unknown",
            "delta": None,
        }
    delta = float(g[-1] - g[0])
    change = _grip_change(spec, delta)
    unit = spec.get("unit", "unknown")
    if change != "stable":
        tags.append("gripper_" + change)
        parts.append(
            {
                "open": "夹爪张开",
                "close": "夹爪收拢",
                "increase": "夹爪读数增加",
                "decrease": "夹爪读数减小",
            }[change]
        )
    elif _grip_change(spec, float(np.ptp(g))) != "stable":
        tags.append("gripper_return")
        parts.append("夹爪读数变化后回到起始值附近")
    else:
        parts.append("夹爪基本不变")
    return {
        "start": float(g[0]),
        "end": float(g[-1]),
        "delta": delta,
        "unit": unit,
        "change": change,
    }


def _pose(x, parts, tags):
    p = x[:, :3]
    d = p[-1] - p[0]
    net = float(np.linalg.norm(d))
    length = float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())
    q = Rotation.from_quat(x[:, 3:])
    relative = q[0].inv() * q
    rv = np.rad2deg(relative[-1].as_rotvec())
    angle = float(np.linalg.norm(rv))
    directions = []
    if net >= 0.005:
        tags.append("move")
        for label, val in zip("XYZ", d):
            if abs(val) >= net * 0.2:
                directions.append(("+" if val > 0 else "-") + label)
        parts.append(f"沿{'/'.join(directions)} 净移 {net * 100:.1f} 厘米")
    elif np.linalg.norm(p - p[0], axis=1).max() >= 0.005:
        tags.append("move_return")
        parts.append("移动后回到起点附近")
    if angle >= 2.5:
        tags.append("rotate")
        parts.append(f"姿态净转 {angle:.1f}°")
    elif np.rad2deg(relative.magnitude()).max() >= 2.5:
        tags.append("rotate_return")
        parts.append("转动后接近起始姿态")
    return dict(
        delta_xyz_m=d.tolist(),
        distance_m=net,
        path_length_m=length,
        direction="/".join(directions),
        rotation_deg=angle,
        rotation_vector_deg=rv.tolist(),
    )


def _joints(x, meta, offset, parts, tags):
    d = x[-1] - x[0]
    i = int(np.argmax(abs(d)))
    names = meta.get("joint_names") or []
    name = names[i + offset] if i + offset < len(names) else f"joint_{i + offset}"
    unit = meta.get("joint_unit", "source_native")
    trusted = meta.get("unit_verified", True) and unit in ("rad", "deg")
    gate = {"rad": 0.025, "deg": 1.5}.get(unit, 1e-8)
    if abs(d[i]) >= gate:
        tags.append("joint_move")
        suffix = unit if trusted else "（单位待核实）"
        parts.append(f"第 {i + 1} 关节净变化最大 {d[i]:+.3g} {suffix}")
    elif np.max(abs(x - x[0])) >= gate:
        tags.append("joint_return")
        parts.append("关节运动后接近起始读数")
    else:
        name = None
    return dict(
        delta_joint=d.tolist(),
        joint_unit=unit,
        dominant_joint=name,
        unit_verified=trusted,
    )


def describe(ep: Episode, a: int, b: int) -> dict:
    """Measure actual observations at a and b, rejecting gaps and padded transitions."""
    if not 0 <= a < b < len(ep.timestamps):
        raise ValueError("动作区间必须满足 0 ≤ a < b < 帧数")
    series = _read(ep, a, b)
    if series is None:
        return dict(
            valid=False,
            reference_frame="none",
            hands={},
            text="",
            issues=["无手部或关节轨迹"],
        )
    issues = series.issues
    if not series.pair.all():
        issues.append("区间含无效状态、填充动作或时间断点，未跨缺口标注")
        return dict(
            valid=False, reference_frame=series.frame, hands={}, text="", issues=issues
        )
    hands = {}
    for j, key in enumerate(series.names):
        parts, tags = [], []
        x = series.x[:, j, :]
        if series.frame == "joint_space":
            metrics = _joints(x, ep.meta, j * x.shape[1], parts, tags)
        else:
            metrics = _pose(x, parts, tags)
        grip = _gripper(
            None if series.g is None else series.g[:, j],
            ep.meta.get("gripper", {}),
            parts,
            tags,
        )
        if not tags:
            tags.append("idle")
            parts.insert(0, "基本静止")
        hands[key] = dict(
            valid=True,
            primitives=tags,
            text=SIDE[key] + "，" + "，".join(parts) + "。",
            gripper=grip,
            **metrics,
        )
    prefix = {
        "source_native": "按源坐标轴记录。",
        "episode_right_anchor": "按本条轨迹起始右手坐标轴记录。",
        "joint_space": "",
    }
    return dict(
        valid=True,
        reference_frame=series.frame,
        hands=hands,
        text=prefix[series.frame] + "".join(h["text"] for h in hands.values()),
        issues=issues,
    )


def _runs(bits):
    """Half-open runs of enabled transitions. The final state index is stop."""
    edges = np.flatnonzero(np.diff(np.r_[False, bits, False]))
    return list(zip(edges[::2], edges[1::2]))


def _turns(t, pos):
    i = np.arange(len(t))
    left = np.searchsorted(t, t - 0.24)
    right = np.searchsorted(t, t + 0.24, side="right") - 1
    before, after = pos[i] - pos[left], pos[right] - pos[i]
    u, v = (np.linalg.norm(z, axis=1) for z in (before, after))
    cos = (before * after).sum(axis=1) / np.maximum(u * v, 1e-12)
    good = (
        (t - t[left] >= 0.14)
        & (t[right] - t >= 0.14)
        & (np.minimum(u, v) > 0.012)
        & (cos < 0.25)
    )
    # Suppress adjacent candidates produced by the same bend.
    for a, b in _runs(good):
        score = (1 - cos[a:b]) * np.minimum(u[a:b], v[a:b])
        yield a + int(score.argmax())


def _active(t, level):
    """Velocity hysteresis plus minimum dwell times, all measured in seconds."""
    state = np.where(level >= 1, 1, np.where(level <= 0.55, 0, -1))
    previous = np.maximum.accumulate(np.where(state != -1, np.arange(len(level)), -1))
    active = (previous >= 0) & (state[previous] == 1)
    for a, b in _runs(~active):
        if a and b < len(active) and t[b] - t[a] < 0.16:
            active[a:b] = True
    for a, b in _runs(active):
        if t[b] - t[a] >= 0.10:
            yield a, b


def _candidates(t, x, g, meta, is_pose):
    # A narrow temporal baseline smooths velocity estimates across frame rates.
    mid = (t[1:] + t[:-1]) / 2
    i = np.arange(len(mid))
    left = np.minimum(i, np.searchsorted(t, mid - 0.07))
    right = np.maximum(i + 1, np.searchsorted(t, mid + 0.07, side="right") - 1)
    elapsed = t[right] - t[left]
    if is_pose:
        translation = np.linalg.norm(x[right, :3] - x[left, :3], axis=1)
        q = Rotation.from_quat(x[:, 3:])
        rotation = (q[left].inv() * q[right]).magnitude()
        level = np.maximum(translation / 0.055, rotation / 0.35) / elapsed
        for k in _turns(t, x[:, :3]):
            yield k, 0.75, "motion", "平移转向"
    elif meta.get("joint_unit") in ("rad", "deg"):
        delta = np.max(abs(x[right] - x[left]), axis=1)
        level = (
            (np.deg2rad(delta) if meta["joint_unit"] == "deg" else delta)
            / elapsed
            / 0.25
        )
    else:
        level = np.zeros(len(mid))
    for a, b in _active(t, level):
        if t[a] - t[0] >= 0.12:
            yield a, 0.68, "motion", "开始运动"
        if t[-1] - t[b] >= 0.12:
            yield b, 0.68, "motion", "进入停顿"
    spec = meta.get("gripper", {})
    scale = _grip_scale(spec)
    if g is None or not scale:
        return
    # Reject isolated encoder spikes without inventing values across a gap.
    width = min(11, 2 * int(0.085 / np.median(np.diff(t))) + 1)
    if width > 1:
        g = median_filter(g, size=width, mode="nearest")
    rate = (g[right] - g[left]) / elapsed / scale
    for sign in (-1, 1):
        for a, b in _runs(sign * rate >= 0.16):
            change = g[b] - g[a]
            if sign * change < scale * 0.055 or _grip_change(spec, change) == "stable":
                continue
            name = {
                "open": "张开",
                "close": "收拢",
                "increase": "读数增加",
                "decrease": "读数减小",
            }[_grip_change(spec, change)]
            yield a, 0.94, "gripper", "夹爪开始" + name
            yield b, 0.88, "gripper", "夹爪结束" + name


def events(ep: Episode) -> list[dict]:
    """Return internal state boundaries with evidence weights, not probabilities."""
    n = len(ep.timestamps)
    if n < 3:
        return []
    track = _read(ep, 0, n - 1)
    if track is None:
        return []
    result = {}

    def add(i, score, source, reason):
        i = int(i)
        if 0 < i < n - 1:
            key = (i, source)
            if key in result:
                result[key]["reason"] += "、" + reason
                result[key]["score"] = max(score, result[key]["score"])
            else:
                result[key] = dict(frame=i, score=score, source=source, reason=reason)

    for a, b in _runs(~track.pair):
        add(a, 1.0, "validity", "有效轨迹中断")
        add(b, 1.0, "validity", "有效轨迹恢复")
    for a, b in _runs(track.pair):
        sl = slice(a, b + 1)
        for j, side in enumerate(track.names):
            grip = None if track.g is None else track.g[sl, j]
            for k, score, source, reason in _candidates(
                track.time[sl],
                track.x[sl, j],
                grip,
                ep.meta,
                track.frame != "joint_space",
            ):
                if 0 < k < b - a:
                    add(a + k, score, source, SIDE[side] + reason)
    return [result[k] for k in sorted(result)]

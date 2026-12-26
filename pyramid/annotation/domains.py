"""Fourth-layer domain annotation policies.

The returned object is deliberately explicit about missing modalities.  It is a
routing and evidence summary, not a claim that an unavailable sidecar exists.
"""

from __future__ import annotations

from typing import Any

import numpy as np


_POLICY = {
    "ego": ("ego_visual_evidence", "ego_rgb_evidence"),
    "umi": ("umi_trajectory_annotation", "umi_trajectory_measurement"),
    "robot": ("robot_state_annotation", "robot_state_measurement"),
    "sim": ("simulator_direct_read", "sim_direct_state"),
}


def _field(status: str, *, signals: list[str] | None = None, detail: str | None = None) -> dict[str, Any]:
    result: dict[str, Any] = {"status": status}
    if signals:
        result["signals"] = signals
    if detail:
        result["detail"] = detail
    return result


def _signals(ep, names: tuple[str, ...], label: str) -> dict[str, Any]:
    present = [name for name in names if name in ep.signals]
    return _field(
        "available" if present else "missing",
        signals=present,
        detail=None if present else f"未找到{label}信号",
    )


def _simulator_fields(ep) -> dict[str, Any]:
    signals = ep.signals
    object_pose = [k for k in signals if "object" in k.lower() and "pose" in k.lower()]
    contact = [k for k in signals if "contact" in k.lower()]
    collision = [k for k in signals if "collision" in k.lower()]
    success = [k for k in signals if any(x in k.lower() for x in ("success", "done", "reward"))]
    simulator_events = contact + collision + success
    return {
        "joint_state": _signals(ep, ("observation.state.joint_position",), "仿真关节状态"),
        "action": _signals(ep, ("action.joint_position",), "仿真动作"),
        "gripper": _field(
            "available" if any(k.endswith(".gripper") for k in signals) else "missing",
            signals=[k for k in signals if k.endswith(".gripper")],
            detail=None if any(k.endswith(".gripper") for k in signals) else "未找到仿真夹爪信号",
        ),
        "object_pose": _field(
            "available" if object_pose else "missing", signals=object_pose,
            detail=None if object_pose else "该数据源没有导出物体位姿字段",
        ),
        "simulator_events": _field(
            "available" if simulator_events else "missing", signals=simulator_events,
            detail=None if simulator_events else "该数据源没有导出接触、碰撞或成功事件",
        ),
        "contact": _field("available" if contact else "missing", signals=contact),
        "collision": _field("available" if collision else "missing", signals=collision),
        "success": _field("available" if success else "missing", signals=success),
    }


def _simulator_phases(ep) -> list[dict[str, Any]]:
    done = ep.signals.get("simulator.done")
    if done is None:
        return []
    values = np.asarray(done).reshape(-1)
    return [
        {"name": "terminal", "start": int(i), "end": int(i), "source": "simulator.done"}
        for i, value in enumerate(values)
        if bool(value)
    ]


def _finalize(kind: str, fields: dict[str, Any], *, direct_read: bool, checks: list[str], source: str, release_rule: str, **extra: Any) -> dict[str, Any]:
    mode, policy = _POLICY[kind]
    missing = [name for name, item in fields.items() if item.get("status") == "missing"]
    candidates = [name for name, item in fields.items() if item.get("status") == "candidate"]
    return {
        "domain": kind,
        "status": "complete" if not missing and not candidates else "partial",
        "mode": mode,
        "annotation_policy": policy,
        "policy": policy,
        "source": source,
        "direct_read": direct_read,
        "fields": fields,
        "missing_fields": missing,
        "candidate_fields": candidates,
        "checks": checks,
        "release_rule": release_rule,
        **extra,
    }


def annotate(ep, record: dict[str, Any] | None = None) -> dict[str, Any]:
    """Summarize the required annotations for one data domain."""
    record = record or {}
    if ep.kind not in _POLICY:
        raise ValueError(f"未知标注域 {ep.kind!r}")
    if ep.kind == "ego":
        tracking = record.get("tracking", {})
        has_tracks = any(
            isinstance(item, dict) and item.get("tracks") for item in tracking.values()
        )
        fields = {
            "hand_keypoints_21": _field("missing", detail="需要 e2r_rgb_hands 或同等 21 点 sidecar"),
            "body_skeleton": _field("missing", detail="需要声明 skeleton_layout 的人体骨架 sidecar"),
            "hand_shape": _field("missing", detail="需要手型或 MANO/手部状态 sidecar"),
            "objects": _field("candidate" if has_tracks else "missing", detail="检测结果需独立复核"),
            "bbox": _field("candidate" if has_tracks else "missing", detail="候选框不等于已发布框"),
            "mask": _field("candidate" if has_tracks else "missing", detail="候选掩码不等于已发布掩码"),
            "depth": _field("missing", detail="需要与 RGB 同帧的 metric depth sidecar"),
            "atomic_actions": _field("available" if record.get("subtasks") else "missing", detail="由视频证据和语义复核生成"),
            "motion_cot": _field("available" if record.get("motions") else "missing", detail="发布仍受证据门控"),
        }
        return _finalize(
            "ego", fields, direct_read=False, source="rgb_video_and_sidecars",
            checks=["frame_alignment", "bbox_mask_consistency", "skeleton_layout", "depth_alignment", "evidence_gate"],
            release_rule="缺失或未验证的视觉模态保持 missing/candidate，不写入正式真值",
        )
    if ep.kind == "umi":
        fields = {
            "eef_pose": _signals(ep, ("observation.state.eef_pose",), "UMI 末端位姿"),
            "gripper": _signals(ep, ("observation.state.gripper",), "UMI 夹爪"),
            "coordinate_frame": _field("available" if ep.meta.get("frame") else "missing", detail=None if ep.meta.get("frame") else "未声明统一坐标架"),
            "motion_windows": _field("available" if record.get("motions") else "missing", detail="从轨迹时间轴计算"),
            "contacts": _field("missing", detail="没有传感器事件时只保留接触候选"),
        }
        return _finalize(
            "umi", fields, direct_read=True, source="umi_trajectory_and_metadata",
            checks=["timestamp_alignment", "pose_unit", "coordinate_frame", "gripper_validity", "motion_replay"],
            release_rule="数值测量可独立发布，语义和接触必须有额外证据",
        )
    if ep.kind == "robot":
        fields = {
            "joint_state": _signals(ep, ("observation.state.joint_position",), "关节状态"),
            "action": _signals(ep, ("action.joint_position",), "控制动作"),
            "gripper": _signals(ep, ("observation.state.gripper", "action.gripper"), "夹爪状态"),
            "eef_pose": _signals(ep, ("observation.state.eef_pose",), "末端位姿"),
            "control_error": _signals(ep, ("observation.control_error",), "控制误差"),
            "contacts": _field("missing", detail="没有传感器事件时不推断接触"),
        }
        return _finalize(
            "robot", fields, direct_read=True, source="robot_state_action_and_sensors",
            checks=["timestamp_alignment", "joint_unit", "action_state_consistency", "gripper_range", "sensor_contact"],
            release_rule="状态、动作和夹爪按字段发布，控制误差与接触缺失时明确标记",
        )
    fields = _simulator_fields(ep)
    return _finalize(
        "sim", fields, direct_read=True, source="simulator_state",
        checks=["timestamp_alignment", "state_action_consistency", "object_pose", "contact_collision", "success_phase"],
        release_rule="仿真器状态是主标注源，视频仅用于回放和可视化",
        visual_inference=False,
        phases=_simulator_phases(ep),
    )

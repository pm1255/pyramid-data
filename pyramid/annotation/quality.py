"""Independent numeric checks on source state and asset integrity. Gate by supervision type."""

import json
import re
from pathlib import Path

import numpy as np

from ..storage import digest
from .language import HAND_ACTIONS, check_direction, motion_form, safe_text, validate
from .motion import GRIP, JOINT, POSE, _grip_change


_UNSEEN = {
    "",
    "未知",
    "未见",
    "不可见",
    "无法判断",
    "不明",
    "遮挡",
    "unknown",
    "无",
    "未看到",
    "未入镜",
    "未出现",
    "被遮挡",
    "看不清",
    "无法确认",
    "不确定",
    "未观察到",
}
_STILL = {"保持静止", "保持不动", "静止", "不动"}
_ACTIVE = (set(HAND_ACTIONS) | {"伸向", "移动"}) - _UNSEEN - _STILL


def _check_action(segment, kind):
    """Reject only explicit conflicts. Never infer handedness from screen position."""
    action = segment["semantic"]["description"]
    safe_text(action)
    sides = {
        side: action[side].strip().casefold().rstrip("。，,.").removeprefix(label)
        for side, label in (("left", "左手"), ("right", "右手"))
    }
    known = {side for side, verb in sides.items() if verb not in _UNSEEN}
    active = {side for side, verb in sides.items() if verb in _ACTIVE}
    mode = action["coordination"]
    if not known:
        raise ValueError("双手均无可见动作依据")
    if (mode == "左手主导" and "left" not in known) or (
        mode == "右手主导" and "right" not in known
    ):
        raise ValueError("主导手缺少动作证据")
    if mode in {"双手协作", "双手独立", "交接"} and len(known) < 2:
        raise ValueError("双手配合缺少一侧动作证据")
    if mode == "单手操作" and len(active) == 2:
        raise ValueError("单手操作与双手动作矛盾")
    if mode == "保持静止" and active:
        raise ValueError("保持静止与手部动作矛盾")

    measurement = segment["measurement"]
    if not measurement["valid"] or kind == "ego":
        return
    hands = measurement["hands"]
    check_direction(action, segment)
    if "single" in hands:
        # The single channel has no left/right identity. Only bind an unambiguous
        # claim, or check an explicit gripper command against the sole gripper.
        moving = {s for s in known if sides[s] not in _STILL}
        matched = moving if len(moving) == 1 else {s for s in moving if "夹爪" in sides[s]}
        hand = hands["single"]
        check_direction(action, {"measurement": {"hands": dict.fromkeys(matched, hand)}})
        hands = {} if moving else dict.fromkeys(known, hand)
    if kind != "umi":
        return
    for side, hand in hands.items():
        if sides[side] not in _STILL:
            continue
        if (
            np.linalg.norm(hand["delta_xyz_m"]) >= 0.03
            or hand["rotation_deg"] >= 10
            or hand["gripper"]["change"] in ("open", "close")
        ):
            name = "左手" if side == "left" else "右手"
            raise ValueError(name + "保持静止与实测位移、旋转或夹爪开合矛盾")


def check_measurement(ep, s):
    a, b = s["start"], s["end"]
    m = s["measurement"]
    if not m["valid"]:
        return
    for key in (
        "valid.frame",
        "valid.state",
        "frame_valid",
        "in_valid_range",
        "valid.source_state_right_left",
    ):
        if key in ep.signals and not ep.signals[key][a : b + 1].all():
            raise ValueError("无效观测跨入运动窗口")
    for key in ("valid.action", "valid.source_action_right_left"):
        if key in ep.signals and not ep.signals[key][a:b].all():
            raise ValueError("无效动作跨入运动窗口")
    if "action_is_pad" in ep.signals and ep.signals["action_is_pad"][a:b].any():
        raise ValueError("窗口含填充动作")
    names = list(m["hands"])
    if names not in (["left", "right"], ["single"]):
        raise ValueError("手部顺序错误")
    x = (
        ep.signals[POSE if POSE in ep.signals else JOINT][[a, b]]
        .astype(float)
        .reshape(2, len(names), -1)
    )
    for j, side in enumerate(names):
        hand = m["hands"][side]
        u, v = x[:, j]
        if POSE in ep.signals:
            dot = abs(np.dot(u[3:], v[3:])) / (np.linalg.norm(u[3:]) * np.linalg.norm(v[3:]))
            angle = np.degrees(2 * np.arccos(np.clip(dot, 0, 1)))
            if (
                not np.allclose(v[:3] - u[:3], hand["delta_xyz_m"], atol=1e-6)
                or abs(hand["rotation_deg"] - angle) > 1e-4
            ):
                raise ValueError("末端位移或旋转与帧表矛盾")
        elif not np.allclose(v - u, hand["delta_joint"], atol=1e-6):
            raise ValueError("关节位移与帧表矛盾")
        if GRIP in ep.signals:
            start, end = ep.signals[GRIP][[a, b]].reshape(2, len(names))[:, j].astype(float)
            grip = hand["gripper"]
            if not np.allclose(
                [start, end, end - start], [grip["start"], grip["end"], grip["delta"]], atol=1e-7
            ):
                raise ValueError("夹爪值不符")
            if grip["change"] != _grip_change(ep.meta.get("gripper", {}), end - start):
                raise ValueError("夹爪开合方向或变化状态不符")


def audit(ep, r):
    n = len(ep.timestamps)

    def cover(items):
        last = 0
        for item in items:
            if type(item["start"]) is not int or type(item["end"]) is not int:
                raise ValueError("区间帧号必须为整数")
            if item["start"] != last or not last < item["end"] < n:
                raise ValueError("时间范围缺口、重叠或越界")
            last = item["end"]
        if last != n - 1 or len({x["id"] for x in items}) != len(items):
            raise ValueError("编号重复或末端时间未覆盖")

    def has_evidence(item, proof):
        return (
            isinstance(proof, list)
            and all(type(p) is int and item["start"] <= p <= item["end"] for p in proof)
            and {item["start"], item["end"]}.issubset(proof)
        )

    cover(r["subtasks"])
    cover(r["motions"])
    for frames in (
        r.get("boundaries", []),
        (e["frame"] for e in r.get("events", [])),
        (i for entry in r["inference"] for i in entry.get("frames", [])),
    ):
        if any(type(i) is not int or not 0 <= i < n for i in frames):
            raise ValueError("事件边界或推理帧号无效")
    tasks = {x["id"]: x for x in r["subtasks"]}
    allowed = r["source_status"] == "pass"
    for t in tasks.values():
        if t["status"] == "verified" and (
            not has_evidence(t, t.get("evidence_frames")) or not t["goal"] or not ep.videos
        ):
            raise ValueError("子任务缺少视觉证据")
        t["publish"] = allowed and t["status"] == "verified"
    for x in r["motions"]:
        check_measurement(ep, x)
        t = tasks[x["subtask_id"]]
        if not t["start"] <= x["start"] < x["end"] <= t["end"]:
            raise ValueError("运动超出父任务")
        m = x["measurement"]
        if x["semantic"]:
            act = x["semantic"]["description"]
            validate(act, motion_form(1)["properties"]["actions"]["items"])
            _check_action(x, ep.kind)
            proof = x["semantic"]["evidence_frames"]
            if (
                not has_evidence(x, proof)
                or x["semantic"]["status"] != "verified"
                or t["status"] != "verified"
                or not set(proof).issubset(t["evidence_frames"])
            ):
                raise ValueError("运动语义缺少有效证据")
        x["publish_measurement"] = bool(
            allowed
            and m["valid"]
            and m["reference_frame"] != "source_native"
            and (
                m["reference_frame"] != "joint_space"
                or all(h.get("unit_verified") for h in m["hands"].values())
            )
        )
        x["publish_semantic"] = bool(
            t["publish"] and x["semantic"] and (m["valid"] or ep.kind == "ego")
        )
    for c in r["contacts"]:
        if type(c["frame"]) is not int or not 0 <= c["frame"] < n:
            raise ValueError("接触事件越界")
        c["publish"] = (
            allowed
            and c["evidence"] == "sensor"
            and c["type"] == "sensor_contact"
            and c["source"] in ("simulator", "tactile")
            and all(
                ep.signals[k][c["frame"]].all()
                for k in (
                    "valid.frame",
                    "valid.state",
                    "frame_valid",
                    "in_valid_range",
                    "valid.source_state_right_left",
                )
                if k in ep.signals
            )
        )
    for goal in r["goals"]:
        t = tasks[goal["subtask_id"]]
        if (
            type(goal["frame"]) is not int
            or t["end"] != goal["frame"]
            or set(goal["images"]) != set(ep.videos)
        ):
            raise ValueError("子目标帧不匹配")
        goal["publish"] = bool(t["publish"] and t["outcome"] == "succeeded")
    measured = sum(x["publish_measurement"] for x in r["motions"])
    verified = sum(x["publish_semantic"] for x in r["motions"])
    accepted = sum(t["publish"] for t in tasks.values())
    r["counts"] = dict(
        motion=len(r["motions"]),
        measurements=measured,
        semantic=verified,
        subtasks=accepted,
        subtask_candidates=len(tasks),
        contact_candidates=len(r["contacts"]),
        sensor_contacts=sum(c["evidence"] == "sensor" for c in r["contacts"]),
        tracks=sum(len(obj["tracks"]) for obj in r["tracking"].values()),
        goals=len(r["goals"]),
        published_goals=sum(g["publish"] for g in r["goals"]),
        retries=sum(
            x.get("attempt", 0) > 0 and x["stage"] in ["motion", "subtask"] for x in r["inference"]
        ),
    )
    r["grade"] = (
        "E"
        if not allowed
        else "S"
        if verified == len(r["motions"])
        and measured == len(r["motions"])
        and accepted == len(tasks)
        else "A"
        if accepted
        else "B"
        if measured
        else "C"
        if any(c["publish"] for c in r["contacts"])
        else "D"
    )
    r["checks"] = [
        "时间轴连续",
        "父子区间",
        "原始运动回算",
        "手别与夹爪方向",
        "语义证据帧",
        "运动语义完整性与重复短语",
        "子目标对齐",
        "源质检发布限制",
    ]
    return r


def integrity(folder):
    folder = Path(folder)
    manifest = json.loads((folder / "checksums.json").read_bytes())
    if "record.json" not in manifest:
        raise ValueError("标注校验表不完整")
    for file, sha in manifest.items():
        p = folder / file
        if not p.resolve().is_relative_to(folder.resolve()) or digest(p) != sha:
            raise ValueError("标注文件校验失败 " + file)
    return json.loads((folder / "record.json").read_bytes())


def _check_transfer_phases(record):
    """Withhold unsupported attributes and ambiguous reach directions during removal."""
    for task in record["subtasks"]:
        if task["status"] != "verified" or not task.get("review"):
            continue
        obj = task.get("object") or ""
        # Single-use versus reusable is not verifiable from ordinary RGB frames.
        noun = re.sub(r"^(?:可重复使用|可反复使用|一次性)的?", "", obj)
        if (
            noun
            and noun != obj
            and all(noun in task.get(k, "") for k in ("verification", "review"))
        ):
            task["object"] = noun
            task["issues"].append("两轮证据只确认物体类别，未采用使用次数属性")
        if record.get("kind") != "umi" or not re.search("取出|拿出|移出|取下", task["goal"]):
            continue
        closed = set()
        for win in record["motions"]:
            if win["subtask_id"] != task["id"]:
                continue
            if not win["measurement"]["valid"]:
                closed.clear()
                continue
            for side, hand in win["measurement"]["hands"].items():
                change = hand["gripper"]["change"]
                if change == "open":
                    closed.discard(side)
                # A closed gripper moving during extraction does not establish a new reach in.
                sem = win.get("semantic")
                if (
                    sem
                    and side in closed
                    and change == "stable"
                    and hand["distance_m"] >= 0.03
                    and sem["description"].get(side) == "伸入"
                ):
                    win.update(
                        semantic=None,
                        publish_semantic=False,
                        rejection="取出过程中夹爪收拢后持续移动，无法确认再次伸入",
                    )
                    if "取放方向待核实，已隔离有歧义的动作" not in record["issues"]:
                        record["issues"].append("取放方向待核实，已隔离有歧义的动作")
                if change == "close":
                    closed.add(side)


def reconcile(record):
    """Withhold disputed objects or motion semantics while preserving measurements."""
    from itertools import groupby

    _check_transfer_phases(record)

    def goal(t):
        return t.get("goal", "").strip().casefold() if t["status"] == "verified" else None

    for label, block in groupby(record["subtasks"], key=goal):
        rows = list(block)
        if not label or len(rows) < 2:
            continue
        objects = {(t.get("object") or "").strip().casefold() for t in rows}
        if len(objects) < 2:
            continue
        ids = {t["id"] for t in rows}
        reason = "连续同一目标的对象记录冲突，已隔离对象、完成条件和结果"
        if reason not in record["issues"]:
            record["issues"].append(reason)
        for t in rows:
            t.update(object=None, criterion=None, outcome="unknown")
            t.pop("verification", None)
            t["issues"].append(reason)
        for m in record["motions"]:
            if m["subtask_id"] in ids and m.get("semantic"):
                m.update(semantic=None, rejection="父任务对象不一致，无法确认动作的物体关系")

    for segment in record["motions"]:
        if not segment.get("semantic"):
            continue
        try:
            _check_action(segment, record["kind"])
        except ValueError as exc:
            segment.update(semantic=None, rejection=str(exc), publish_semantic=False)
            issue = "部分动作语义存在矛盾，已隔离相关语义"
            if issue not in record["issues"]:
                record["issues"].append(issue)

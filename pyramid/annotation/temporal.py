"""Coarse visual activity and separately verified fine movements on the original time axis."""

from __future__ import annotations

import json
import re

import numpy as np

from . import language as vl


def groups(segments, seconds):
    """Select the nearest event-window edge to each target time; never split a measurement."""
    end = [x["end_s"] for x in segments]
    start = segments[0]["start_s"]
    count = min(len(end), max(1, round((end[-1] - start) / seconds)))
    edges = [0]
    for target in np.linspace(start, end[-1], count + 1)[1:-1]:
        edge = int(np.argmin(np.abs(np.asarray(end) - target))) + 1
        if edges[-1] < edge < len(end):
            edges.append(edge)
    edges.append(len(end))
    return [segments[i:j] for i, j in zip(edges, edges[1:])]


def frames(a, b, n):
    return sorted(set(np.linspace(a, b, n, dtype=int).tolist()))


def visual_context(ep):
    if ep.dataset == "HiFi-UMI-2K":
        return (
            "头顶视角，左右手分别操作有黑白标记的白色夹爪，标记属于工具。"
            "手的动作指对应夹爪的操作。手持工具本身不代表接触目标。"
        )
    if ep.dataset == "egotouch":
        return (
            "第一视角，黑色手套是手的一部分。区分手套和手中物品，"
            "相机移动时请用背景判断设备是否真的移动。"
        )
    return "从操作者自身判断左右手。"


def check_finding(finding):
    if re.search(
        r"矛盾|无法确认|没有.{0,10}证据|未见.{0,12}证据|无.{0,6}证据|不符|无法判断|未参与.{0,5}却",
        finding,
    ):
        raise ValueError("视觉核验理由不足 " + finding)


def observations(segment):
    """Short non-directional cues. World-frame directions cannot be inferred from anchor axes."""
    m = segment["measurement"]
    if not m["valid"] or m["reference_frame"] != "episode_right_anchor":
        return ""
    cues = []
    for side, hand in m["hands"].items():
        if side not in ("left", "right"):
            continue
        actions = []
        if hand["distance_m"] >= 0.03:
            actions.append("有明显位移")
        if hand["rotation_deg"] >= 10:
            actions.append("有明显转动")
        grip = hand["gripper"]["change"]
        if grip in ("open", "close"):
            actions.append("夹口变大" if grip == "open" else "夹口变小")
        if actions:
            cues.append(("左" if side == "left" else "右") + "夹爪" + "、".join(actions))
    return ("同步实测为" + "，".join(cues) + "。开合不能证明抓到了物品。") if cues else ""


def check_goal(goal):
    value = (goal or "").strip().lower().rstrip("。.")
    if not value or re.match(
        r"unknown|none|n/a|未知|不明|无法|没有|未发生|未观察|未见|未看|不确定|无明确|无交互|未接触", value
    ):
        raise ValueError("未提出可核实的子任务目标")


def valid_object(ep, proposal):
    check_goal(proposal["goal"])
    vl.concise([proposal["goal"], proposal["object"], proposal["criterion"]])
    obj = proposal["object"].strip()
    if not obj or obj.lower() in {
        "未知",
        "unknown",
        "无法判断",
        "物品",
        "物体",
        "手",
        "左手",
        "右手",
        "双手",
        "夹爪",
    }:
        raise ValueError("缺少可辨认的目标物")
    if ep.dataset == "egotouch" and (
        "手套" in obj or re.search(r"(把|将|取出|移动|放入)手套", proposal["goal"])
    ):
        raise ValueError("穿戴的手套不能充当目标物")
    if re.search(r"[+-][XYZ]|\d+\s*(厘米|度|毫米|cm|mm|°)", proposal["goal"]):
        raise ValueError("阶段目标不能复述测量数值")


def label(ep, videos, segments, cfg, engines):
    gen, judge = engines
    tasks, log = [], []
    context = visual_context(ep)

    def ask(client, stage, text, points, form, attempt=0):
        images = [vl.sheets(videos, [p], cfg.sheet_width * 2)[0] for p in points]
        return vl.ask_logged(client, stage, text, images, form, points, log, attempt)

    parent_form = vl.schema(
        goal=vl.TEXT,
        object=vl.TEXT,
        criterion=vl.TEXT,
        outcome=vl.enum("unknown", "succeeded", "failed"),
    )
    parent_check = vl.schema(
        finding=vl.TEXT, goal_supported={"type": "boolean"}, outcome_supported={"type": "boolean"}
    )
    action_form = vl.motion_form(1, True)["properties"]["actions"]["items"]
    action_check = vl.schema(finding=vl.TEXT, actions_supported=vl.array({"type": "boolean"}, 1, 1))
    for block in groups(segments, cfg.phase_seconds):
        a, b = block[0]["start"], block[-1]["end"]
        sid = f"s{len(tasks) + 1:04d}"
        task = dict(
            id=sid,
            start=a,
            end=b,
            goal=None,
            object=None,
            criterion=None,
            outcome="unknown",
            status="rejected",
            issues=[],
        )
        tasks.append(task)
        for segment in block:
            segment.update(subtask_id=sid, semantic=None)
        feedback = ""
        for attempt in range(cfg.retries + 1):
            points = frames(a, b, 5 + attempt)
            try:
                proposal = ask(
                    gen,
                    "subtask",
                    f"这是连续视频片段，按时间正序。{context}请比较第一张和最后一张，哪只手或夹爪和哪个物体发生了什么可观察的交互？"
                    f"全片任务名 {ep.task[:220]} 只作物体名称参考。只描述本段看见的一次局部交互。"
                    "goal写一个短动作，区分接近、取出、放回和收手。object写可辨认的被操作物，不能把操作者身体或工具当成被操作的物品。"
                    "criterion写可在末帧核实的结束条件，outcome仅已明确完成才选succeeded，无法确认用unknown。"
                    + feedback,
                    points,
                    parent_form,
                    attempt,
                )
                valid_object(ep, proposal)
                proof = frames(a, b, 6)
                verdict = ask(
                    judge,
                    "verify_goal",
                    f"独立查看这些连续画面，按时间正序。{context}比较首末图，用中间过程确认交互。"
                    "先在finding写出具体对象起止状态的变化。对象和目标动作方向均可见时goal_supported为true，单独确认末图能否证明所述结果。"
                    "若只是相机运动、看不清物体、物体认错或方向相反，目标不成立。"
                    f"待核验 {json.dumps(proposal, ensure_ascii=False)}",
                    proof,
                    parent_check,
                    attempt,
                )
                if not verdict["goal_supported"]:
                    raise ValueError("子任务证据不足 " + verdict["finding"])
                check_finding(verdict["finding"])
                task.update(
                    proposal,
                    status="verified",
                    verification=verdict["finding"],
                    evidence_frames=sorted(set(points + proof)),
                )
                if not verdict["outcome_supported"]:
                    task["outcome"] = "unknown"
                break
            except Exception as exc:
                feedback = str(exc)[:160]
                log.append(dict(stage="retry_subtask", attempt=attempt, issue=feedback))
                feedback = "重新观察画面，前一次存在问题 " + feedback
        if task["status"] != "verified":
            task["issues"].append(feedback)
            for segment in block:
                segment["rejection"] = "父任务未通过视觉核验"
            continue

        for segment in block:
            start, end = segment["start"], segment["end"]
            cues = observations(segment)
            feedback = ""
            for attempt in range(cfg.retries + 1):
                points = frames(start, end, 4 + attempt)
                try:
                    action = ask(
                        gen,
                        "motion",
                        f"连续图像按时间正序。{context}本段属于{task['goal']}。{cues}"
                        "仅描述这几张图片中的一个短动作，不能把整个目标当作已完成。"
                        "relation描述起始时手与目标物的相对位置。left与right各填一个动作，无法判断的一侧填未知。"
                        "effect写此动作希望造成的局部变化。配合关系只依据两侧实际动作。"
                        "仅在看清接触时contact填visible，明确分离填none，否则填unknown。"
                        + feedback,
                        points,
                        action_form,
                        attempt,
                    )
                    vl.safe_text(action)
                    vl.check_direction(action, segment)
                    from .quality import _check_action

                    _check_action({**segment, "semantic": {"description": action}}, ep.kind)
                    proof = frames(start, end, 6)
                    verdict = ask(
                        judge,
                        "verify",
                        f"独立观察按时间排列的连续图片，比较第一张和最后一张。{context}{cues}"
                        "先在finding描述手和目标物的实际变化或错误。核验下面一个区间，核实左右手动作、物体、起始关系、意图、配合和接触。"
                        "所有断言均有画面或同步测量依据时actions_supported才填[true]，遮挡导致所述动作无法核实或手别不符填[false]。"
                        "visible需要看到接触，unknown不声称接触。"
                        f"待核验 {json.dumps(action, ensure_ascii=False)}",
                        proof,
                        action_check,
                        attempt,
                    )
                    if not verdict["actions_supported"][0]:
                        raise ValueError(verdict["finding"])
                    check_finding(verdict["finding"])
                    if action["contact"] == "visible" and re.search(
                        r"未接触|未见接触|无接触|没有接触", verdict["finding"]
                    ):
                        raise ValueError("声称接触但未观察到")
                    if any(
                        re.search(cn + "(?:夹爪|手).{0,4}未参与", verdict["finding"])
                        and action[side] not in ("未知", "保持静止")
                        for cn, side in (("左", "left"), ("右", "right"))
                    ):
                        raise ValueError("核验器指出该手未参与动作")
                    evidence = sorted(set(points + proof))
                    task["evidence_frames"] = sorted(set(task["evidence_frames"] + evidence))
                    segment.update(
                        semantic=dict(
                            evidence_frames=evidence,
                            status="verified",
                            source="vlm",
                            description=action,
                            verification=verdict["finding"],
                        )
                    )
                    segment.pop("rejection", None)
                    break
                except Exception as exc:
                    segment["rejection"] = str(exc)[:160]
                    feedback = "请重新观察，前一次存在问题 " + segment["rejection"]
                    log.append(
                        dict(
                            stage="retry_motion",
                            ids=[segment["id"]],
                            attempt=attempt,
                            issue=segment["rejection"],
                        )
                    )
    return tasks, log

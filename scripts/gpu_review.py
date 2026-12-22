"""Verify positive claims with new frame sampling. Only withhold labels, never add them."""

import json
import re
from pathlib import Path
from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor

from pyramid.annotation import driver, language as vl, geometry, temporal
from pyramid.annotation.config import Settings
from pyramid.storage import digest, save
from .gpu_batch import Pool


def exclude(record, task, reason):
    task["proposal"] = {k: task.get(k) for k in ("goal", "object", "criterion", "outcome")}
    task.update(
        goal=None, object=None, criterion=None, outcome="unknown", status="rejected", publish=False
    )
    task["issues"].append(reason)
    for s in record["motions"]:
        if s["subtask_id"] == task["id"]:
            s.update(semantic=None, publish_semantic=False, rejection="父任务未通过补充证据核验")
    if "存在未通过补充证据核验的子任务" not in record["issues"]:
        record["issues"].append("存在未通过补充证据核验的子任务")


def action_issue(s):
    a = s["semantic"]["description"]
    if a["left"] == a["right"] == "保持静止":
        return "双手静止片段不提供有效动作意图"
    if re.search(
        r"^(无动作|无变化|未知|未接触|未发生|无意图|unknown)", a["effect"].strip().lower()
    ):
        return "未说明有效动作意图"
    for side, h in s["measurement"]["hands"].items():
        if side not in ("left", "right"):
            continue
        direction = {"张开夹爪": "open", "闭合夹爪": "close"}.get(a[side])
        if direction and h["gripper"]["change"] != direction:
            return "夹爪开合动作没有同向实测变化"


def extra_frames(a, b):
    return sorted({a, b, *[round(a + (b - a) * t) for t in (0.12, 0.36, 0.64, 0.88)]})


def transfer_issue(t, finding):
    goal = t["goal"]
    # The hand can leave an appliance while the object remains inside.
    if re.search("放回|放入|放进", goal) and (
        not re.search("放回|放入|放进|置入|塞入|归位|放到|放置|装入", finding)
        or re.search("未见|未放|没有放|无法确认", finding)
    ):
        return "未证实物体被放入目标位置"
    if re.search("取出|移出|取下", goal) and (
        not re.search("取出|移出|取下|夹出|拿出|拿走|离开|移走", finding)
        or re.search("未见|没有取|未移|未取", finding)
        or not any(p in finding for p in (t["object"][-2:], "物品", "物体", "容器", "盒子", "餐盒"))
    ):
        return "未证实同一物体离开初始位置"
    if re.search("推回|拉开", goal) and re.search("未动|未移动|未见移动|位置未变|未发生", finding):
        return "目标物位移未获证实"


def review(ep, r, cfg, engine):
    if r["source_status"] != "pass" or not any(t["publish"] for t in r["subtasks"]):
        return
    e = geometry.load_evidence(ep, cfg, r["data_sha256"])
    if e.get("digest") != r["sidecar_sha256"]:
        raise ValueError("外部视频证据与原批次不符")
    ep = replace(ep, videos={**ep.videos, **driver.extra_cameras(ep, cfg, e)})
    videos = driver.videos_for(ep, cfg)
    if len(videos) != 1 or set(videos) != set(r["cameras"]):
        raise ValueError("预期原批次单主视角")
    context = temporal.visual_context(ep)

    def check(x, stage, prompt, form):
        ids = extra_frames(x["start"], x["end"])
        log = []
        images = [vl.sheets(videos, [i], 700)[0] for i in ids]
        try:
            answer = vl.ask_logged(engine, stage, context + prompt, images, form, ids, log, 0)
            temporal.check_finding(answer["finding"])
            return answer, ids, log
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            return {"error": str(exc)[:140]}, ids, log

    def inspect(t):
        try:
            temporal.valid_object(ep, t)
        except ValueError as exc:
            return {"error": str(exc)}, [], []
        claim = {k: t[k] for k in ("goal", "object", "criterion")}
        text = (
            "这些画面按时间递增。独立识别第一张和最后一张中目标物的位置，"
            "不要用描述填补看不见的内容。finding写清哪件物体移动了，是否可能只是手离开、视角移动、外壳打开或碰到固定部件。"
            "核实操作对象与方向，区分容器和内容物、把手和手持物。"
            "若声称取放，必须看见相同物体的转移。若声称推拉，检查被推拉物体是否真的移动。"
            "object_ok仅在目标物能辨认时为true，action_ok仅在本阶段可见所述动作或其明确进行过程时为true，"
            "end_ok仅当末帧明确满足结束条件才为true。待核实 "
            + json.dumps(claim, ensure_ascii=False)
        )
        flag = {"type": "boolean"}
        return check(
            t,
            "review_goal",
            text,
            vl.schema(finding=vl.TEXT, object_ok=flag, action_ok=flag, end_ok=flag),
        )

    def motion(s):
        issue = action_issue(s)
        if issue:
            return {"error": issue}, [], []
        desc = s["semantic"]["description"]
        prompt = (
            "独立比较短视频中的第一张和最后一张，用中间画面核实动作。"
            "finding写实际观察。确认手别、起始关系、动作方向和意图均与可见变化及同步测量一致才选supported为true。"
            "动作不存在、遮挡导致无法核实、手别相反、将打开和关闭弄反、声称接触却未见接触均选false。"
            "contact为unknown不代表触碰。"
            + temporal.observations(s)
            + "待验 "
            + json.dumps(desc, ensure_ascii=False)
        )
        return check(
            s, "review_action", prompt, vl.schema(finding=vl.TEXT, supported={"type": "boolean"})
        )

    with ThreadPoolExecutor(2) as pool:
        tasks = [t for t in r["subtasks"] if t["publish"]]
        for task, (decision, ids, log) in zip(tasks, pool.map(inspect, tasks)):
            r["inference"].extend(log)
            if not decision.get("object_ok") or not decision.get("action_ok"):
                exclude(r, task, decision.get("error") or "子任务证据不足 " + decision["finding"])
                continue
            issue = transfer_issue(task, decision["finding"])
            if issue:
                exclude(r, task, issue)
                continue
            task["review"] = decision["finding"]
            task["evidence_frames"] = sorted(set(task["evidence_frames"] + ids))
            if task["outcome"] == "succeeded" and not decision["end_ok"]:
                task["outcome"] = "unknown"
        parents = {t["id"]: t for t in tasks if t["publish"]}
        actions = [s for s in r["motions"] if s["publish_semantic"] and s["subtask_id"] in parents]
        for seg, (decision, ids, log) in zip(actions, pool.map(motion, actions)):
            r["inference"].extend(log)
            if not decision.get("supported"):
                seg.update(
                    semantic=None,
                    publish_semantic=False,
                    rejection=decision.get("error") or decision["finding"],
                )
                continue
            t = parents[seg["subtask_id"]]
            sem = seg["semantic"]
            sem["review"] = decision["finding"]
            sem["evidence_frames"] = sorted(set(sem["evidence_frames"] + ids))
            t["evidence_frames"] = sorted(set(t["evidence_frames"] + ids))
    if engine.interrupted.is_set():
        raise RuntimeError("核验服务中断，保留上次结果")


def main():
    cfg = Settings.load("configs/gpu.json")
    root = Path("workspace").resolve()
    judge = Pool(cfg.judge_endpoint, cfg.judge_model, cfg.timeout, root / "gpu/responses")
    prior = json.loads((root / "annotations/current.json").read_bytes())
    summary = json.loads((root / "annotations/runs" / prior["token"] / "summary.json").read_bytes())
    from_parent = bool(summary.get("parent"))
    if from_parent:
        prior = summary["parent"]
        if not re.fullmatch(r"\d{8}-\d{6}-[a-f0-9]{7}", prior["token"]):
            raise ValueError("上游批次号无效")
        summary = json.loads(
            (root / "annotations/runs" / prior["token"] / "summary.json").read_bytes()
        )
    if (
        summary["judge_digest"] != judge.digest
        or summary.get("parent")
        or not summary["config"].get("phase_seconds")
    ):
        raise ValueError("仅复审使用同一核验模型的原始阶段标注批次")
    r = driver.recheck(
        root, review=lambda ep, record: review(ep, record, cfg, judge), from_parent=from_parent
    )
    save(
        root / "gpu" / (r["token"] + ".json"),
        dict(parent=prior, judge=judge.meta, review_script_sha256=digest(Path(__file__))),
    )
    print(r["token"], r["totals"])


if __name__ == "__main__":
    main()

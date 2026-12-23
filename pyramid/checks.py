"""Profile checks. A review item cannot enter the default usable manifest."""

from __future__ import annotations

import sys
from pathlib import Path

import av
import numpy as np

from .contract import inspect_contract
from .storage import read_unit, save
from .umi import ACTION, GRIP, STATE, TARGET, _mask, audit_actions


def legacy(root, qa_dir, kind):
    """Optional local compliance bridge. Pure video has no robot action contract."""
    if not qa_dir or kind == "ego":
        return None
    # Never import code from a dataset. Only an explicitly selected QA installation.
    sys.path.insert(0, str(qa_dir.resolve()))
    try:
        from core.anomalies.dataset.format import run_compliance

        if not Path(sys.modules["core"].__file__).resolve().is_relative_to(qa_dir.resolve()):
            raise RuntimeError("已加载的质检模块与指定安装目录不一致")
        return run_compliance(str(root)).to_dict()
    finally:
        sys.path.pop(0)


def inspect_video(file, ep):
    """Full-stream decode, PTS, dark-run and long identical thumbnail runs."""
    count = dark_run = same_run = max_dark = max_same = 0
    old = None
    times = []
    with av.open(str(file)) as c:
        expected = c.streams.video[0].frames
        for fr in c.decode(video=0):
            times.append(float(fr.time) if fr.time is not None else np.nan)
            y = fr.reformat(width=96, height=54, format="gray").to_ndarray().astype("float32")
            dark_run = dark_run + 1 if np.mean(y) < 8 and np.std(y) < 4 else 0
            if old is not None and np.mean(abs(y - old)) < 0.3:
                same_run += 1
            else:
                old = y
                same_run = 0
            max_dark, max_same = max(dark_run, max_dark), max(same_run, max_same)
            count += 1
    t = np.asarray(times)
    valid = (
        count == len(ep.timestamps)
        and (not expected or expected == count)
        and np.isfinite(t).all()
        and (np.diff(t) > 0).all()
    )
    drift = float(abs((t - t[0]) - ep.timestamps).max()) if valid else None
    return dict(
        frames=count,
        container_frames=expected,
        valid=bool(valid),
        max_drift_s=drift,
        dark_frames=max_dark,
        static_transitions=max_same,
    )


def check(root, qa_dir=None, *, persist=True):
    ep = read_unit(root)
    items = []

    def add(code, label, level, detail, **metrics):
        items.append(dict(code=code, label=label, status=level, detail=detail, metrics=metrics))

    n = len(ep.timestamps)
    add("storage", "格式与文件完整性", "pass", f"磁盘回读并验证校验和、任务索引、列宽及 {n} 帧数据")

    def record_contract(result, code, label, filename):
        if persist:
            save(root / filename, result)
        level = "fail" if result["n_fail"] else ("review" if result["n_warn"] else "pass")
        add(
            code,
            label,
            level,
            f"{len(result['checked_groups'])} 组检查，{result['n_fail']} 个错误，{result['n_warn']} 个警告"
            + "".join(" · " + x["code"] for x in result["findings"][:3]),
            groups=result["checked_groups"],
            failed_groups=[f.get("group") for f in result["findings"] if f.get("group")],
            urdf=result.get("urdf"),
        )

    if ep.kind != "ego":
        record_contract(inspect_contract(root), "format", "内置格式合规", "contract.json")
        if qa_dir:
            record_contract(legacy(root, qa_dir, ep.kind), "legacy", "外部附加检查", "external-contract.json")
    else:
        add(
            "ego_schema",
            "纯视频字段",
            "pass" if not ep.signals and ep.videos else "fail",
            "Ego 扩展格式，仅保留视频、时间和任务",
        )
    t = ep.timestamps
    dt = np.diff(t)
    step = 1 / ep.fps
    badtime = np.flatnonzero(dt <= 0)
    jumps = np.flatnonzero(abs(dt - step) > step * 0.5)
    level = (
        "fail"
        if len(badtime) or n < 2
        else ("review" if len(jumps) or abs(t[0]) > step / 2 else "pass")
    )
    add(
        "time",
        "时间戳与帧间隔",
        level,
        f"{ep.fps:g} Hz，非单调 {len(badtime)} 处，异常间隔 {len(jumps)} 处",
        frames=jumps[:25].tolist(),
    )
    if ep.kind != "ego":
        add("numeric", "信号有效性", "pass", f"{len(ep.signals)} 列已验证长度及非有限值")
    for cam, video in ep.videos.items():
        v = inspect_video(video, ep)
        drift = v["max_drift_s"]
        level = (
            "fail"
            if not v["valid"] or drift > step
            else ("review" if drift > step * 0.5 else "pass")
        )
        add(
            "video_" + cam,
            "视频解码与同步",
            level,
            f"{cam} · 解码 {v['frames']} 帧，"
            + (
                f"最大偏差 {1000 * drift:.2f} ms" if drift is not None else "帧数或视频时间轴不匹配"
            ),
            **v,
        )
        dark = v["dark_frames"]
        still = v["static_transitions"]
        add(
            "image_" + cam,
            "连续黑屏与静帧",
            "review" if dark >= ep.fps * 0.5 or still >= ep.fps else "pass",
            f"最长黑屏 {dark} 帧，近似冻结 {still / ep.fps:.2f} 秒",
            dark=dark,
            still=still,
        )
    if ep.kind == "ego":
        add(
            "caption",
            "任务文本",
            "pass" if ep.task else "skip",
            "保留上游文本，未进行语义推断" if ep.task else "未提供任务文本",
        )
    if ep.kind == "umi":
        f = ep.meta["frame"]
        ok = f.get("status") == "verified" and f.get("scope") == "episode_right_anchor"
        if ok:
            x = f["position_roundtrip_m"]
            a = f["rotation_roundtrip_deg"]
            vec = ep.signals[STATE][f["anchor_index"], 7:14]
            valid = (
                x < 1e-5
                and a < 0.001
                and np.linalg.norm(vec[:3]) < 1e-5
                and abs(abs(vec[-1]) - 1) < 1e-5
            )
            add(
                "basis",
                "工具轴与双手参考系",
                "pass" if valid else "fail",
                f"首个有效右手为锚点，往返最大误差 {x:.2g} m / {a:.2g}°",
                max_m=x,
                max_deg=a,
            )
        else:
            add("basis", "工具轴与双手参考系", "review", f.get("note", "缺少标定依据，保留原值"))
        valid = _mask(ep.signals, STATE)
        errors = []
        for k in (STATE, ACTION):
            if k in ep.signals:
                q = ep.signals[k][_mask(ep.signals, k)].reshape(-1, 7)[:, 3:]
                if q.size:
                    errors.append(float(np.max(abs(np.linalg.norm(q, axis=1) - 1))))
        worst = max(errors, default=1)
        add(
            "rotation",
            "单位四元数与有效帧",
            "fail"
            if worst > 1e-3 or not valid.any()
            else ("review" if valid.mean() < 0.95 else "pass"),
            f"有效状态 {int(valid.sum())} / {n} 帧，模长最大偏差 {worst:.2g}",
        )
        audit = audit_actions(ep.signals, ep.meta.get("action_semantics"))
        add(
            "target",
            "末端动作与后继状态",
            {"passed": "pass", "failed": "fail", "not_tested": "review"}[audit["status"]],
            f"{audit['pairs']} 对有效相邻帧，阈值 1 mm / 0.1°"
            if audit["pairs"]
            else "无有效相邻帧或动作，未检查",
            **audit,
        )
        p = ep.signals[STATE].reshape(n, -1, 7)[:, :, :3]
        m = valid[1:] & valid[:-1]
        speeds = np.linalg.norm(np.diff(p, axis=0), axis=2) / np.maximum(dt[:, None], 1e-9)
        spikes = np.flatnonzero(m & (speeds.max(axis=1) > 4))
        add(
            "motion",
            "末端平移突变",
            "review" if len(spikes) else ("pass" if m.any() else "skip"),
            f"相邻有效帧速度超过 4 m/s 共 {len(spikes)} 处",
            frames=spikes[:25].tolist(),
        )
    if ep.kind in ("robot", "sim"):
        st = ep.signals["observation.state.joint_position"]
        act = ep.signals["action.joint_position"]
        if st.shape != act.shape:
            raise ValueError("关节状态和动作维数不匹配")
        verified = ep.meta.get("unit_verified", True) and ep.meta.get("joint_unit") == "rad"
        add(
            "joint",
            "关节字段与单位",
            "pass" if verified else "review",
            f"{st.shape[1]} 个关节 · {ep.meta.get('joint_unit', '未知')}"
            + ("" if verified else "，源单位需要确认"),
        )
        frozen = np.max(abs(np.diff(act, axis=0)), axis=1) < 1e-7
        run = np.diff(np.flatnonzero(np.r_[True, ~frozen, True])).max() - 1
        add(
            "freeze",
            "关节指令冻结",
            "review" if run >= ep.fps else "pass",
            f"最长连续不变 {run / ep.fps:.2f} 秒",
        )
        jump = np.max(abs(np.diff(st, axis=0)), axis=1)
        med = float(np.median(jump)) if len(jump) else 0.0
        gate = max(
            12 * med,
            med + 12 * float(np.median(abs(jump - med))) if len(jump) else 0.0,
            0.3 if verified else 0.0,
        )
        events = np.flatnonzero(jump > gate)
        add(
            "jumps",
            "关节位置突变",
            "review" if len(events) else "pass",
            f"最大步长 {jump.max(initial=0):.3g}，复核阈值 {gate:.3g}",
            frames=events[:25].tolist(),
        )
        excess = []
        g = ep.meta.get("gripper", {})
        if g.get("range") and all(k in ep.signals for k in (GRIP, TARGET)):
            lo, hi = sorted(g["range"])
            for k in (GRIP, TARGET):
                x = ep.signals[k]
                excess.extend(
                    np.flatnonzero(np.any((x < lo - 1e-5) | (x > hi + 1e-5), axis=1)).tolist()
                )
            add(
                "gripper",
                "夹爪范围",
                "review" if excess else "pass",
                f"声明范围 [{lo:g}, {hi:g}]，{len(set(excess))} 帧越界，保留原值",
                frames=sorted(set(excess))[:25],
            )
        else:
            add("gripper", "夹爪范围", "skip", "缺少可信的范围或夹爪数据")
        add(
            "task",
            "任务文本",
            "pass" if ep.task.strip() else "review",
            "已关联任务索引" if ep.task else "未标注任务",
        )
    levels = {i["status"] for i in items}
    status = next(x for x in ("fail", "review", "pass") if x in levels)
    report = {
        "id": f"{ep.kind}/{ep.dataset}/{ep.key}",
        "status": status,
        "profile": ep.kind,
        "checks": items,
    }
    if persist:
        save(root / "quality.json", report)
    return ep, report

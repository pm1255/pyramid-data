from types import SimpleNamespace
import pytest
import numpy as np

from pyramid.annotation import language as vl, temporal
from pyramid.annotation.config import Settings


class Responses:
    def __init__(self, model, answers):
        self.model = model
        self.answers = iter(answers)
        self.prompts = []

    def ask(self, text, images, form):
        self.prompts.append(text)
        assert 2 <= len(images) <= 6
        return next(self.answers)


def example(obj="餐盒", goal_check=True, verdict="右手向餐盒接近", active=True):
    ep = SimpleNamespace(dataset="egotouch", kind="ego", task="测试任务名")
    videos = {"main": [np.zeros((25, 34, 3), dtype=np.uint8) for _ in range(12)]}
    seg = [
        dict(
            id="m00001",
            start=0,
            end=11,
            start_s=0,
            end_s=0.55,
            measurement=dict(valid=False, hands={}),
        )
    ]
    p = dict(goal="靠近餐盒", object=obj, criterion="右手接近餐盒", outcome="succeeded")
    m = dict(
        relation="右手位于餐盒前",
        left="未知",
        right="靠近",
        coordination="右手主导",
        effect="准备拿餐盒",
        contact="none",
    )
    v = dict(goal_supported=goal_check, outcome_supported=False, finding="手与餐盒距离变小")
    j = dict(finding=verdict, actions_supported=[active])
    gen, judge = Responses("first", [p, m]), Responses("second", [v, j])
    tasks, log = vl.label(
        ep, videos, seg, Settings(phase_seconds=4, sheet_width=128, retries=0), (gen, judge)
    )
    assert all(ep.task not in t for t in judge.prompts)
    return tasks[0], seg[0], log


def test_parent_independent_and_evidence():
    t, s, log = example()
    assert t["status"] == "verified" and t["outcome"] == "unknown"
    assert set(s["semantic"]["evidence_frames"]) <= set(t["evidence_frames"])
    assert [r["stage"] for r in log] == ["subtask", "verify_goal", "motion", "verify"]
    assert [r["model"] for r in log] == ["first", "second", "first", "second"]


@pytest.mark.parametrize("params", [dict(obj="手套"), dict(goal_check=False), dict(obj="未知")])
def test_no_actions_from_rejected_parent(params):
    t, s, log = example(**params)
    assert t["status"] == "rejected" and not t["goal"]
    assert s["semantic"] is None and s["rejection"]
    assert not any(item["stage"] == "motion" for item in log)


@pytest.mark.parametrize(
    "params", [dict(active=False), dict(verdict="画面与动作矛盾"), dict(verdict="未见靠近证据")]
)
def test_contradictory_review_never_publishes(params):
    t, s, log = example(**params)
    assert t["status"] == "verified" and s["semantic"] is None
    assert "rejection" in s


def test_groups_are_aligned_to_real_intervals():
    data = [
        dict(start_s=a, end_s=b)
        for a, b in zip([0.0, 0.4, 3.9, 5.0, 8.0, 9.0], [0.4, 3.9, 5.0, 8.0, 9.0, 12.0])
    ]
    groups = temporal.groups(data, 4.0)
    assert [g[-1]["end_s"] for g in groups] == [3.9, 8.0, 12.0]
    assert sum(groups, []) == data
    for bad in [True, -2, float("nan"), 0.3, 10]:
        with pytest.raises(ValueError):
            Settings(phase_seconds=bad)
    assert temporal.frames(20, 21, 6) == [20, 21]


def test_motion_cues_never_treat_local_frame_as_world_axes():
    m = dict(
        valid=True,
        reference_frame="episode_right_anchor",
        hands={"right": dict(distance_m=0.1, rotation_deg=12.0, gripper=dict(change="close"))},
    )
    text = temporal.observations(dict(measurement=m))
    assert "右夹爪" in text and "夹口变小" in text and "有明显位移" in text
    m["reference_frame"] = "source_native"
    assert not temporal.observations(dict(measurement=m))


@pytest.mark.parametrize(
    "value", ["unknown", " UNKNOWN ", "未知", "未观察到夹爪接触", "无明确目标", "未发生交互"]
)
def test_negative_goal_excluded(value):
    with pytest.raises(ValueError):
        temporal.check_goal(value)


def test_review_can_withhold_motion_but_never_overwrite_measurements():
    from scripts.gpu_review import action_issue, exclude, transfer_issue

    a = {"left": "未知", "right": "张开夹爪", "effect": "释放目标"}
    movement = {"hands": {"right": {"gripper": {"change": "stable"}}}}
    seg = {
        "id": "m",
        "subtask_id": "s",
        "semantic": {"description": a},
        "publish_semantic": True,
        "measurement": movement,
    }
    assert action_issue(seg)
    movement["hands"]["right"]["gripper"]["change"] = "open"
    assert not action_issue(seg)
    t = {"id": "s", "goal": "取出", "object": "杯子", "issues": []}
    assert transfer_issue(t, "手从储物柜中移出")
    assert not transfer_issue(t, "夹爪取出杯子")
    t["goal"] = "放回"
    assert transfer_issue(t, "开门，未见物体被放入或取出")
    assert not transfer_issue(t, "手将杯子放入柜内")
    r = {"motions": [seg], "issues": []}
    exclude(r, t, "不足")
    assert not t["publish"] and not seg["publish_semantic"] and not seg["semantic"]
    assert seg["measurement"] == movement


def test_review_scalars_are_strict():
    import json
    from scripts.gpu_batch import WorkerClient

    form = vl.schema(
        finding=vl.TEXT,
        object_ok={"type": "boolean"},
        action_ok={"type": "boolean"},
        end_ok={"type": "boolean"},
    )
    raw = dict(finding="物体未离开", object_ok="true", action_ok="false", end_ok="false")
    parsed = vl.validate(WorkerClient.parse_message(json.dumps(raw)), form)
    assert parsed["object_ok"] is True and parsed["action_ok"] is False
    raw["end_ok"] = "yes"
    with pytest.raises(ValueError):
        vl.validate(WorkerClient.parse_message(json.dumps(raw)), form)


def test_transfer_conflict_only_blocks_post_close_reach():
    from pyramid.annotation.quality import _check_transfer_phases

    task = dict(
        id="p",
        status="verified",
        goal="取出",
        object="可重复使用容器",
        review="容器已被取出",
        verification="夹爪移动容器",
        issues=[],
    )

    def item(change):
        return dict(
            subtask_id="p",
            measurement=dict(
                valid=True, hands={"right": dict(gripper={"change": change}, distance_m=0.05)}
            ),
            semantic={"description": {"right": "伸入"}},
            publish_semantic=True,
        )

    segments = [item(x) for x in ("stable", "close", "stable", "open", "stable")]
    record = dict(kind="umi", subtasks=[task], motions=segments, issues=[])
    _check_transfer_phases(record)
    assert [s["publish_semantic"] for s in segments] == [True, True, False, True, True]
    assert task["object"] == "容器"
    assert segments[2]["measurement"]["valid"] and not segments[2]["semantic"]

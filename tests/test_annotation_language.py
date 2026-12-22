"""Offline visual-language generation, evidence review and bounded retry tests."""

import base64
import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from pyramid.annotation import language as lang
from pyramid.annotation.config import Settings


def scene(size=3, *, cameras=1):
    """Small fake RGB video with identifiable camera and timeline."""
    timestamps = np.arange(size * 8 + 1) / 20
    ep = SimpleNamespace(task="把红色积木移到盘里", timestamps=timestamps)
    videos = {
        f"camera_{c}": [
            np.full((18, 28, 3), (40 + 60 * c, i % 256, 95), np.uint8)
            for i in range(len(timestamps))
        ]
        for c in range(cameras)
    }
    spans = [
        {
            "id": f"m{i:05d}",
            "start": i * 8,
            "end": (i + 1) * 8,
            "measurement": {"valid": True, "text": f"原始手部测量第{i}项"},
        }
        for i in range(size)
    ]
    return ep, videos, spans


def plan(*ends, outcome="succeeded"):
    return {
        "steps": [
            dict(
                last_event=i,
                goal=f"移动积木至位置{i}",
                object="红色积木",
                criterion="积木在盘内",
                outcome=outcome,
            )
            for i in ends
        ]
    }


def action(**fields):
    row = dict(
        relation="手在物体上方",
        left="靠近",
        right="保持不动",
        effect="将积木移入盘中",
        coordination="左手主导",
        contact="unknown",
    )
    return {**row, **fields}


def actions(n, **fields):
    return {"actions": [action(**fields) for _ in range(n)]}


def verdict(*success, goal=True, outcome=True, finding="画面与描述一致"):
    return dict(
        goal_supported=goal,
        outcome_supported=outcome,
        actions_supported=list(success),
        finding=finding,
    )


class FakeClient:
    """Record prompts and real encoded contact sheets, never connect to a service."""

    def __init__(self, name, *answers):
        self.model = name
        self.answers = list(answers)
        self.calls = []

    def ask(self, text, images, form):
        prop = form["properties"]
        field = next(k for k in ("steps", "actions", "actions_supported") if k in prop)
        size = prop[field]["maxItems"]
        self.calls.append((field, size, text, images))
        if self.answers:
            response = self.answers.pop(0)
            if isinstance(response, Exception):
                raise response
            return response
        if field == "steps":
            return plan(size)
        if field == "actions":
            return actions(size)
        return verdict(*([True] * size))


def run(data, generator, judge, retries=1):
    ep, videos, spans = data
    result = lang.label(ep, videos, spans, Settings(retries=retries), (generator, judge))
    json.dumps([*result, spans], ensure_ascii=False, allow_nan=False)
    return result


def test_long_video_chunking_keeps_nested_coverage_and_evidence():
    data = scene(23, cameras=2)
    ep, _, spans = data
    gen, judge = FakeClient("gen"), FakeClient("judge")
    tasks, log = run(data, gen, judge)
    assert [(t["start"], t["end"]) for t in tasks] == [(0, 80), (80, 160), (160, 184)]
    assert len({task["id"] for task in tasks}) == 3
    assert all(t["status"] == "verified" and t["outcome"] == "succeeded" for t in tasks)
    assert [count for field, count, *_ in gen.calls if field == "steps"] == [10, 10, 3]
    assert [count for field, count, *_ in gen.calls if field == "actions"] == [
        5,
        5,
        5,
        5,
        3,
    ]
    assert [count for _, count, *_ in judge.calls] == [5, 5, 5, 5, 3]
    for row in spans:
        parent = next(t for t in tasks if t["id"] == row["subtask_id"])
        assert parent["start"] <= row["start"] < row["end"] <= parent["end"]
        evidence = row["semantic"]["evidence_frames"]
        assert evidence[0] == row["start"] and evidence[-1] == row["end"]
        assert row["semantic"]["status"] == "verified"
    assert tasks[-1]["end"] == len(ep.timestamps) - 1
    for row in log:
        assert row["model"] == ("judge" if row["stage"] == "verify" else "gen")
        assert row["frames"] == sorted(set(row["frames"]))
        assert len(row["prompt_sha256"]) == 64
    # Real JPEG sheets were supplied to both clients, once per view.
    for client in (gen, judge):
        _, _, prompt, images = client.calls[0]
        assert len(images) == 2 and ep.task in prompt
        for encoded in images:
            arr = np.frombuffer(base64.b64decode(encoded, validate=True), dtype=np.uint8)
            rgb = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            assert rgb is not None and rgb.ndim == 3 and rgb.shape[2] == 3


def test_partial_rejection_retries_only_disputed_span_with_whole_parent_as_proof():
    data = scene(3)
    spans = data[2]
    gen = FakeClient("gen", plan(3), actions(3, effect="移向盘子"), actions(1, effect="松开方块"))
    judge = FakeClient(
        "judge", verdict(True, False, True, finding="中间片段方向错误"), verdict(True)
    )
    tasks, log = run(data, gen, judge)
    assert [count for k, count, *_ in gen.calls if k == "actions"] == [3, 1]
    assert [s["semantic"]["description"]["effect"] for s in spans] == [
        "移向盘子",
        "松开方块",
        "移向盘子",
    ]
    assert all("rejection" not in s for s in spans)
    assert len(tasks) == 1 and tasks[0]["status"] == "verified"
    assert "中间片段方向错误" in gen.calls[-1][2]
    assert "原始手部测量第1项" in gen.calls[-1][2]
    assert "原始手部测量第0项" not in gen.calls[-1][2]
    retry = next(e for e in log if e["stage"] == "motion" and e["attempt"] == 1)
    proof = next(e for e in log if e["stage"] == "verify" and e["attempt"] == 1)
    assert min(retry["frames"]) == 8 and max(retry["frames"]) == 16
    assert {0, 24, *retry["frames"]} <= set(proof["frames"])


def test_failed_action_never_inherits_neighbor_and_unclear_outcome_stays_unknown():
    data = scene(3)
    gen = FakeClient("gen")
    judge = FakeClient(
        "judge",
        verdict(True, False, True, outcome=False),
        verdict(False, finding="被遮挡，动作未核实"),
    )
    tasks, _ = run(data, gen, judge)
    assert tasks[0]["outcome"] == "unknown"
    left, middle, right = data[2]
    assert left["semantic"] and right["semantic"]
    assert middle["semantic"] is None and middle["rejection"]
    assert len(judge.calls) == 2


def test_multiple_plans_one_rejected_goal_is_isolated_from_next():
    data = scene(4)
    gen = FakeClient("gen", plan(2, 4))
    judge = FakeClient("judge", verdict(True, True, goal=False), verdict(True, True))
    tasks, _ = run(data, gen, judge, retries=0)
    bad, good = tasks
    assert bad["status"] == "rejected" and bad["outcome"] == "unknown"
    assert all(bad[k] is None for k in ("goal", "object", "criterion"))
    assert bad["proposal"]["goal"] and bad["issues"]
    assert good["status"] == "verified"
    assert all(s["semantic"] is None for s in data[2][:2])
    assert all(s["semantic"] is not None for s in data[2][2:])


@pytest.mark.parametrize(
    "invalid",
    [
        plan(1),
        plan(2, 2),
        plan(3, 2),
        plan(4),
        plan(True, 3),
        {"steps": []},
        {"steps": [{**plan(3)["steps"][0], "extra": True}]},
    ],
)
def test_invalid_plan_cannot_publish_or_trigger_motion(invalid):
    data = scene(3)
    gen = FakeClient("gen", invalid, invalid)
    judge = FakeClient("judge")
    tasks, log = run(data, gen, judge)
    assert len(gen.calls) == 2 and not judge.calls
    assert all(call[0] == "steps" for call in gen.calls)
    assert tasks[0]["status"] == "rejected" and not tasks[0]["goal"]
    assert all(s["semantic"] is None for s in data[2])
    assert len([e for e in log if e["stage"] == "retry_subtask"]) == 2


def test_collapsed_plan_failure_does_not_lose_later_groups():
    data = scene(11)
    gen = FakeClient("gen", TimeoutError("unavailable"), plan(1))
    judge = FakeClient("judge")
    tasks, log = run(data, gen, judge, retries=0)
    assert [t["status"] for t in tasks] == ["rejected", "verified"]
    assert all(s["semantic"] is None for s in data[2][:-1])
    assert data[2][-1]["semantic"]["status"] == "verified"
    assert any(e.get("error") == "unavailable" for e in log)


@pytest.mark.parametrize(
    "reply",
    [
        actions(1),
        actions(2, effect="移动 17 cm"),
        actions(2, left="转动 90°"),
        actions(2, effect="无法判断"),
        actions(2, contact="confirmed"),
        actions(2, left=" "),
    ],
)
def test_bad_motion_response_is_not_publishable_even_if_client_approves(reply):
    data = scene(2)
    gen = FakeClient("gen", plan(2), reply)
    judge = FakeClient("judge")
    run(data, gen, judge, retries=0)
    assert all(s["semantic"] is None and s["rejection"] for s in data[2])


@pytest.mark.parametrize(("measured", "text"), [("open", "闭合夹爪"), ("close", "张开夹爪")])
def test_measured_gripper_direction_overrides_unsupported_visual_suggestion(measured, text):
    data = scene(2)
    data[2][0]["measurement"]["hands"] = {"right": {"gripper": {"change": measured}}}
    gen = FakeClient("gen", plan(2), actions(2, right=text))
    judge = FakeClient("judge")
    run(data, gen, judge, retries=0)
    assert data[2][0]["semantic"] is None and "夹爪" in data[2][0]["rejection"]
    assert data[2][1]["semantic"]["status"] == "verified"


@pytest.mark.parametrize(
    "reply",
    [
        verdict(True, True, goal=False),
        verdict(True),
        verdict(True, 1),
        ConnectionRefusedError("offline"),
        TimeoutError("timeout"),
    ],
)
def test_unavailable_or_malformed_judge_is_fail_closed(reply):
    data = scene(2)
    gen = FakeClient("gen")
    judge = FakeClient("judge", reply, reply)
    tasks, _ = run(data, gen, judge)
    assert len(judge.calls) == 2
    assert tasks[0]["status"] == "rejected" and tasks[0]["goal"] is None
    assert all(s["semantic"] is None for s in data[2])


def test_offline_without_engine_or_without_video():
    data = scene(2)
    tasks, log = run(data, None, None)
    assert not log and tasks[0]["status"] == "unavailable" and tasks[0]["issues"]
    client = FakeClient("never-called")
    data = scene(2, cameras=0)
    tasks, log = run(data, client, client)
    assert not log and not client.calls and tasks[0]["status"] == "unavailable"
    assert all(s["semantic"] is None for s in data[2])


def test_disconnected_model_probe(monkeypatch):
    def offline(*_args, **_kwargs):
        raise ConnectionRefusedError("offline")

    monkeypatch.setattr(lang, "request", offline)
    assert lang.clients(Settings(mode="off")) == (None, None)
    assert lang.clients(Settings(mode="auto")) == (None, None)
    with pytest.raises(RuntimeError):
        lang.clients(Settings(mode="required"))


@pytest.mark.parametrize("which", ["first", "last", "timeout"])
def test_one_disputed_review_batch_blocks_whole_parent(which):
    data = scene(7)
    judge = FakeClient(
        "judge",
        verdict(*([True] * 5), goal=which != "first"),
        TimeoutError("disconnected")
        if which == "timeout"
        else verdict(True, True, goal=which != "last"),
    )
    tasks, _ = run(data, FakeClient("gen"), judge, retries=0)
    assert len(judge.calls) == 2
    (parent,) = tasks
    assert parent["status"] == "rejected" and parent["issues"]
    assert parent["goal"] is None and parent["outcome"] == "unknown"
    assert all(s["semantic"] is None and s["rejection"] for s in data[2])


def test_successful_batched_review_preserves_all_contributing_evidence_frames():
    data = scene(8)
    judge = FakeClient("judge", verdict(*([True] * 5), outcome=False), verdict(True, True, True))
    tasks, log = run(data, FakeClient("gen"), judge, retries=0)
    evidence = {p for r in log if r["stage"] == "verify" for p in r["frames"]}
    assert tasks[0]["evidence_frames"] == sorted(evidence)
    assert tasks[0]["outcome"] == "unknown"
    assert all(span["semantic"] for span in data[2])


def test_plan_recovers_from_disconnection_then_successfully_checks_motion():
    data = scene(2)
    data[2][0]["measurement"] = {"valid": False, "text": "不可用的错误读数"}
    gen = FakeClient("gen", ConnectionResetError("network interrupted"), plan(2), actions(2))
    judge = FakeClient("judge")
    tasks, log = run(data, gen, judge)
    assert tasks[0]["status"] == "verified"
    assert [r["attempt"] for r in log if r["stage"] == "subtask"] == [0, 1]
    assert all("不可用的错误读数" not in text for _, _, text, _ in gen.calls + judge.calls)
    assert all("仅以画面为准" in text for _, _, text, _ in gen.calls + judge.calls)
    assert all(span["semantic"] for span in data[2])


@pytest.mark.parametrize(
    "endpoint",
    ["http://127.0.0.1:11563/api/chat", "http://127.0.0.1:8080/v1/chat/completions"],
)
def test_local_model_protocols_send_jpeg_and_require_schema(monkeypatch, endpoint):
    calls = []

    def request(url, body, timeout):
        calls.append((url, body, timeout))
        msg = {"content": json.dumps(plan(1) if len(calls) == 1 else dict(steps=[]))}
        if url.endswith("/api/chat"):
            return {"message": msg}
        return {"choices": [{"message": msg}]}

    monkeypatch.setattr(lang, "request", request)
    client = lang.Client(endpoint, "test-local-model", 42)
    _, videos, _ = scene(1)
    imgs = lang.sheets(videos, [0, 4, 8])
    form = lang.plan_form(1)
    assert client.ask("识别片段", imgs, form) == plan(1)
    url, body, timeout = calls[0]
    assert url == endpoint and timeout == 42
    message = body["messages"][-1]
    if client.ollama:
        assert body["format"] == form and message["images"] == imgs
    else:
        assert body["response_format"]["json_schema"]["schema"] == form
        assert message["content"][1]["image_url"]["url"] == "data:image/jpeg;base64," + imgs[0]
    with pytest.raises(ValueError):
        client.ask("识别片段", imgs, form)


@pytest.mark.parametrize(
    "change",
    [
        {"left": "左手"},
        {"left": "未知", "right": "未知"},
        {"effect": "柜门关闭，柜门关闭，柜门关闭。"},
        {"relation": "未知"},
        {"coordination": "放物品，柜门关闭" * 15},
    ],
)
def test_repeated_or_unspecified_motion_is_rejected(change):
    data = scene(1)
    run(data, FakeClient("gen", plan(1), actions(1, **change)), FakeClient("judge"), retries=0)
    assert data[2][0]["semantic"] is None and data[2][0]["rejection"]


def test_controlled_action_schema_and_shorter_context():
    ep, video, spans = scene(12)
    cfg = Settings(action_vocabulary=True, group_windows=5)
    gen = FakeClient("gen")
    tasks, _ = lang.label(ep, video, spans, cfg, (gen, FakeClient("judge")))
    assert [t["end"] for t in tasks] == [40, 80, 96]
    assert [count for name, count, *_ in gen.calls if name == "steps"] == [5, 5, 2]
    form = lang.motion_form(1, True)
    lang.validate(actions(1, right="按压"), form)
    with pytest.raises(ValueError):
        lang.validate(actions(1, right="右手"), form)
    with pytest.raises(ValueError):
        lang.safe_text(action(right="右"))
    with pytest.raises(ValueError):
        lang.safe_text(action(right="动词短语"))
    with pytest.raises(ValueError):
        Settings(group_windows=0)

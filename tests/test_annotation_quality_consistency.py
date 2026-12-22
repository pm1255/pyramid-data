"""Contradictory semantics must never take good measurements down with them."""

from copy import deepcopy

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from pyramid.annotation import motion, quality
from pyramid.model import Episode


def example(*, kind="umi", single=False, distance=0.0, angle=0.0, grip=0.0, **description):
    signals = {}
    if kind == "umi":
        pose = np.tile([0, 0, 0, 0, 0, 0, 1.0], (3, 1))
        other = pose.copy()
        pose[-1, 0] = distance
        pose[-1, 3:] = Rotation.from_euler("x", angle, degrees=True).as_quat()
        g = np.array([0.5, 0.5, 0.5 + grip])
        signals[motion.POSE] = pose if single else np.hstack([pose, other])
        signals[motion.GRIP] = g if single else np.column_stack([g, np.full(3, 0.5)])
    ep = Episode(
        kind, "test", "sample", 10, np.arange(3) / 10,
        signals=signals,
        videos={"top": None},
        meta={
            "frame": {"status": "verified", "scope": "episode_right_anchor"},
            "gripper": {"unit": "normalized", "open_direction": "positive"},
        },
    )
    action = dict(
        relation="手靠近杯子", left="靠近", right="未知", contact="unknown",
        coordination="单手操作", effect="接近杯子",
    )
    action.update(description)
    subtask = dict(
        id="s", start=0, end=2, goal="接近杯子", status="verified",
        outcome="unknown", evidence_frames=[0, 1, 2],
    )
    segment = dict(
        id="m", start=0, end=2, subtask_id="s", measurement=motion.describe(ep, 0, 2),
        semantic=dict(status="verified", evidence_frames=[0, 1, 2], description=action),
    )
    return ep, dict(
        kind=kind, source_status="pass", subtasks=[subtask], motions=[segment],
        contacts=[], goals=[], tracking={}, issues=[], inference=[],
    )


@pytest.mark.parametrize(
    "fields, reason",
    [
        (dict(coordination="右手主导"), "主导手"),
        (dict(coordination="双手协作"), "双手配合"),
        (dict(coordination="双手独立"), "双手配合"),
        (dict(coordination="交接"), "双手配合"),
        (dict(right="抓取"), "单手操作"),
        (dict(coordination="保持静止"), "保持静止"),
        (dict(left="未入镜", right="被遮挡"), "双手均无"),
        (dict(single=True, left="闭合夹爪", grip=0.2), "夹爪"),
        (dict(single=True, left="松开", right="保持静止", grip=-0.2), "夹爪"),
        (dict(single=True, right="张开夹爪", left="未知", grip=-0.2), "夹爪"),
        (dict(left="保持静止", grip=0.2), "实测"),
        (dict(left="保持静止", grip=-0.2), "实测"),
        (dict(left="保持静止", distance=0.03), "实测"),
        (dict(left="保持静止", angle=10.0), "实测"),
        (dict(left="保持静止", single=True, distance=0.04), "实测"),
    ],
)
def test_umi_conflict_blocks_semantics_only(fields, reason):
    ep, record = example(**fields)
    with pytest.raises(ValueError, match=reason):
        quality.audit(ep, deepcopy(record))
    span = record["motions"][0]
    before = deepcopy(span["measurement"])
    quality.reconcile(record)
    quality.reconcile(record)
    quality.audit(ep, record)
    assert len(record["issues"]) == 1 and reason in span["rejection"]
    assert span["measurement"] == before and span["publish_measurement"]
    assert span["semantic"] is None and not span["publish_semantic"]
    assert record["subtasks"][0]["publish"]


@pytest.mark.parametrize(
    "fields",
    [
        dict(kind="ego"),
        dict(kind="ego", right="保持静止"),
        dict(left="保持静止", right="靠近", distance=0.0299, angle=9.99, grip=0.07),
        dict(left="保持静止", right="支撑", coordination="双手协作"),
        dict(single=True, left="闭合夹爪", grip=-0.2),
        dict(distance=0.04, right="保持静止"),
    ],
)
def test_valid_semantics_survive_without_inventing_measurements(fields):
    ep, record = example(**fields)
    quality.reconcile(record)
    quality.audit(ep, record)
    assert record["motions"][0]["publish_semantic"]
    assert record["motions"][0]["publish_measurement"] == (ep.kind == "umi")


@pytest.mark.parametrize("wrong", ["stable", "unknown", "close"])
def test_change_recomputed_from_gripper_stroke(wrong):
    ep, record = example(grip=0.3)
    record["motions"][0]["measurement"]["hands"]["left"]["gripper"]["change"] = wrong
    with pytest.raises(ValueError, match="夹爪开合"):
        quality.audit(ep, record)


@pytest.mark.parametrize(
    "target,value",
    [
        ("parent", [1, 2]),
        ("parent", [0, 1]),
        ("parent", [0, 2]),  # Child cites an unseen intermediate frame.
        ("parent", [0, True, 2]),
        ("child", [0, 1.0, 2]),
        ("child", [False, 2]),
        ("child", [0, 1]),
        ("start", False),
        ("end", 2.0),
        ("goal", 2.0),
        ("contact", True),
        ("event", 1.5),
        ("inference", True),
        ("boundaries", 0.0),
    ],
)
def test_integral_frame_indices_and_nested_evidence(target, value):
    ep, record = example(kind="ego")
    if target == "parent":
        record["subtasks"][0]["evidence_frames"] = value
    elif target == "child":
        record["motions"][0]["semantic"]["evidence_frames"] = value
    elif target == "goal":
        record["goals"] = [dict(subtask_id="s", frame=value, images={"top": "goal.jpg"})]
    elif target == "contact":
        record["contacts"] = [dict(frame=value)]
    elif target == "event":
        record["events"] = [dict(frame=value)]
    elif target == "inference":
        record["inference"] = [dict(stage="verify", frames=[value])]
    elif target == "boundaries":
        record["boundaries"] = [value, 2]
    else:
        record["motions"][0][target] = value
    with pytest.raises(ValueError, match="证据|帧号|子目标帧|接触事件"):
        quality.audit(ep, record)

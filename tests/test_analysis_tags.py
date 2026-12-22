import json

import pytest

from pyramid.analysis_tags import MEASURED, TAG_VERSION, UNKNOWN, classify, window_tags


def _episode(task="", status="pass"):
    return {"id": "demo", "source_id": "source/demo", "status": status, "task": task}


def _hand(delta=None, rot=0.0, grip="stable", primitives=None):
    return {
        "valid": True,
        "delta_xyz_m": [0.0, 0.0, 0.0] if delta is None else delta,
        "rotation_deg": rot,
        "gripper": {"change": grip},
        "primitives": primitives or ["idle"],
    }


def _window(**hands):
    return {
        "episode_id": "demo",
        "id": "m0",
        "start": 0,
        "end": 4,
        "measurement": dict(
            valid=True, reference_frame="episode_right_anchor", hands=hands
        ),
    }


@pytest.mark.parametrize(
    "text,skills,objects,scene,context",
    [
        (
            "Replace and open the tissue box.",
            ["更换", "打开"],
            ["纸巾盒"],
            UNKNOWN,
            UNKNOWN,
        ),
        (
            "Put two pens into the stationery pouch.",
            ["放置"],
            ["笔", "笔袋"],
            UNKNOWN,
            "储物容器",
        ),
        (
            "Pick up and put back storage cabinet items.",
            ["拿取", "放回"],
            ["柜中物品"],
            UNKNOWN,
            "柜屉",
        ),
        (
            "Take the disposable food container out of the microwave.",
            ["取出"],
            ["餐盒", "微波炉"],
            UNKNOWN,
            "烹饪设备",
        ),
        (
            "Open and close the rice cooker lid.",
            ["打开", "关闭"],
            ["锅盖"],
            UNKNOWN,
            "烹饪设备",
        ),
        (
            "Close the open cabinet above the computer desk.",
            ["关闭"],
            ["柜子"],
            UNKNOWN,
            "柜屉",
        ),
        (
            "Scrub the toilet with a toilet brush.",
            ["擦洗"],
            ["马桶", "马桶刷"],
            UNKNOWN,
            "卫浴设施",
        ),
        ("Fold the child's long-sleeved shirt.", ["折叠"], ["衣物"], UNKNOWN, UNKNOWN),
        (
            "Put the photo frame on the coffee table.",
            ["放置"],
            ["相框"],
            UNKNOWN,
            "桌面",
        ),
        (
            "Pick up any orange cube from the white area and place it in cell 0",
            ["拿取", "放置"],
            ["方块"],
            UNKNOWN,
            UNKNOWN,
        ),
        (
            "Pick up the cube with the right arm and transfer it to the left arm.",
            ["拿取", "交接"],
            ["方块"],
            UNKNOWN,
            UNKNOWN,
        ),
        (
            "把保鲜盒放到置物架上 / 调整保鲜盒位置",
            ["放置", "摆正"],
            ["餐盒", "置物架"],
            UNKNOWN,
            "搁架",
        ),
        ("将叠好的衣服放回收纳篮中", ["放回"], ["衣物", "收纳篮"], UNKNOWN, "储物容器"),
        ("将手机壳放入收纳盒", ["放置"], ["手机壳", "收纳盒"], UNKNOWN, "储物容器"),
        ("Home/use microwave", ["操作设备"], ["微波炉"], "住宅", "烹饪设备"),
        (
            "In the KITCHEN, pick up a mug and put it on the table.",
            ["拿取", "放置"],
            ["杯子"],
            "厨房",
            "桌面",
        ),
        (
            "Home/put misc items into cabinet",
            ["放置"],
            ["杂物", "柜子"],
            "住宅",
            "柜屉",
        ),
        ("在厨房拿起水杯", ["拿取"], ["杯子"], "厨房", UNKNOWN),
        ("Do not open the drawer", [], ["抽屉"], UNKNOWN, "柜屉"),
        ("请不要打开抽屉", [], ["抽屉"], UNKNOWN, "柜屉"),
        ("unfolding the placement manual", [], [], UNKNOWN, UNKNOWN),
        ("", [], [], UNKNOWN, UNKNOWN),
    ],
)
def test_instruction_facets_with_original_spans(text, skills, objects, scene, context):
    t = classify(_episode(text), [], [], [])
    assert t["version"] == TAG_VERSION
    assert t["skills"] == skills and t["objects"] == objects
    assert t["skill"] == (skills[0] if skills else UNKNOWN)
    assert t["object"] == (objects[0] if objects else UNKNOWN)
    assert t["scene"] == scene and t["context"] == context
    assert t["verified"] == []
    for field, matches in t["matches"].items():
        assert t["evidence"][field] == ("指令候选" if matches else UNKNOWN)
        for m in matches:
            assert text[m["start"] : m["end"]] == m["text"]
    for k in MEASURED:
        assert t[k] == t["evidence"][k] == UNKNOWN
        assert t["counts"][k] == {}


def test_hands_by_max_displacement_not_average_or_signed_vector_sum():
    w = _window(
        left=_hand([0.029, 0, 0], primitives=["move"]),
        right=_hand([-0.03, 0, 0], primitives=["move"]),
    )
    t = window_tags(w)
    assert t["coordination"] == "右侧为主"
    assert t["left"]["direction"] == "+X"
    assert t["right"]["direction"] == "-X"
    assert t["direction"] == "-X" and t["direction_hand"] == "right"
    assert t["motion"] == "平移"
    exported = dict(
        episode_id=w["episode_id"], id=w["id"], start=w["start"], end=w["end"], **t
    )
    assert exported["start"] == 0 and exported["end"] == 4


def test_mixed_hands_and_motion():
    w = _window(
        left=_hand([0.01, -0.04, 0.015], primitives=["move", "rotate"], rot=11.5),
        right=_hand(primitives=["gripper_close"], grip="close"),
    )
    t = window_tags(w)
    assert t["direction"] == "-Y" and t["coordination"] == "双侧活动"
    assert t["motion"] == "双侧不同运动"
    assert t["left"]["motion"] == "平移与转动" and t["right"]["motion"] == "仅夹爪"
    assert t["gripper"] == "闭合"


def test_thresholds_do_not_rename_coordinate_axes_or_invent_contacts():
    w = _window(
        left=_hand([0, 0.0049, 0], rot=10, primitives=["rotate"]), right=_hand()
    )
    t = window_tags(w)
    assert t["direction"] == "无显著净移" and t["direction_hand"] is None
    assert t["coordination"] == "左侧为主" and t["motion"] == "转动"
    w["measurement"]["reference_frame"] = "source_native"
    w["measurement"]["hands"]["right"] = _hand([0, 0, -1.5], primitives=["move"])
    t = window_tags(w)
    assert t["direction"] == UNKNOWN and t["right"]["direction"] == UNKNOWN
    assert t["coordination"] == "双侧活动"
    assert "contact" not in t


def test_single_arm_only_when_declared():
    partial = _window(left=_hand([0, 0, 0.1], primitives=["move"]))
    t = window_tags(partial)
    assert t["coordination"] == UNKNOWN and t["direction"] == "+Z"
    single = _window(
        single=_hand(primitives=["joint_move", "gripper_decrease"], grip="decrease")
    )
    single["measurement"]["reference_frame"] = "joint_space"
    del single["measurement"]["hands"]["single"]["delta_xyz_m"]
    t = window_tags(single)
    assert t["coordination"] == "单臂活动" and t["gripper"] == "读数减小"
    assert t["motion"] == "关节运动" and t["direction"] == UNKNOWN


@pytest.mark.parametrize(
    "bad", ["gap", "missing", "invalid", "filtered", "not_finite", "unknown"]
)
def test_invalid_inputs_cannot_create_physical_labels(bad):
    h = _hand(primitives=["gripper_close"], grip="close")
    w = _window(right=h)
    if bad == "gap":
        w["measurement"]["valid"] = False
    elif bad == "missing":
        w["measurement"]["hands"] = {}
    elif bad == "invalid":
        h["valid"] = False
    elif bad == "filtered":
        w["publish_measurement"] = False
    elif bad == "not_finite":
        h["delta_xyz_m"] = [1, float("nan"), 2]
    elif bad == "unknown":
        h["primitives"] = ["gripper_contact"]
    t = window_tags(w)
    assert all(t[k] == UNKNOWN for k in MEASURED)
    json.dumps(t, allow_nan=False)


def test_counts_window_modal_and_presence_aggregation():
    ws = [
        _window(left=_hand(primitives=["gripper_return"]), right=_hand()),
        _window(left=_hand(primitives=["gripper_open"], grip="open"), right=_hand()),
        _window(left=_hand(), right=_hand(primitives=["gripper_close"], grip="close")),
    ]
    t = classify(_episode("Grasp the cup."), iter(ws), [], [])
    assert t["coordination"] == "左侧为主" and t["gripper"] == "有开有合"
    assert t["counts"]["gripper"] == {"变化后回位": 1, "张开": 1, "闭合": 1}
    assert t["evidence"]["gripper"] == "轨迹测量"
    assert t["evidence"]["skill"] == "指令候选"
    assert all(sum(c.values()) == 3 for c in t["counts"].values())


def _parent():
    return dict(
        episode_id="demo",
        id="s",
        start=1,
        end=6,
        goal="取出",
        object="容器",
        publish=True,
        status="verified",
        evidence_frames=[1, 3, 6],
    )


def _child():
    return dict(
        episode_id="demo",
        id="m",
        start=2,
        end=4,
        subtask_id="s",
        semantic=dict(
            status="verified",
            description=dict(left="靠近", right="移送"),
            evidence_frames=[2, 4],
        ),
    )


def test_verified_spans_never_replace_instruction_or_physical_records():
    t = classify(
        _episode("Home/put misc items into cabinet"), [], [_parent()], [_child()]
    )
    assert t["skill"] == "放置" and t["object"] == "杂物"
    assert [v["type"] for v in t["verified"]] == ["子任务", "Motion CoT"]
    assert t["verified"][0]["value"] == "取出 · 容器"
    assert t["verified"][1]["evidence_frames"] == [2, 4]
    assert t["coordination"] == UNKNOWN


@pytest.mark.parametrize(
    "reason", ["parent", "filtered", "outside", "unverified", "missing"]
)
def test_unpublished_or_orphaned_evidence_is_suppressed(reason):
    p, c = _parent(), _child()
    if reason == "parent":
        p["publish"] = False
    elif reason == "filtered":
        c["publish_semantic"] = False
    elif reason == "outside":
        c["end"] = 9
    elif reason == "unverified":
        c["semantic"]["status"] = "pending"
    elif reason == "missing":
        c["subtask_id"] = "other"
    t = classify(_episode(), [], [p], [c])
    assert all(v["type"] != "Motion CoT" for v in t["verified"])


def test_quarantine_keeps_source_text_only_and_rejects_unrelated_windows():
    w = _window(left=_hand(), right=_hand())
    t = classify(
        _episode("Pick up the cube", status="review"), [w], [_parent()], [_child()]
    )
    assert t["skill"] == "拿取" and t["verified"] == []
    assert t["coordination"] == UNKNOWN
    masked = classify(dict(_episode(), published=False), [w], [_parent()], [_child()])
    assert masked["verified"] == [] and masked["coordination"] == UNKNOWN
    with pytest.raises(ValueError, match="片段编号"):
        classify(_episode(), [dict(w, episode_id="other")], [], [])
    with pytest.raises(ValueError, match="片段来源"):
        classify(_episode(), [], [dict(_parent(), source_id="other")], [])

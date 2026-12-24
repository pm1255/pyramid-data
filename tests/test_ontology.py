import json

from pyramid.annotation.ontology import canonical_motion, canonical_subtask, episode_ontology


def test_ego_subtasks_use_predicate_object_target_grammar():
    record = json.loads((__import__("pathlib").Path("docs/media/ego-905/record.json")).read_text())
    layer = episode_ontology(record)
    assert layer["grammar"] == "predicate(object, target)"
    assert [x["surface_form_zh"] for x in layer["subtasks"]] == [
        "打开柜门", "将杂物移动到柜内", "将杂物放置在柜内"
    ]
    assert layer["subtasks"][1]["release"] is False
    assert layer["subtasks"][0]["source_status"] == "rejected"
    assert layer["subtasks"][0]["source_published"] is False
    assert layer["subtasks"][0]["raw"]["goal"] is None
    assert all({"predicate", "object", "target", "claim", "reason"} <= set(x) for x in layer["subtasks"])


def test_motion_cot_keeps_action_triple_and_uncertainty():
    record = json.loads((__import__("pathlib").Path("docs/media/ego-905/record.json")).read_text())
    task = record["subtasks"][1]
    motion = next(x for x in record["motions"] if x["id"] == "m00009")
    row = canonical_motion(motion, task)
    assert (row["predicate"], row["object"], row["target"]) == ("move", "miscellaneous_items", "cabinet_interior")
    assert row["surface_form_zh"] == "将杂物移动到柜内"
    assert row["release"] is False
    assert row["evidence"] == "rgb_only"


def test_door_motion_overrides_parent_goal_from_proposal():
    record = json.loads((__import__("pathlib").Path("docs/media/ego-905/record.json")).read_text())
    task = record["subtasks"][1]
    motion = next(x for x in record["motions"] if x["id"] == "m00012")
    proposal = next(x["result"] for x in record["inference"] if x["stage"] == "motion" and x["frames"] == [199, 206, 213, 221])
    row = canonical_motion(motion, task, proposal)
    assert (row["predicate"], row["object"], row["target"]) == ("close", "cabinet_door", "cabinet")
    assert row["raw"]["effect"] == "柜门开始关闭"


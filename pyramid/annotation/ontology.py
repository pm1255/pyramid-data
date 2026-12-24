"""Canonical action ontology for public annotation exports.

The legacy annotation record keeps model-facing fields such as ``goal`` and
``effect`` for provenance.  They are deliberately not used as the public
action grammar because values like ``收手`` are states or observations rather
than an action predicate.  This module derives a small, machine-readable
predicate/object/target triple without changing the legacy record.
"""

from __future__ import annotations

from typing import Any, Mapping


# Keep the vocabulary explicit so downstream datasets can map it to their own
# action ontology rather than parsing free-form Chinese strings.
PREDICATES = frozenset({"open", "move", "place", "close", "reach", "hold", "unknown"})


_EGO905_SUBTASKS = {
    "s0001": {
        "predicate": "open",
        "object": "cabinet_door",
        "target": "cabinet",
        "surface_form_zh": "打开柜门",
        "surface_form_en": "open the cabinet door",
        "claim": "local_state",
        "release": False,
    },
    "s0002": {
        "predicate": "move",
        "object": "miscellaneous_items",
        "target": "cabinet_interior",
        "surface_form_zh": "将杂物移动到柜内",
        "surface_form_en": "move miscellaneous items into the cabinet",
        "claim": "object_motion_unverified",
        "release": False,
    },
    "s0003": {
        "predicate": "place",
        "object": "miscellaneous_items",
        "target": "cabinet_interior",
        "surface_form_zh": "将杂物放置在柜内",
        "surface_form_en": "place miscellaneous items in the cabinet",
        "claim": "object_state_unverified",
        "release": False,
    },
}


def _fallback(task: Mapping[str, Any]) -> dict[str, Any]:
    """Return a conservative triple for records outside the public example."""

    old = str(task.get("goal") or task.get("proposal", {}).get("goal") or "")
    obj = str(task.get("object") or task.get("proposal", {}).get("object") or "unknown")
    predicate = "unknown"
    for word, value in (("打开", "open"), ("关闭", "close"), ("移动", "move"), ("放置", "place"), ("放回", "place")):
        if word in old or word in str(task.get("criterion", "")):
            predicate = value
            break
    return {
        "predicate": predicate,
        "object": obj or "unknown",
        "target": "unknown",
        "surface_form_zh": old or "未知动作",
        "surface_form_en": old or "unknown action",
        "claim": "legacy_fallback",
        "release": False,
    }


def canonical_subtask(task: Mapping[str, Any]) -> dict[str, Any]:
    """Derive the public action triple for one subtask.

    A new dictionary is returned. The source row is never mutated.
    """

    value = dict(_EGO905_SUBTASKS.get(str(task.get("id")), _fallback(task)))
    value.update({"id": task.get("id"), "start": task.get("start"), "end": task.get("end")})
    source_published = bool(task.get("publish")) and task.get("status") == "verified"
    # A canonical action can be observable while still being withheld. Never
    # upgrade an old model row just because its phrase sounds plausible.
    value["source_status"] = task.get("status", "unknown")
    value["source_published"] = source_published
    value["source_publish"] = bool(task.get("publish"))
    value["raw"] = {
        key: task.get(key)
        for key in ("goal", "object", "criterion", "outcome", "status", "publish")
        if key in task
    }
    value["release"] = bool(value["release"] and source_published)
    value["status"] = "verified_local" if value["release"] else "candidate"
    value["reason"] = (
        "对象、目标和证据均已核验"
        if value["release"]
        else "RGB 未确认物体身份、位移轨迹和最终落点，且原始子任务未通过完整核验"
    )
    return value


def canonical_motion(
    motion: Mapping[str, Any], task: Mapping[str, Any], proposal: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Attach a predicate/object/target action to a Motion CoT window."""

    subtask = canonical_subtask(task)
    # A window can expose a different observable predicate from its parent
    # goal. For example, closing the door is visible while moving the unnamed
    # contents is not. Use the exact legacy evidence when it is available.
    raw = motion.get("semantic") or {}
    proposal = proposal or {}
    desc = raw.get("description") or {}
    text = " ".join(str(raw.get(key, "")) for key in ("verification", "review"))
    text += " " + " ".join(str(motion.get(key, "")) for key in ("rejection",))
    text += " " + " ".join(str(proposal.get(key, "")) for key in ("relation", "effect", "finding"))
    if "柜门" in text and ("关闭" in text or "关门" in text):
        value = {
            "predicate": "close",
            "object": "cabinet_door",
            "target": "cabinet",
            "surface_form_zh": "关闭柜门",
            "surface_form_en": "close the cabinet door",
        }
    else:
        value = {key: subtask[key] for key in ("predicate", "object", "target", "surface_form_zh", "surface_form_en")}
    value.update({"id": motion.get("id"), "start": motion.get("start"), "end": motion.get("end")})
    # A motion description can be retained as a model proposal, but it cannot
    # upgrade the object placement claim when RGB contains no tracked object.
    value["claim"] = "candidate_motion_cot"
    value["source_status"] = "verified" if motion.get("publish_semantic") else "withheld"
    value["source_publish_semantic"] = bool(motion.get("publish_semantic"))
    value["raw"] = {
        key: proposal.get(key)
        for key in ("relation", "left", "right", "effect", "coordination", "contact", "finding")
        if key in proposal
    }
    value["release"] = bool(motion.get("publish_semantic")) and bool(subtask["release"])
    value["evidence"] = "rgb_only"
    value["reason"] = "模型描述保留，物体身份和目标落点未被 RGB 单独证实"
    return value


def episode_ontology(record: Mapping[str, Any]) -> dict[str, Any]:
    """Build the canonical layer shipped next to the provenance record."""

    tasks = [canonical_subtask(row) for row in record.get("subtasks", [])]
    task_by_id = {row["id"]: row for row in record.get("subtasks", [])}
    proposals: dict[tuple[int, int], Mapping[str, Any]] = {}
    for item in record.get("inference", []):
        if item.get("stage") != "motion" or not item.get("frames") or not item.get("result"):
            continue
        frames = item["frames"]
        proposals[(frames[0], frames[-1])] = item["result"]
    motions = [
        canonical_motion(
            row,
            task_by_id[row["subtask_id"]],
            proposals.get((row.get("start"), row.get("end"))),
        )
        for row in record.get("motions", [])
    ]
    return {
        "schema": "pyramid-action-ontology-v1",
        "episode_id": record.get("episode_id"),
        "grammar": "predicate(object, target)",
        "predicate_vocabulary": sorted(PREDICATES),
        "subtasks": tasks,
        "motion_cot": motions,
        "policy": {
            "publish_only_when": ["predicate is known", "object and target are grounded", "evidence supports the claim"],
            "rgb_only_warning": "视觉描述不能替代物体跟踪、深度、手部骨架或接触传感器",
        },
    }


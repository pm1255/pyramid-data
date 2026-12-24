"""Validate the complete public EgoTouch example without the original workspace."""

from collections import Counter
import hashlib
import json
from zipfile import ZipFile

import av
import cv2
import numpy as np

from pyramid.annotation.quality import integrity
from scripts.export_ego_episode import (
    ANNOTATIONS,
    EPISODE,
    MEDIA,
    SAMPLES,
    STREAMS,
    WEB_VIDEO,
    bundle,
    digest,
)
from pyramid.annotation.ontology import episode_ontology


def read(filename):
    return json.loads((MEDIA / filename).read_bytes())


def test_audited_unit_and_inline_snapshot():
    assert digest(MEDIA / "checksums.json") == ANNOTATIONS
    record = integrity(MEDIA)
    tags, quality, ontology = read("tags.json"), read("quality.json"), read("ontology.json")
    assert record["episode_id"] == tags["id"] == quality["id"] == EPISODE
    assert quality["status"] == record["source_status"] == "pass"
    assert record["quality_sha256"] == digest(MEDIA / "quality.json")
    code = (MEDIA / "data.js").read_text(encoding="utf-8")
    assert json.loads(code.removeprefix("window.EGO905=").removesuffix(";\n")) == {
        "record": record,
        "quality": quality,
        "tags": tags,
        "ontology": ontology,
    }
    assert tags["grade"] == record["grade"] == "A"
    assert all(
        tags[k] == "未知" for k in ("motion", "coordination", "direction", "gripper")
    )
    for axis, matches in tags["matches"].items():
        assert matches and tags[axis] == matches[0]["label"]
        for word in matches:
            assert record["task"][word["start"] : word["end"]] == word["text"]


def test_spans_and_reviews():
    record = read("record.json")
    boundaries = record["boundaries"]
    assert len(boundaries) == 21 and boundaries[0] == 0 and boundaries[-1] == 352
    assert sorted(set(boundaries)) == boundaries
    assert Counter(e["source"] for e in record["events"]) == {
        "vaga_abd": 72,
        "visual:cam_aux_0": 19,
    }
    tasks = {x["id"]: x for x in record["subtasks"]}
    assert [(t["start"], t["end"], t["publish"]) for t in tasks.values()] == [
        (0, 121, False),
        (121, 236, True),
        (236, 352, False),
    ]
    for motion, start, end in zip(
        record["motions"], boundaries[:-1], boundaries[1:], strict=True
    ):
        task = tasks[motion["subtask_id"]]
        assert task["start"] <= start < end <= task["end"]
        assert (motion["start"], motion["end"]) == (start, end)
        assert not motion["publish_measurement"] and not motion["measurement"]["valid"]
        if motion["publish_semantic"]:
            assert task["publish"] and motion["semantic"]["status"] == "verified"
            evidence = motion["semantic"]["evidence_frames"]
            assert {start, end} <= set(evidence) <= set(task["evidence_frames"])
        else:
            assert motion["rejection"]
    calls = [c for c in record["inference"] if "result" in c]
    assert len(calls) == 68
    assert sum(c["stage"] == "retry_motion" for c in record["inference"]) == 13
    assert (
        sum(c["stage"] == "motion" and c["attempt"] == 1 for c in calls)
        == record["counts"]["retries"]
        == 8
    )
    assert all(0 <= f < 353 for c in calls for f in c["frames"])


def test_ontology_is_derived_from_the_legacy_record():
    record = read("record.json")
    assert read("ontology.json") == episode_ontology(record)


def test_exports_keep_unverified_fields_separate():
    record = read("record.json")
    out = read("publication.json")
    assert set(out) == set(STREAMS)
    for entries in out.values():
        assert all(
            row["episode_id"] == EPISODE and row["path"] == "." for row in entries
        )
    assert out["contacts"] == out["measurements"] == record["contacts"] == []
    (task,) = out["subtasks"]
    (goal,) = out["goals"]
    assert record["subtasks"][1].items() <= task.items()
    assert record["goals"][1].items() <= goal.items()
    assert task["id"] == goal["subtask_id"] == "s0002" and goal["frame"] == 236
    assert goal["publish"] and task["publish"]
    motions = [m for m in record["motions"] if m["publish_semantic"]]
    assert [m["id"] for m in motions] == ["m00009", "m00010"]
    for item, m in zip(out["motion_cot"], motions, strict=True):
        assert all(
            item[k] == m[k] for k in ("id", "start", "end", "semantic", "subtask_id")
        )
    assert [t["id"] for t in read("tags.json")["verified"]] == [
        task["id"],
        *[m["id"] for m in motions],
    ]
    (candidate,) = out["spatial_candidates"]
    assert candidate["publish"] is False
    assert candidate["tracking"] == record["tracking"][candidate["camera"]]


def test_all_masks_and_three_goal_frames():
    record = read("record.json")
    camera = "cam_aux_0"
    (track,) = record["tracking"][camera]["tracks"]
    assert not track["verified"] and track["status"] == "candidate"
    observations = track["observations"]
    assert [o["frame"] for o in observations] == list(range(82))
    for o in observations:
        mask = cv2.imread(
            str(MEDIA / "objects" / camera / o["mask"]), cv2.IMREAD_GRAYSCALE
        )
        assert mask.shape == (480, 640)
        assert cv2.countNonZero(mask) == o["area"]
        x, y, w, h = cv2.boundingRect(mask)
        assert o["box"] == [x, y, x + w, y + h]
    goals = {g["frame"]: g["images"][camera] for g in record["goals"]}
    assert sorted(goals) == [121, 236, 352]
    movie = SAMPLES / "ego.mp4"
    assert digest(movie) == WEB_VIDEO
    assert record["fps"] == 30 and record["frames"] == 353
    with av.open(str(movie)) as container:
        for frame, video in zip(
            range(record["frames"]), container.decode(video=0), strict=True
        ):
            assert video.pts * video.time_base * 30 == frame
            if frame in goals:
                image = cv2.imread(str(MEDIA / goals.pop(frame)), cv2.IMREAD_GRAYSCALE)
                assert np.mean(cv2.absdiff(video.to_ndarray(format="gray"), image)) < 6
    assert not goals


def test_machine_readable_archive():
    files = set(read("checksums.json")) | {
        "checksums.json",
        "quality.json",
        "tags.json",
        "publication.json",
        "ontology.json",
    }
    exports = {name: (MEDIA / name).read_bytes() for name in files}
    path = MEDIA / "package.zip"
    assert bundle(exports) == path.read_bytes()
    with ZipFile(path) as archive:
        expected = files | {
            "README.md",
            "ego.mp4",
            "LICENSE-PYRAMID.txt",
            "LICENSE-EGOTOUCH.txt",
        }
        assert set(archive.namelist()) == expected | {"SHA256SUMS"}
        assert archive.testzip() is None
        hashes = dict(
            reversed(line.split("  ", 1))
            for line in archive.read("SHA256SUMS").decode().splitlines()
        )
        assert set(hashes) == expected
        assert hashes["ego.mp4"] == WEB_VIDEO
        for name in expected:
            assert hashlib.sha256(archive.read(name)).hexdigest() == hashes[name]

"""Crossing the original storage, signal, model, review and publication boundaries."""

import json

import av
import numpy as np
import pytest

from pyramid import pipeline
from pyramid.annotation import driver, quality, geometry
from pyramid.annotation.config import Settings
from pyramid.storage import DATA, digest, read_unit, save

OFF = Settings(mode="off")


class Engine:
    model = "unit-test"

    def ask(self, text, images, form):
        assert images
        p = form["properties"]
        if "steps" in p:
            return {
                "steps": [
                    dict(
                        last_event=p["steps"]["maxItems"],
                        goal="移动积木",
                        object="方块",
                        criterion="方块到达终点",
                        outcome="succeeded",
                    )
                ]
            }
        if "actions" in p:
            return {
                "actions": [
                    dict(
                        relation="方块靠近手边",
                        left="未知",
                        right="移动",
                        effect="调整方块位置",
                        coordination="未知",
                        contact="unknown",
                    )
                ]
                * p["actions"]["maxItems"]
            }
        return dict(
            finding="测试用结论",
            goal_supported=True,
            outcome_supported=True,
            actions_supported=[True] * p["actions_supported"]["maxItems"],
        )


def example(root, samples):
    pipeline.run([("umi", samples.hi)], root)
    b = driver.source_dir(root, "current")
    row = json.loads((b / "manifest.jsonl").read_bytes())
    unit = b / row["path"]
    return unit, row, read_unit(unit)


def load_report(root, report):
    d = root / "annotations" / "runs" / report["token"]
    assert (d / "index.html").is_file()
    records = [
        json.loads((d / r["path"] / "record.json").read_bytes()) for r in report["rows"]
    ]
    for k, n in report["totals"].items():
        assert len((d / (k + ".jsonl")).read_bytes().splitlines()) == n
    return d, records


def test_mixed_batch_no_manual_and_no_model(samples, tmp_path):
    pipeline.run(
        [("umi", samples.hi), ("umi", samples.fast), ("ego", samples.ego)], tmp_path
    )
    pointer = (tmp_path / "current.json").read_bytes()
    report = driver.annotate(tmp_path, OFF)
    assert not report["errors"]
    assert pointer == (tmp_path / "current.json").read_bytes()
    d, records = load_report(tmp_path, report)
    assert sorted(x["grade"] for x in records) == ["B", "D", "E"]
    assert (
        report["totals"]["subtasks"]
        == report["totals"]["motion_cot"]
        == report["totals"]["contacts"]
        == 0
    )
    assert report["totals"]["quarantine"] == 2
    for m in map(json.loads, (d / "measurements.jsonl").read_bytes().splitlines()):
        assert "HiFi-UMI" in m["episode_id"]
        assert (
            m["measurement"]["valid"]
            and m["measurement"]["reference_frame"] == "episode_right_anchor"
        )
    assert report["totals"]["measurements"] > 0
    assert driver.verify(tmp_path) == 3


def test_ego_goals_independent_from_motion_measurement(samples, tmp_path):
    pipeline.run([("ego", samples.ego)], tmp_path)
    report = driver.annotate(tmp_path, Settings(), engines=(Engine(), Engine()))
    assert not report["errors"]
    d, (r,) = load_report(tmp_path, report)
    assert r["grade"] == "A"
    assert report["totals"]["goals"] == report["totals"]["subtasks"] > 0
    assert report["totals"]["motion_cot"] == len(r["motions"]) > 0
    assert report["totals"]["measurements"] == 0
    assert driver.verify(tmp_path) == 1
    assert driver.verify(tmp_path, render=True) == 1
    import re

    page = d / report["rows"][0]["path"] / "index.html"
    url = re.search(r'<video[^>]+src="([^"]+)"', page.read_text())[1]
    assert (page.parent / url).resolve().is_file()
    goal = json.loads((d / "goals.jsonl").read_bytes().splitlines()[0])
    image = d / goal["path"] / next(iter(goal["images"].values()))
    assert image.read_bytes().startswith(b"\xff\xd8")
    image.write_bytes(b"bad")
    with pytest.raises(ValueError, match="校验失败"):
        driver.verify(tmp_path)


def add_video(path, ep):
    with av.open(str(path), "w") as output:
        stream = output.add_stream("mpeg4", rate=int(ep.fps))
        stream.codec_context.width, stream.codec_context.height = 64, 48
        stream.codec_context.pix_fmt = "yuv420p"
        rgb = np.zeros((48, 64, 3), np.uint8)
        rgb[13:27, 21:33, 0] = 255
        for _ in ep.timestamps:
            for packet in stream.encode(
                av.VideoFrame.from_ndarray(rgb, format="rgb24")
            ):
                output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)


def test_umi_sidecar_and_verified_sensor_are_separate(samples, tmp_path):
    unit, row, ep = example(tmp_path, samples)
    root = tmp_path / "evidence"
    extra = root / (row["id"] + ".json")
    extra.parent.mkdir(parents=True)
    cam = root / "side.mp4"
    add_video(cam, ep)
    stroke = next(geometry.closures(ep))
    event = dict(
        frame=stroke["frame"],
        side=stroke["side"],
        source="tactile",
        point_m=[0.1, 0, 0],
        object_id="obj1",
    )
    save(
        extra,
        dict(
            episode_id=row["id"],
            data_sha256=digest(unit / DATA),
            reference_frame="episode_right_anchor",
            cameras={"side": dict(file="side.mp4", sha256=digest(cam))},
            contacts=[event],
        ),
    )
    report = driver.annotate(
        tmp_path, Settings(evidence=str(root)), engines=(Engine(), Engine())
    )
    assert not report["errors"]
    d, (r,) = load_report(tmp_path, report)
    assert r["grade"] == "S" and r["cameras"] == ["side"]
    assert (
        report["totals"]["contacts"] == 1 and report["totals"]["spatial_candidates"] > 0
    )
    validated = json.loads((d / "contacts.jsonl").read_bytes())
    assert validated["point_m"] == event["point_m"] and validated["object_id"] == "obj1"
    assert not {"grasp_pose", "projections"} & set(validated)
    assert driver.verify(tmp_path) == 1


@pytest.mark.parametrize("what", ["manifest", "quality", "record", "summary", "export"])
def test_annotation_tamper(samples, tmp_path, what):
    unit, row, ep = example(tmp_path, samples)
    report = driver.annotate(tmp_path, OFF)
    d, (r,) = load_report(tmp_path, report)
    targets = dict(
        quality=unit / "quality.json",
        record=d / "units" / row["id"] / "record.json",
        summary=d / "summary.json",
        export=d / "measurements.jsonl",
        manifest=tmp_path / report["manifest"],
    )
    target = targets[what]
    target.write_bytes(target.read_bytes() + b" ")
    with pytest.raises(ValueError):
        driver.verify(tmp_path)


@pytest.mark.parametrize(
    "what", ["interval", "position", "angle", "gripper", "mask", "parent"]
)
def test_numeric_and_time_contradictions(samples, tmp_path, what):
    unit, row, ep = example(tmp_path, samples)
    report = driver.annotate(tmp_path, OFF)
    _, (r,) = load_report(tmp_path, report)
    m = next(x for x in r["motions"] if x["publish_measurement"])
    h = m["measurement"]["hands"]["right"]
    if what == "interval":
        m["start"] += 1
    if what == "position":
        h["delta_xyz_m"][0] += 0.01
    if what == "angle":
        h["rotation_deg"] += 0.2
    if what == "gripper":
        h["gripper"]["end"] += 0.15
    if what == "mask":
        ep.signals["valid.frame"] = ep.signals["valid.frame"].copy()
        ep.signals["valid.frame"][m["end"]] = 0
    if what == "parent":
        r["subtasks"][0]["status"] = "verified"
    with pytest.raises(ValueError):
        quality.audit(ep, r)


def test_invalid_manifest_cannot_replace_last_success(samples, tmp_path):
    unit, row, ep = example(tmp_path, samples)
    report = driver.annotate(tmp_path, OFF, only=[row["id"]], limit=1)
    marker = tmp_path / "annotations/current.json"
    before = marker.read_bytes()
    assert driver.verify(tmp_path) == 1
    with pytest.raises(ValueError):
        driver.annotate(tmp_path, OFF, limit=0)
    with pytest.raises(ValueError):
        driver.annotate(tmp_path, OFF, only=["bad"])
    badfile = tmp_path / report["manifest"]
    badfile.write_text(json.dumps(dict(row, path="../../../../../../")) + "\n")
    bad = driver.annotate(tmp_path, OFF)
    assert not bad["rows"] and "片段路径无效" in bad["errors"][0]["error"]
    assert marker.read_bytes() == before


@pytest.mark.parametrize(
    "params",
    [
        {"endpoint": "http://example.com:111/api/chat"},
        {"endpoint": "http://127.0.0.1:1/api/chat?x=foo"},
        {"model": "a:cloud"},
        {"judge_endpoint": "http://192.168.1.1:22/api/chat"},
        {"window_seconds": 0},
        {"tracker": "??? "},
        {"retries": -1},
        {"mode": "wrong"},
    ],
)
def test_closed_config(params):
    with pytest.raises(ValueError):
        Settings(**params)


def test_extra_video_validation(samples, tmp_path):
    _, row, ep = example(tmp_path, samples)
    settings = Settings(evidence=str(tmp_path / "side"))
    with pytest.raises(ValueError):
        driver.extra_cameras(
            ep, settings, {"cameras": {"main": {"file": "../video.mp4"}}}
        )
    with pytest.raises(ValueError):
        driver.videos_for(ep, settings, {"main": samples.ego})
    with pytest.raises(ValueError):
        driver.videos_for(ep, Settings(max_pixels=300), {"main": samples.ego})


def test_cli_progress_and_lock_release_after_error(tmp_path):
    from pyramid.annotation import jobs

    assert not jobs.active(tmp_path)
    history = []
    with pytest.raises(ValueError):
        with jobs.progress(
            tmp_path, "current", lambda *args: history.append(args)
        ) as mark:
            mark(3, 5, "sim/test/episode")
            assert jobs.active(tmp_path)["done"] == 3
            with pytest.raises(RuntimeError):
                with jobs.progress(tmp_path, "merged", None):
                    pass
            raise ValueError("worker stopped")
    assert not jobs.active(tmp_path)
    assert history == [(3, 5, "sim/test/episode")]


def test_conflicting_objects_only_withhold_dependent_fields():
    record = dict(
        issues=[],
        subtasks=[
            dict(
                id=i,
                goal="放进篮子",
                object=obj,
                criterion="放好",
                outcome="succeeded",
                status="verified",
                issues=[],
                verification="v",
            )
            for i, obj in enumerate(["手套", "杯子"])
        ],
        motions=[
            dict(
                subtask_id=1, semantic={"description": {}}, measurement={"valid": True}
            )
        ],
    )
    quality.reconcile(record)
    quality.reconcile(record)
    assert len(record["issues"]) == 1
    assert all(
        t["goal"] == "放进篮子" and t["outcome"] == "unknown" and t["object"] is None
        for t in record["subtasks"]
    )
    assert (
        record["motions"][0]["semantic"] is None
        and record["motions"][0]["measurement"]["valid"]
    )


def test_recheck_creates_new_batch_without_touching_original(samples, tmp_path):
    example(tmp_path, samples)
    report = driver.annotate(tmp_path, OFF)
    previous = tmp_path / "annotations/runs" / report["token"] / "summary.json"
    old = digest(previous)
    newer = driver.recheck(tmp_path)
    assert old == digest(previous) == newer["parent"]["summary_sha256"]
    assert report["totals"] == newer["totals"] and report["token"] != newer["token"]
    assert driver.verify(tmp_path) == 1

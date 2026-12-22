"""End-to-end offline regression tests. Only pytest's temporary files are altered."""

import json
from dataclasses import replace

import numpy as np
import pyarrow.parquet as pq
import pytest

from pyramid import checks, frames, pipeline, storage, umi


def load_json(path):
    return json.loads(path.read_bytes())


def entries(run_dir, name):
    return [
        json.loads(line)
        for line in (run_dir / f"{name}.jsonl").read_text().splitlines()
    ]


def statuses(report):
    return {check["code"]: check["status"] for check in report["checks"]}


def test_queue_only_uses_available_sources(monkeypatch, tmp_path):
    monkeypatch.setattr(pipeline, "PROJECT", tmp_path)
    assert pipeline.queue() == []
    directory = tmp_path / "sources" / "sim"
    directory.mkdir(parents=True)
    assert pipeline.queue() == [("sim", directory)]


def test_pipeline_publishes_only_passed_units(samples, tmp_path):
    # Damage the time axis of one otherwise valid source before conversion.
    broken = load_json(samples.hy)
    t = broken["data"]["timestamp"]
    t[8] = t[7]
    bad = tmp_path / "nonmonotone.json"
    bad.write_text(json.dumps(broken))
    output = tmp_path / "out"
    batch = pipeline.run(
        [("umi", samples.hi), ("umi", samples.fast), ("umi", bad)], output
    )
    directory = output / "runs" / batch["token"]
    assert batch["errors"] == []
    assert load_json(directory / "audit.json") == batch
    assert load_json(output / "current.json")["token"] == batch["token"]
    manifest = entries(directory, "manifest")
    accepted = entries(directory, "accepted")
    quarantine = entries(directory, "quarantine")
    assert len(accepted) == 1 and accepted[0]["dataset"] == "HiFi-UMI-2K"
    assert len(manifest) == 3 and len(quarantine) == 2
    assert {row["id"] for row in accepted + quarantine} == {
        row["id"] for row in manifest
    }
    by_dataset = {row["dataset"]: row for row in manifest}
    assert by_dataset["HiFi-UMI-2K"]["status"] == "pass"
    assert by_dataset["FastUMI-100K"]["status"] == "review"
    assert "basis" in by_dataset["FastUMI-100K"]["issues"]
    assert by_dataset["FastUMI-100K"]["aligned"] is False
    assert by_dataset["Hy-UMI"]["status"] == "fail"
    assert "time" in by_dataset["Hy-UMI"]["issues"]
    for row in manifest:
        assert (directory / row["data"]).is_file()
        root = directory / row["path"]
        disk, report = checks.check(root)
        assert report == load_json(directory / row["quality"])
        assert storage.slug(disk) == report["id"] == row["id"]
        assert row["status"] == report["status"]
        if disk.dataset == "FastUMI-100K":
            assert disk.meta["frame"]["status"] == "unverified"
            np.testing.assert_allclose(
                disk.signals[umi.STATE], load_json(samples.fast)["data"][umi.STATE]
            )
        if disk.dataset == "Hy-UMI":
            assert disk.timestamps[8] == disk.timestamps[7]


def test_hy_disk_roundtrip_and_audit(samples, tmp_path):
    (src,) = umi.load(samples.hy)
    anchored = frames.canonical(src)
    root = tmp_path / "unit"
    storage.write_unit(anchored, root)
    disk, report = checks.check(root)
    assert report["status"] == "pass"
    assert all(
        statuses(report)[k] == "pass"
        for k in ("storage", "time", "rotation", "basis", "target")
    )
    assert disk.task == src.task and disk.fps == src.fps
    assert disk.meta == anchored.meta
    np.testing.assert_array_equal(disk.timestamps, src.timestamps.astype("float32"))
    assert disk.signals.keys() == anchored.signals.keys()
    for k, arr in anchored.signals.items():
        expected = arr if arr.dtype.kind == "b" else arr.astype("float32")
        np.testing.assert_array_equal(disk.signals[k], expected)
    info = load_json(root / storage.META)
    assert info["total_frames"] == len(src.timestamps)
    assert info["custom"]["frame"]["scope"] == "episode_right_anchor"
    assert info["features"][umi.STATE]["names"][7:10] == [
        "right_x",
        "right_y",
        "right_z",
    ]
    stats = load_json(root / "meta/stats.json")
    np.testing.assert_allclose(
        stats[umi.STATE]["mean"], disk.signals[umi.STATE].astype(float).mean(0)
    )
    restored = frames.to_source(disk.signals[umi.STATE], disk.meta["frame"])
    np.testing.assert_allclose(
        restored.reshape(-1, 7)[:, :3],
        src.signals[umi.STATE].reshape(-1, 7)[:, :3],
        atol=2e-7,
    )


def test_wrong_action_fails_when_disk_values_disagree_with_cached_audit(
    samples, tmp_path
):
    episode = frames.canonical(next(umi.load(samples.hi)))
    assert episode.meta["action_audit"]["status"] == "passed"
    # Keep the stored metadata from a clean conversion but corrupt one valid target.
    episode.signals[umi.ACTION][1, 0] += 0.02
    storage.write_unit(episode, tmp_path)
    _, report = checks.check(tmp_path)
    assert report["status"] == "fail"
    assert statuses(report)["target"] == "fail"


def test_timestamp_gap_requires_review(samples, tmp_path):
    episode = frames.canonical(next(umi.load(samples.hi)))
    episode.timestamps[24:] += 1 / episode.fps
    storage.write_unit(episode, tmp_path)
    _, report = checks.check(tmp_path)
    assert report["status"] == statuses(report)["time"] == "review"


def test_ego_video_only_roundtrip_and_decode(samples, tmp_path, monkeypatch):
    # Browser previews are optional and must not be required for QA or original video access.
    monkeypatch.setattr(pipeline.shutil, "which", lambda _name: None)
    batch = pipeline.run([("ego", samples.ego)], tmp_path)
    assert not batch["errors"]
    (row,) = batch["rows"]
    root = tmp_path / row["path"]
    disk = storage.read_unit(root)
    info = load_json(root / storage.META)
    assert disk.kind == "ego" and disk.signals == {}
    assert (
        info["custom"]["has_action"] is False and info["custom"]["action_space"] is None
    )
    assert set(pq.ParquetFile(root / storage.DATA).schema_arrow.names) == set(
        storage.FIXED
    )
    assert not any(
        k.startswith(("action", "observation.state")) for k in info["features"]
    )
    assert storage.digest(next(iter(disk.videos.values()))) == storage.digest(
        samples.ego
    )
    assert row["status"] == "pass"
    assert statuses(row)["ego_schema"] == "pass"
    assert statuses(row)["video_cam_aux_0"] == "pass"
    assert not {"basis", "target", "joint", "rotation"}.intersection(statuses(row))
    assert row["n"] == 353 and row["features"] == []
    video = next(iter(disk.videos.values()))
    with video.open("ab") as f:
        f.write(b"tamper")
    with pytest.raises(ValueError):
        checks.check(root)


@pytest.mark.parametrize(
    "file",
    [
        storage.DATA,
        storage.META,
        storage.INDEX,
        storage.TASKS,
        "meta/source.json",
        "meta/stats.json",
    ],
)
def test_mutated_files_no_longer_pass_integrity_checks(samples, tmp_path, file):
    ep = frames.canonical(next(umi.load(samples.hi)))
    storage.write_unit(ep, tmp_path)
    # Trailing whitespace is valid JSON, so parsing alone cannot catch this change.
    with (tmp_path / file).open("ab") as f:
        f.write(b" ")
    with pytest.raises(ValueError):
        storage.read_unit(tmp_path)


def test_empty_batch_never_replaces_previous_success(samples, tmp_path):
    batch = pipeline.run([("umi", samples.hi)], tmp_path)
    before = (tmp_path / "current.json").read_bytes()
    empty = pipeline.run([], tmp_path)
    assert empty["token"] != batch["token"]
    assert (tmp_path / "current.json").read_bytes() == before
    directory = tmp_path / "runs" / empty["token"]
    assert not empty["rows"]
    assert all(
        not entries(directory, name) for name in ("manifest", "accepted", "quarantine")
    )


def test_bad_input_and_duplicates_do_not_displace_good_record(samples, tmp_path):
    bad = tmp_path / "malformed.json"
    bad.write_text("{")
    empty = tmp_path / "empty"
    empty.mkdir()
    batch = pipeline.run(
        [("umi", bad), ("umi", empty), ("umi", samples.hi), ("umi", samples.hi)],
        tmp_path,
    )
    assert len(batch["errors"]) == 3
    assert len(batch["rows"]) == 1 and batch["rows"][0]["status"] == "pass"
    directory = tmp_path / "runs" / batch["token"]
    (row,) = entries(directory, "accepted")
    assert row["id"] == batch["rows"][0]["id"]
    assert entries(directory, "quarantine") == []
    assert len(list(directory.rglob("quality.json"))) == 1
    assert len(load_json(directory / "audit.json")["errors"]) == 3


def test_all_imports_rejected_no_current_pointer(samples, tmp_path):
    batch = pipeline.run(
        [("umi", tmp_path / "missing.json"), ("ego", tmp_path / "missing.mp4")],
        tmp_path,
    )
    assert len(batch["errors"]) == 2 and not batch["rows"]
    assert not (tmp_path / "current.json").exists()
    assert not entries(tmp_path / "runs" / batch["token"], "accepted")
    with pytest.raises(ValueError):
        pipeline.run([("unknown_adapter", samples.hi)], tmp_path)


@pytest.mark.parametrize(
    "bad", ["empty", "length", "unsafe", "fps", "nan", "shape", "inf", "missing"]
)
def test_storage_rejects_malformed_episodes_before_creating_files(
    samples, tmp_path, bad
):
    ep = frames.canonical(next(umi.load(samples.hi)))
    if bad == "empty":
        ep = replace(ep, timestamps=np.array([]))
    elif bad == "length":
        ep.signals[umi.GRIP] = ep.signals[umi.GRIP][:-1]
    elif bad == "unsafe":
        ep = replace(ep, key="../escape")
    elif bad == "fps":
        ep.fps = 0
    elif bad == "nan":
        ep.timestamps[1] = np.nan
    elif bad == "shape":
        ep.signals[umi.STATE] = ep.signals[umi.STATE][:, :12]
    elif bad == "inf":
        ep.signals[umi.ACTION][0, 0] = np.inf
    else:
        del ep.signals[umi.STATE]
    with pytest.raises(ValueError):
        storage.write_unit(ep, tmp_path / "unit")
    assert not list(tmp_path.rglob("*.parquet"))


def test_ego_valid_nominal_rate_but_drifted_clock_is_rejected(
    samples, tmp_path, monkeypatch
):
    monkeypatch.setattr(pipeline.shutil, "which", lambda _name: None)
    clip = tmp_path / "offset.mp4"
    clip.write_bytes(samples.ego.read_bytes())
    # Each step is close to 30 Hz, but the sensor clock ends > 3 video frames late.
    sidecar = {"fps": 30, "timestamps": (np.arange(353) * 1.01 / 30).tolist()}
    clip.with_suffix(".json").write_text(json.dumps(sidecar))
    batch = pipeline.run([("ego", clip)], tmp_path / "out")
    (row,) = batch["rows"]
    assert statuses(row)["time"] == "pass"
    assert statuses(row)["video_cam_head_0"] == "fail"
    assert row["status"] == "fail"
    assert entries(tmp_path / "out" / "runs" / batch["token"], "accepted") == []


def test_reject_checksum_reference_outside_unit(samples, tmp_path):
    root = tmp_path / "unit"
    storage.write_unit(frames.canonical(next(umi.load(samples.hi))), root)
    unrelated = tmp_path / "outside.json"
    unrelated.write_text("{}")
    listed = load_json(root / "checksums.json")
    listed["../outside.json"] = storage.digest(unrelated)
    (root / "checksums.json").write_text(json.dumps(listed))
    with pytest.raises(ValueError):
        storage.read_unit(root)


def test_repeat_conversions_are_independent_snapshots(samples, tmp_path):
    one = pipeline.run([("umi", samples.hi)], tmp_path)
    directory = tmp_path / "runs" / one["token"]
    (old_row,) = entries(directory, "accepted")
    path = directory / old_row["data"]
    before = storage.digest(path)
    two = pipeline.run([("umi", samples.hi)], tmp_path)
    assert one["token"] != two["token"]
    assert load_json(tmp_path / "current.json")["token"] == two["token"]
    new_dir = tmp_path / "runs" / two["token"]
    (new_row,) = entries(new_dir, "accepted")
    assert new_row["id"] == old_row["id"]
    assert storage.digest(path) == before == storage.digest(new_dir / new_row["data"])
    assert (directory / "audit.json").is_file() and (new_dir / "audit.json").is_file()


@pytest.mark.parametrize("removed", ["all", storage.DATA, "meta/stats.json", "video"])
def test_hash_inventory_cannot_omit_required_files(samples, tmp_path, removed):
    if removed == "video":
        from pyramid.ego import load as load_ego

        (ep,) = load_ego(samples.ego)
    else:
        ep = frames.canonical(next(umi.load(samples.hi)))
    storage.write_unit(ep, tmp_path)
    listed = load_json(tmp_path / "checksums.json")
    if removed == "all":
        listed.clear()
    elif removed == "video":
        del listed[next(k for k in listed if k.endswith(".mp4"))]
    else:
        del listed[removed]
    (tmp_path / "checksums.json").write_text(json.dumps(listed))
    with pytest.raises(ValueError):
        storage.read_unit(tmp_path)


@pytest.mark.parametrize("failure", ["no_action", "no_valid_target"])
def test_absent_umi_target_evidence_is_not_an_automatic_pass(
    samples, tmp_path, failure
):
    doc = load_json(samples.hi)
    if failure == "no_action":
        for k in [umi.ACTION, umi.TARGET, "valid.action"]:
            del doc["data"][k]
    else:
        doc["data"]["valid.action"] = [False] * doc["episode"]["length"]
    source = tmp_path / "target.json"
    source.write_text(json.dumps(doc))
    run = pipeline.run([("umi", source)], tmp_path)
    (row,) = run["rows"]
    assert row["status"] == statuses(row)["target"] == "review"
    assert not entries(tmp_path / "runs" / run["token"], "accepted")


def test_failed_import_does_not_occupy_identical_episode_key(samples, tmp_path):
    doc = load_json(samples.hi)
    doc["info"]["fps"] = 0
    path = tmp_path / "invalid-fps.json"
    path.write_text(json.dumps(doc))
    batch = pipeline.run([("umi", path), ("umi", samples.hi)], tmp_path)
    assert len(batch["errors"]) == 1
    (row,) = batch["rows"]
    assert row["status"] == "pass"
    assert row["meta"]["source"] == samples.hi.name
    assert len(entries(tmp_path / "runs" / batch["token"], "accepted")) == 1

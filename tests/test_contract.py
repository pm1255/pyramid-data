"""Regression and fault injection on the public single-episode format."""

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from pyramid import checks, contract, frames, pipeline, storage, umi
from scripts.compare_contracts import compare


@pytest.fixture
def motion(tmp_path, samples):
    root = tmp_path / "motion"
    storage.write_unit(frames.canonical(next(umi.load(samples.hy))), root)
    return root


def read(path):
    return json.loads(path.read_bytes())


def change_row(path, **patch):
    rows = pq.ParquetFile(path).read().to_pylist()
    rows[0].update(patch)
    pq.write_table(pa.Table.from_pylist(rows), path)


@pytest.mark.parametrize("group", contract.GROUPS)
def test_reject_corrupt_artifact_in_each_group(motion, group):
    assert contract.inspect_contract(motion)["compliant"]
    info = read(motion / storage.META)
    if group == "structure":
        (motion / "data" / "extra.parquet").touch()
    elif group == "info_json":
        info["codebase_version"] = "v2"
    elif group == "data_parquet":
        table = pq.ParquetFile(motion / storage.DATA).read()
        pq.write_table(
            table.append_column("extra", pa.array(np.zeros(len(table)))),
            motion / storage.DATA,
        )
    elif group == "stats_json":
        stats = read(motion / contract.STATS)
        stats[umi.GRIP]["q90"][0] += 0.1
        storage.save(motion / contract.STATS, stats)
    elif group == "tasks_parquet":
        change_row(motion / storage.TASKS, task_index=1)
    elif group == "episodes_parquet":
        change_row(motion / storage.INDEX, **{"data/file_index": 4})
    elif group == "task_refs":
        table = pq.ParquetFile(motion / storage.DATA).read()
        idx = table.column_names.index("task_index")
        pq.write_table(
            table.set_column(
                idx, "task_index", pa.array(np.ones(len(table), dtype=np.int64))
            ),
            motion / storage.DATA,
        )
    elif group == "cameras":
        info["total_videos"] = 1
    elif group == "urdf":
        (motion / "meta/robot.urdf").write_text(
            '<robot name="test"><link name="a"/><link name="a"/></robot>'
        )
    elif group == "videos":
        (motion / "videos").mkdir()
        (motion / "videos/extra.mp4").touch()
    elif group == "coverage":
        change_row(motion / storage.INDEX, dataset_to_index=0)
    storage.save(motion / storage.META, info)
    report = contract.inspect_contract(motion)
    assert not report["compliant"] and report["n_fail"] > 0
    assert group in {f["group"] for f in report["findings"]}


def test_recomputed_checksum_does_not_hide_bad_statistics(motion):
    path = motion / contract.STATS
    stats = read(path)
    stats[umi.STATE]["count"] -= 1
    storage.save(path, stats)
    sums = read(motion / "checksums.json")
    sums[contract.STATS] = storage.digest(path)
    storage.save(motion / "checksums.json", sums)
    _, report = checks.check(motion, persist=False)
    assert report["status"] == "fail"
    assert not (motion / "contract.json").exists()
    assert not (motion / "quality.json").exists()


def test_external_result_is_additive(monkeypatch, motion):
    monkeypatch.setattr(
        checks,
        "legacy",
        lambda *args: dict(
            checked_groups=["other"], findings=[{"code": "warning"}], n_fail=0, n_warn=1
        ),
    )
    _, report = checks.check(motion, Path("."))
    assert report["status"] == "review"
    assert read(motion / "external-contract.json")["n_warn"] == 1
    assert read(motion / "contract.json")["compliant"]


def test_real_video_headers_and_optional_urdf(motion, samples):
    ep = frames.canonical(next(umi.load(samples.hy)))
    ep.videos = {"hand": samples.ego}
    root = motion.parent / "video"
    storage.write_unit(ep, root)
    # The file contains 353 frames at 30 Hz, with a different clock from this trajectory.
    assert {f["group"] for f in contract.inspect_contract(root)["findings"]} == {
        "videos"
    }
    urdf = motion / "meta/robot.urdf"
    urdf.write_text('<robot name="test"><link name="base"/></robot>')
    assert contract.inspect_contract(motion)["urdf"] == "present"
    urdf.write_text('<!DOCTYPE x><robot name="test"><link name="base"/></robot>')
    assert not contract.inspect_contract(motion)["compliant"]


def test_compare_and_skip_ego(tmp_path, samples):
    output = tmp_path / "workspace"
    batch = pipeline.run([("umi", samples.hy), ("ego", samples.ego)], output)
    folder = output / "runs" / batch["token"]
    assert batch["contract"] and not batch["errors"]
    assert len(list(folder.rglob("contract.json"))) == 1
    with pytest.raises(ValueError, match="external or historical"):
        compare(folder, output)
    file = next(folder.rglob("contract.json"))
    previous = read(file)
    previous.pop("engine")
    storage.save(file, previous)
    assert compare(folder, output) == dict(
        checked=1, video_only=1, different=0, outcomes={"pass -> pass": 1}
    )
    file = next(folder.rglob("contract.json"))
    report = compare(folder, output, full=True)
    assert report["source_checks"]["checked"] == 2
    assert report["source_checks"]["different"] == 0
    assert read(file) == previous
    saved = read(file)
    saved.update(n_fail=1, compliant=False)
    storage.save(file.with_name("external-contract.json"), saved)
    assert compare(folder, output)["different"] == 1
    with pytest.raises(ValueError, match="outside workspace"):
        compare(folder, tmp_path / "other")


def test_missing_inputs_report_errors(tmp_path):
    report = contract.inspect_contract(tmp_path)
    assert report["n_fail"] and not report["compliant"]


@pytest.mark.parametrize("defect", ["columns", "mask"])
def test_reject_semantic_corruption_after_rehash(motion, defect):
    if defect == "columns":
        name = storage.META
        info = read(motion / name)
        axes = info["features"][umi.STATE]["names"]
        axes[0], axes[7] = axes[7], axes[0]
        storage.save(motion / name, info)
    else:
        name = storage.DATA
        table = pq.ParquetFile(motion / name).read()
        idx = table.column_names.index("valid.frame")
        col = table["valid.frame"].to_pylist()
        col[0] = -1
        pq.write_table(
            table.set_column(idx, "valid.frame", pa.array(col)), motion / name
        )
    sums = read(motion / "checksums.json")
    sums[name] = storage.digest(motion / name)
    storage.save(motion / "checksums.json", sums)
    assert {f["group"] for f in contract.inspect_contract(motion)["findings"]} == {
        "data_parquet"
    }

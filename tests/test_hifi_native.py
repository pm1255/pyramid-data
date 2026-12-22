"""Offline native HiFi tests using the pinned 20D sample, split across files."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from pyramid import hifi

SOURCE = Path(__file__).resolve().parents[1] / "sources" / "hifi"
pytestmark = pytest.mark.skipif(
    not (SOURCE / "sample.parquet").is_file(), reason="Optional native HiFi sample"
)


def part(root, chunk="0000", number="0000"):
    directory = root / f"chunk-{chunk}" / f"part-{number}"
    (directory / "meta").mkdir(parents=True)
    data = directory / "data/chunk-000"
    data.mkdir(parents=True)
    original = json.loads((SOURCE / "source.json").read_bytes())
    source = pq.ParquetFile(SOURCE / "sample.parquet").read()
    info = {
        k: original[k] for k in ("robot_type", "fps", "state_layout", "action_layout")
    }
    schema = {}
    for field in source.schema:
        vector = pa.types.is_list(field.type) or pa.types.is_fixed_size_list(field.type)
        element = field.type.value_type if vector else field.type
        schema[field.name] = {
            "shape": [20] if vector else [1],
            "dtype": str(element.to_pandas_dtype()().dtype),
        }
    info.update(
        features=schema,
        codebase_version="v3.0",
        total_frames=len(source),
        total_episodes=3,
    )
    (directory / "meta/info.json").write_text(json.dumps(info))
    tasks = [
        {"task_index": int(i), "task": value} for i, value in original["tasks"].items()
    ]
    pq.write_table(pa.Table.from_pylist(tasks), directory / "meta/tasks.parquet")
    # Place a file boundary inside episode 1 and row-group boundaries inside all episodes.
    pq.write_table(source.slice(0, 600), data / "file-000.parquet", row_group_size=91)
    pq.write_table(source.slice(600), data / "file-001.parquet", row_group_size=96)
    return directory


def test_native_streaming_preserves_signals_and_provenance(tmp_path, monkeypatch):
    root = part(tmp_path)
    expected = list(hifi.load(SOURCE, ids=[0, 1, 3]))
    calls = []
    real_reader = pq.ParquetFile

    def reader(path, *args, **kwargs):
        if Path(path).name.startswith("file-"):
            calls.append(Path(path).name)
        return real_reader(path, *args, **kwargs)

    monkeypatch.setattr(pq, "ParquetFile", reader)
    actual = list(hifi.load(root))
    assert calls == ["file-000.parquet", "file-001.parquet"]
    assert len(actual) == len(expected) == 3
    for ep, original in zip(actual, expected, strict=True):
        assert (
            ep.task == original.task
            and ep.key == original.key
            and ep.fps == original.fps
        )
        assert ep.meta["source"] == original.meta["source"]
        assert ep.meta["frame"] == original.meta["frame"]
        assert ep.meta["action_semantics"] == "absolute_next_pose"
        np.testing.assert_array_equal(ep.timestamps, original.timestamps)
        for k, x in original.signals.items():
            np.testing.assert_array_equal(ep.signals[k], x)
        for relative, digest in ep.meta["source_sha256"].items():
            assert digest == hashlib.sha256((root / relative).read_bytes()).hexdigest()
    assert len(actual[1].meta["source_sha256"]) == 4
    assert (
        len(actual[0].meta["source_sha256"])
        == len(actual[2].meta["source_sha256"])
        == 3
    )


def test_root_chunk_part_selection_and_noncolliding_ids(tmp_path):
    first = part(tmp_path)
    part(tmp_path, number="0001")
    part(tmp_path, chunk="0002")
    assert len(list(hifi.load(first, ids=[1]))) == 1
    assert len(list(hifi.load(first.parent, ids=[1]))) == 2
    selected = list(hifi.load(tmp_path, ids=[1, 3]))
    assert len({ep.key for ep in selected}) == len(selected) == 6
    assert all(ep.meta["source_episode"] in (1, 3) for ep in selected)
    assert list(hifi.load(first, ids=[])) == []
    with pytest.raises(ValueError):
        list(hifi.load(first, ids=[2]))
    assert [ep.meta["source_episode"] for ep in hifi.load(SOURCE)] == [1, 3]
    assert [ep.meta["source_episode"] for ep in hifi.load(SOURCE, ids=[3, 0])] == [3, 0]


@pytest.mark.parametrize(
    "bad", ["axis", "width", "unit", "owner", "type", "length", "task", "gap"]
)
def test_reject_wrong_native_metadata_or_incomplete_episode(tmp_path, bad):
    root = part(tmp_path)
    src = root / "meta/info.json"
    info = json.loads(src.read_bytes())
    if bad == "axis":
        info["state_layout"]["rotation_6d_layout"] = "first_two_columns"
    elif bad == "width":
        info["features"]["action"]["shape"] = [16]
    elif bad == "unit":
        info["action_layout"]["gripper_unit"] = "m"
    elif bad == "owner":
        info["repo"] = "other/other"
    elif bad == "type":
        info["robot_type"] = "unknown"
    elif bad == "length":
        info["total_frames"] += 2
    elif bad == "task":
        pq.write_table(
            pa.table({"task_index": [0, 0], "task": ["one", "two"]}),
            root / "meta/tasks.parquet",
        )
    else:
        path = root / "data/chunk-000/file-001.parquet"
        table = pq.ParquetFile(path).read()
        pq.write_table(table.slice(1), path)
    src.write_text(json.dumps(info))
    with pytest.raises(ValueError):
        list(hifi.load(root))

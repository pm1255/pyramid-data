"""Exercise the real SO follower sample and reject inconsistent episode boundaries."""

import json
import shutil
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

from pyramid.robot import REVISION, load
from pyramid.storage import read_unit, write_unit
from scripts import fetch_robot

SOURCE = Path(__file__).resolve().parents[1] / "sources" / "robot"
pytestmark = pytest.mark.skipif(
    not (SOURCE / "meta/info.json").is_file(),
    reason="Optional SO-101 from scripts/fetch_robot.py",
)


def test_robot_original_episode_indices_and_trajectories():
    fetch_robot.fetch(SOURCE, verify_only=True)
    examples = list(load(SOURCE))
    assert [ep.key for ep in examples] == ["ep000000", "ep000001"]
    assert all(ep.kind == "robot" and ep.fps == 15 and not ep.videos for ep in examples)
    for i, ep in enumerate(examples):
        assert len(ep.timestamps) == 597
        assert ep.meta["unit_verified"] is False
        assert ep.meta["gripper"]["open_direction"] == "unknown"
        assert ep.meta["source_index_range"] == [i * 597, (i + 1) * 597]
        assert ep.meta["revision"] == REVISION == fetch_robot.REVISION
        raw = pq.read_table(
            SOURCE / ep.meta["source_parquet"], filters=[("episode_index", "=", i)]
        )
        np.testing.assert_array_equal(ep.timestamps, raw["timestamp"].to_numpy())
        for name in ("observation.state", "action"):
            x = np.stack(raw[name].to_numpy())
            np.testing.assert_array_equal(ep.signals[name + ".gripper"], x[:, 5:6])
            np.testing.assert_allclose(
                ep.signals[name + ".joint_position"], np.deg2rad(x[:, :5]), atol=1e-7
            )


def test_robot_native_mode_and_nonsequential_selection():
    episodes = list(load(SOURCE, [4, 2], convert_degrees=False))
    assert [ep.key for ep in episodes] == ["ep000004", "ep000002"]
    for ep in episodes:
        assert ep.meta["joint_unit"] == "source_native"
        raw = pq.read_table(
            SOURCE / ep.meta["source_parquet"],
            filters=[("episode_index", "=", ep.meta["source_episode"])],
        )
        for name in ("observation.state", "action"):
            reconstructed = np.column_stack(
                [ep.signals[name + ".joint_position"], ep.signals[name + ".gripper"]]
            )
            np.testing.assert_array_equal(reconstructed, np.stack(raw[name].to_numpy()))


def test_robot_roundtrip_keeps_review_marker(tmp_path):
    ep = next(load(SOURCE))
    write_unit(ep, tmp_path)
    saved = read_unit(tmp_path)
    assert saved.meta == ep.meta and not saved.meta["unit_verified"]
    for name in ep.signals:
        np.testing.assert_array_equal(saved.signals[name], ep.signals[name])


@pytest.mark.parametrize("ids", [(), (1, 1), (90,)])
def test_robot_unknown_or_repeated_ids(ids):
    with pytest.raises(ValueError):
        list(load(SOURCE, ids))


def test_robot_unknown_motor_is_rejected(tmp_path):
    shutil.copytree(SOURCE, tmp_path, dirs_exist_ok=True)
    info = tmp_path / "meta" / "info.json"
    content = json.loads(info.read_text())
    content["features"]["action"]["names"][-1] = "unknown"
    info.write_text(json.dumps(content))
    with pytest.raises(ValueError, match="motor"):
        next(load(tmp_path))
    with pytest.raises(ValueError, match="SHA-256"):
        fetch_robot.fetch(tmp_path, verify_only=True)


def test_robot_rejects_shuffled_frame(tmp_path):
    shutil.copytree(SOURCE, tmp_path, dirs_exist_ok=True)
    p = tmp_path / "data/chunk-000/file-000.parquet"
    t = pq.ParquetFile(p).read()
    pq.write_table(t.take([1, 0, *range(2, len(t))]), p)
    with pytest.raises(ValueError, match="frame index"):
        next(load(tmp_path))

"""Offline EgoTouch integration and local video adapter checks."""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from pyramid.ego import load
from scripts import fetch_ego

ROOT = Path(__file__).resolve().parents[1] / "sources" / "ego"
SAMPLE = ROOT / "episode_000905.mp4"


@pytest.mark.skipif(
    not SAMPLE.is_file(), reason="Optional real clips from scripts/fetch_ego.py"
)
def test_ego_real_clips_decode_and_match_upstream_without_robot_actions():
    fetch_ego.fetch(ROOT, verify_only=True)
    episodes = list(load(ROOT))
    assert [ep.key for ep in episodes] == ["ep000905", "ep001096"]
    for ep, count in zip(episodes, [353, 328], strict=True):
        assert ep.kind == "ego" and ep.dataset == "egotouch"
        assert ep.meta["revision"] == fetch_ego.REVISION
        assert ep.meta["license"] == "MIT"
        assert ep.meta["source_has_action"] is False
        assert ep.meta["action_space"] is None and ep.signals == {}
        assert list(ep.videos) == ["cam_aux_0"] and ep.meta["camera_mount"] == "chest"
        assert ep.task.startswith("Home/")
        assert ep.meta["timestamp_source"] == "mp4_pts"
        assert ep.fps == ep.meta["video_fps"] == 30
        np.testing.assert_allclose(ep.timestamps, np.arange(count) / 30, atol=1e-7)
        json.dumps(ep.meta, allow_nan=False)


def test_ego_local_mp4_without_metadata_and_nonascii_paths(samples, tmp_path):
    for folder in ("甲", "乙"):
        path = tmp_path / folder / "操作.MP4"
        path.parent.mkdir()
        shutil.copyfile(samples.ego, path)
    first, second = load(tmp_path)
    assert first.key != second.key and first.key.isascii()
    assert first.dataset == "local_ego"
    assert first.task == "" and not first.signals
    assert first.meta["license"] is None and first.meta["url"] is None
    assert len(first.timestamps) == 353


def test_ego_sidecar_preserves_irregular_timing_with_origin(samples, tmp_path):
    path = tmp_path / "item.mp4"
    shutil.copyfile(samples.ego, path)
    times = 1234.5 + np.arange(353) / 30
    times[154:] += 0.01
    sidecar = {
        "task": "将物品放入柜子",
        "timestamps": times.tolist(),
        "camera_mount": "head",
    }
    path.with_suffix(".json").write_text(json.dumps(sidecar))
    ep = next(load(path))
    assert ep.meta["time_origin_seconds"] == 1234.5
    assert ep.meta["timestamp_source"] == "sidecar_seconds"
    assert ep.task == sidecar["task"]
    assert ep.videos["cam_head_0"] == path
    np.testing.assert_array_equal(ep.timestamps, times - times[0])


@pytest.mark.parametrize(
    "sidecar, reason",
    [
        ({"timestamps": [1, 2]}, "timestamp"),
        ({"length": 123}, "length"),
        ({"sha256": "wrong"}, "SHA-256"),
        ({"fps": 0}, "invalid fps"),
        ({"key": "../output"}, "unsafe"),
    ],
)
def test_ego_rejects_invalid_sidecar(samples, tmp_path, sidecar, reason):
    path = tmp_path / "item.mp4"
    shutil.copyfile(samples.ego, path)
    path.with_suffix(".json").write_text(json.dumps(sidecar))
    with pytest.raises(ValueError, match=reason):
        next(load(path))


def test_ego_rejects_colliding_keys(samples, tmp_path):
    for name in ("one", "two"):
        path = tmp_path / f"{name}.mp4"
        shutil.copyfile(samples.ego, path)
        path.with_suffix(".json").write_text('{"key":"same"}')
    with pytest.raises(ValueError, match="duplicate"):
        list(load(tmp_path))


def test_ego_fetch_offline_immutable_and_no_unverified_download(tmp_path, monkeypatch):
    def fake_download(command, *, check):
        assert check and f"/resolve/{fetch_ego.REVISION}/" in command[-1]
        Path(command[command.index("--output") + 1]).write_bytes(b"wrong content")

    monkeypatch.setattr(fetch_ego.subprocess, "run", fake_download)
    with pytest.raises(ValueError, match="SHA-256"):
        fetch_ego.fetch(tmp_path)
    assert not list(tmp_path.rglob("*.mp4"))
    existing = tmp_path / SAMPLE.name
    existing.write_bytes(b"existing content")
    with pytest.raises(ValueError, match="SHA-256"):
        fetch_ego.fetch(tmp_path)
    assert existing.read_bytes() == b"existing content"

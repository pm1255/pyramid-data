"""Regression checks against an unmodified ALOHA demonstration."""

import json
import shutil
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq
import pytest

from pyramid.sim import REVISION, load
from scripts import fetch_sim

SAMPLE = Path(__file__).resolve().parents[1] / "sources" / "sim"
pytestmark = pytest.mark.skipif(
    not (SAMPLE / "meta/info.json").is_file(),
    reason="Optional ALOHA from scripts/fetch_sim.py",
)


def test_sim_uses_true_control_and_preserves_values():
    fetch_sim.fetch(SAMPLE, verify_only=True)
    ep = next(load(SAMPLE))
    assert ep.key == "ep000000" and ep.kind == "sim"
    assert ep.fps == 50 and len(ep.timestamps) == 400
    assert "cube" in ep.task
    assert ep.meta["revision"] == REVISION == fetch_sim.REVISION
    json.dumps(ep.meta, allow_nan=False)
    raw = pq.read_table(SAMPLE / ep.meta["source_parquet"])
    np.testing.assert_array_equal(ep.timestamps, raw["timestamp"].to_numpy())
    for key in ("observation.state", "action"):
        values = np.stack(raw[key].to_numpy())
        np.testing.assert_array_equal(ep.signals[key + ".gripper"], values[:, [6, 13]])
        np.testing.assert_array_equal(
            ep.signals[key + ".joint_position"], np.delete(values, [6, 13], axis=1)
        )
    assert ep.signals["action.gripper"].max() > 1  # source overshoot is not clipped


def test_sim_checks_entire_video_against_trajectory():
    ep = next(load(SAMPLE))
    with av.open(str(ep.videos["cam_ext_0"])) as video:
        stream = video.streams.video[0]
        codec = stream.codec_context
        assert (codec.width, codec.height) == (640, 480)
        assert float(stream.average_rate) == ep.fps
        times = [frame.time for frame in video.decode(video=0)]
    np.testing.assert_allclose(times, ep.timestamps, rtol=0, atol=1e-6)


def test_sim_rejects_unknown_motor_and_preserves_bad_file(tmp_path):
    shutil.copytree(SAMPLE, tmp_path, dirs_exist_ok=True)
    path = tmp_path / "meta" / "info.json"
    info = json.loads(path.read_text())
    info["features"]["action"]["names"]["motors"][6] = "unknown"
    altered = json.dumps(info)
    path.write_text(altered)
    with pytest.raises(ValueError, match="unexpected motor"):
        next(load(tmp_path))
    with pytest.raises(ValueError, match="SHA-256"):
        fetch_sim.fetch(tmp_path)
    assert path.read_text() == altered


def test_sim_rejects_inconsistent_length(tmp_path):
    shutil.copytree(SAMPLE, tmp_path, dirs_exist_ok=True)
    path = tmp_path / "meta" / "episodes.jsonl"
    first = json.loads(path.read_text().splitlines()[0])
    first["length"] -= 1
    path.write_text(json.dumps(first))
    with pytest.raises(ValueError, match="length mismatch"):
        next(load(tmp_path))


def test_sim_rejects_missing_video(tmp_path):
    shutil.copytree(SAMPLE / "data", tmp_path / "data")
    shutil.copytree(SAMPLE / "meta", tmp_path / "meta")
    with pytest.raises(FileNotFoundError, match="episode_000000.mp4"):
        next(load(tmp_path))


def test_sim_downloader_publishes_only_correct_hashes(tmp_path, monkeypatch):
    def simulated_curl(command, *, check):
        assert check and "https://huggingface.co/" in command[-1]
        rel = command[-1].split(f"/resolve/{REVISION}/")[1]
        target = Path(command[command.index("--output") + 1])
        if rel.endswith(".mp4"):
            target.write_bytes(b"broken video")
        else:
            shutil.copyfile(SAMPLE / rel, target)

    monkeypatch.setattr(fetch_sim.subprocess, "run", simulated_curl)
    with pytest.raises(ValueError, match="SHA-256"):
        fetch_sim.fetch(tmp_path)
    assert (tmp_path / "meta/info.json").exists()
    assert not list(tmp_path.rglob("*.mp4"))

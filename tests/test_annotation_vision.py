"""Offline visual boundary, official CLI contract, and observed endpoint tests."""

from pathlib import Path
from types import SimpleNamespace
import json

import cv2
import numpy as np
import pytest

from pyramid.annotation import vision as v


def event(i, score=0.7, source="motion"):
    return dict(frame=i, score=score, source=source, reason="candidate")


def test_local_motion_start_stop_and_static():
    frames = []
    t = np.arange(75) / 25
    for i in range(len(t)):
        img = np.zeros((80, 128, 3), np.uint8)
        x = 10 + 2 * max(min(i - 15, 20), 0) - max(0, i - 50)
        img[30:48, x : x + 20] = 200
        frames.append(img)
    proposals = v.visual_events(frames, t, camera="cam_ext_0")
    assert all(
        0 <= p["score"] <= 1 and p["source"] == "visual:cam_ext_0" for p in proposals
    )
    for expected in (15, 35, 50):
        assert any(abs(p["frame"] - expected) <= 3 for p in proposals)
    assert v.visual_events([frames[0]] * len(t), t) == []
    assert v.visual_events([], []) == []
    json.dumps(proposals, allow_nan=False)


def test_hard_cut_without_optical_flow():
    black = np.zeros((32, 48, 3), np.uint8)
    events = v.visual_events([black] * 10 + [255 - black] * 10, np.arange(20) / 10)
    assert [e["frame"] for e in events] == [10]


@pytest.mark.parametrize("times", [[0, 0], [0, 1, 0.5], [0, np.inf], [np.nan]])
def test_bad_timestamp(times):
    with pytest.raises(ValueError):
        v.fuse(times, [])


def test_fusion_cross_source_suppression_and_coverage():
    times = np.arange(101) / 25
    proposals = [
        event(2),
        event(15, 0.7),
        event(17, 0.9, "gripper"),
        event(40, 0.36, "motion"),
        event(41, 0.35, "visual:top"),
        event(60, 0.25, "vaga_abd"),
        event(83, 0.1),
        event(100),
    ]
    kept = v.fuse(times, proposals)
    assert kept == [0, 17, 40, 60, 100]
    assert kept == v.fuse(times, list(reversed(proposals)))
    assert v.fuse(times, [event(60, 0.36)] * 4) == [0, 100]
    assert v.fuse(times, [event(20, 1, "validity"), event(22, 1, "validity")]) == [
        0,
        20,
        22,
        100,
    ]
    assert v.fuse([], []) == [] and v.fuse([1], []) == [0]
    long = np.arange(501) / 25
    ends = v.fuse(long, [])
    assert np.diff(long[ends]).max() <= 5
    assert [k for a, b in zip(ends, ends[1:]) for k in range(a, b)] == list(range(500))


@pytest.mark.parametrize(
    "proposal", [event(-1), event(11), event(1, np.nan), event(1, 2), event(1.5)]
)
def test_bad_event(proposal):
    with pytest.raises(ValueError):
        v.fuse(np.arange(10), [proposal])


def test_goal_uses_exact_end_state_rgb_and_relative_paths(tmp_path):
    frames = [
        np.full((28, 40, 3), c, np.uint8)
        for c in [(10, 0, 255), (10, 245, 10), (250, 10, 0)]
    ]
    tasks = [
        dict(id="s01", start=0, end=1),
        dict(id="s02", start=1, end=2, outcome="unknown"),
    ]
    videos = {"top": frames, "wrist": frames[::-1]}
    out = v.goal_images(videos, tasks, tmp_path)
    assert v.goal_images({}, tasks, tmp_path) == []
    for k, item in enumerate(out):
        assert item["frame"] == k + 1 and item["subtask_id"] == tasks[k]["id"]
        for name, file in item["images"].items():
            assert not Path(file).is_absolute()
            image = cv2.imread(str(tmp_path / file))[:, :, ::-1]
            np.testing.assert_allclose(image, videos[name][k + 1], atol=4)


def test_refuse_unaligned_rgb_and_unsafe_goals(tmp_path):
    rgb = np.zeros((24, 24, 3), np.uint8)
    for invalid in [rgb[:, :, 0], rgb.astype(float), rgb[:0]]:
        with pytest.raises(ValueError):
            v.visual_events([invalid], [0])
    with pytest.raises(ValueError):
        v.visual_events([rgb], [0, 1])
    with pytest.raises(ValueError):
        v.goal_images({"main": [rgb] * 3, "left": [rgb] * 2}, [], tmp_path)
    for sid, end in [("../bad", 1), ("x", 2), ("x", 0)]:
        with pytest.raises(ValueError):
            v.goal_images(
                {"main": [rgb] * 2}, [dict(id=sid, start=0, end=end)], tmp_path
            )


def test_vaga_cli_offline_contract(tmp_path, monkeypatch):
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(
        json.dumps({"architecture": "VAGA-ABD", "multiview": True})
    )
    (model / "model.safetensors").write_bytes(b"fixture")
    views = {
        k: tmp_path / f"{k}.mp4"
        for k in ["cam_head_0", "cam_wrist_left", "cam_wrist_right"]
    }
    for file in views.values():
        file.touch()
    ep = SimpleNamespace(videos=views, timestamps=np.arange(10) / 25)
    with pytest.raises(ValueError, match="SHA-256"):
        v.abd_events(ep, model)
    monkeypatch.setattr(v, "ABD_SHA256", v.hashlib.sha256(b"fixture").hexdigest())
    monkeypatch.setenv("VAGA_ABD_EXECUTABLE", "/test/vaga-abd")

    def fake(args, **opts):
        assert args[0] == "/test/vaga-abd" and opts["env"]["HF_HUB_OFFLINE"] == "1"
        assert args[args.index("--main") + 1] == str(views["cam_head_0"].resolve())
        for side in ("left", "right"):
            assert args[args.index(f"--{side}-wrist") + 1] == str(
                views[f"cam_wrist_{side}"].resolve()
            )
        folder = Path(args[args.index("--output") + 1])
        data = dict(
            id="clip", schema_version="vaga_abd.v1", frame_count=10, boundaries=[4]
        )
        (folder / "clip.json").write_text(json.dumps(data))
        scores = np.zeros(10)
        scores[4] = 0.65
        np.savez(folder / "clip.npz", scores=scores, timestamps=ep.timestamps + 8)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(v.subprocess, "run", fake)
    (candidate,) = v.abd_events(ep, model)
    assert (
        candidate["frame"] == 4
        and candidate["score"] == 0.65
        and candidate["source"] == "vaga_abd"
    )


@pytest.mark.parametrize("fault", ["nan", "drift", "length", "indices"])
def test_bad_abd_output(tmp_path, fault):
    t = np.arange(10) / 25
    result = dict(
        id="clip", schema_version="vaga_abd.v1", frame_count=10, boundaries=[4]
    )
    scores = np.zeros(10)
    times = t.copy()
    if fault == "nan":
        scores[4] = np.nan
    if fault == "drift":
        times[4:] += 0.2
    if fault == "length":
        result["frame_count"] = 5
    if fault == "indices":
        result["boundaries"] = [2, 2]
    (tmp_path / "clip.json").write_text(json.dumps(result))
    np.savez(tmp_path / "clip.npz", scores=scores, timestamps=times)
    with pytest.raises(ValueError):
        v._abd_results(tmp_path, t)

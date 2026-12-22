"""Local raw-video packaging, without running inference or uploading video."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import yaml

av = pytest.importorskip("av")
e2r = pytest.importorskip("pyramid.e2r_bundle")


def write_video(path):
    with av.open(str(path), "w") as out:
        s = out.add_stream("libx264", rate=30, options={"crf": "0"})
        codec = s.codec_context
        codec.width, codec.height, codec.pix_fmt = 64, 48, "yuv420p"
        for i in range(12):
            data = np.full((72, 64), 128, dtype=np.uint8)
            data[:48] = 20 + i
            frame = av.VideoFrame.from_ndarray(data, format="yuv420p")
            for packet in s.encode(frame):
                out.mux(packet)
        for packet in s.encode():
            out.mux(packet)


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    root = tmp_path / "root"
    root.mkdir()
    source = root / "raw example.mp4"
    write_video(source)
    clip = dict(
        id="ego/example/001",
        kind="ego",
        source="pass",
        grade="A",
        isolated=False,
        fps=30.0,
        frames=12,
        videos={"cam_head_0": "../../raw%20example.mp4"},
        tasks=[
            dict(id="s1", a=0, b=2, reason="未通过", rejected=True),
            dict(id="s2", a=2, b=5, goal="拿杯子", proof=[2, 4, 5], outcome="succeeded"),
            dict(id="s3", a=5, b=8, goal="放下", proof=[6, 8], outcome="unknown"),
            dict(id="s4", a=8, b=11, reason="标签隔离"),
        ],
    )
    report = dict(token="fixture", clips=[clip], preview=False)
    monkeypatch.setattr(e2r.gpu_report, "collect", lambda root: deepcopy(report))
    return root, source, clip, tmp_path / "output", report


def test_only_published_frames_reindexed_and_checksummed(inputs):
    root, source, clip, dest, _ = inputs
    dest.mkdir()
    original = source.read_bytes()
    m = e2r.bundle(source, clip, dest, root=root)
    assert source.read_bytes() == original
    assert json.loads((dest / "manifest.json").read_text()) == m
    assert m["source_sha256"] == hashlib.sha256(original).hexdigest()
    assert m["demos"][0]["evidence_frames"] == [0, 2, 3]
    assert [d["task_id"] for d in m["demos"]] == ["s2", "s3"]
    assert "未通过" not in str(m) and "标签隔离" not in str(m)
    assert len(list(dest.rglob("*.mp4"))) == 2
    for d in m["demos"]:
        folder = dest / d["directory"]
        a, b = d["source_start_frame"], d["source_end_frame"]
        with av.open(str(folder / "input.mp4")) as f:
            assert len(f.streams) == 1 and f.streams.video[0].average_rate == 30
            frames = list(f.decode(video=0))
            assert [int(fr.to_ndarray(format="yuv420p")[0, 0]) for fr in frames] == list(
                range(20 + a, 21 + b)
            )
            np.testing.assert_allclose([fr.time for fr in frames], np.arange(4) / 30)
        raw = json.loads((folder / "subtask_processor/subtasks.json").read_text())
        assert (folder / "subtask_processor" / raw["video_path"]).resolve() == folder / "input.mp4"
        assert raw["total_frames"] == d["frames"] == 4 and raw["n_subtasks"] == 1
        [sub] = raw["subtasks"]
        assert sub["start_frame"] == 0 and sub["end_frame"] == 3
        assert (
            sub["description"]
            == json.loads((folder / "info.json").read_text())["text"]
            == d["goal"]
        )
        assert "vlm_verified" not in sub
    for name, sha in m["files"].items():
        assert hashlib.sha256((dest / name).read_bytes()).hexdigest() == sha
    cfg = yaml.safe_load((dest / "raw.yaml").read_text())
    assert cfg["mode"] == e2r.STAGES and "subtask" not in cfg["mode"]
    assert not cfg["known_intrinsics"] and not cfg["use_calibration_base"]
    assert cfg["robot"] == "Panda" and cfg["camera_intrinsics"] == ""


@pytest.mark.parametrize(
    "field,value",
    [
        ("kind", "sim"),
        ("source", "fail"),
        ("isolated", True),
        ("grade", "D"),
        ("tasks", [{"id": "s1", "a": 0, "b": 1, "reason": "未审核"}]),
        ("tasks", [{"id": "s1", "a": 0, "b": 12, "goal": "越界", "proof": [1]}]),
        ("tasks", [{"id": "s1", "a": 1, "b": 10, "goal": "证据越界", "proof": [0]}]),
        ("fps", 29.0),
        ("frames", 13),
        ("frames", 10),
    ],
)
def test_isolation_and_time_gates_leave_no_partial_bundle(inputs, field, value):
    root, source, clip, dest, _ = inputs
    clip[field] = value
    with pytest.raises(ValueError):
        e2r.bundle(source, clip, dest, root=root)
    assert not dest.exists() and not list(dest.parent.glob(".e2r-*"))


def test_reject_preview_tampering_and_mismatched_source(inputs):
    root, source, clip, dest, report = inputs
    report["preview"] = True
    with pytest.raises(ValueError, match="正式发布"):
        e2r.bundle(source, clip, dest, root=root)
    report["preview"] = False
    forged = deepcopy(clip)
    forged["tasks"][1]["goal"] = "未发布替换"
    with pytest.raises(ValueError, match="正式发布"):
        e2r.bundle(source, forged, dest, root=root)
    other = root / "other.mp4"
    other.write_bytes(b"another video")
    with pytest.raises(ValueError, match="摘要"):
        e2r.bundle(other, clip, dest, root=root)
    assert not dest.exists()


def test_cli_preserves_nonempty_output(inputs, monkeypatch):
    root, source, clip, dest, _ = inputs
    monkeypatch.setattr(
        sys, "argv", ["bundle", "--episode", clip["id"], "--root", str(root), "--output", str(dest)]
    )
    e2r.main()
    before = (dest / "manifest.json").read_bytes()
    with pytest.raises(ValueError, match="空目录"):
        e2r.bundle(source, clip, dest, root=root)
    assert before == (dest / "manifest.json").read_bytes()


def test_upstream_reads_local_raw_without_loading_model(inputs):
    pytest.importorskip("ego2robot")
    for package in ("omegaconf", "cv2", "mediapy", "natsort"):
        pytest.importorskip(package)
    from omegaconf import OmegaConf
    from ego2robot.pipeline import get_demo_folders, resolve_modes
    from ego2robot.processors.depth_pose_processor import DepthPoseProcessor
    from ego2robot.processors.subtask_processor import SubtaskProcessor

    root, source, clip, dest, _ = inputs
    e2r.bundle(source, clip, dest, root=root)
    cfg = OmegaConf.load(dest / "raw.yaml")
    demo = str(dest / "0")
    cfg.data_root_dir = cfg.processed_data_root_dir = str(dest)
    cfg._demo_dir = demo
    assert get_demo_folders(cfg) == [demo] and resolve_modes(cfg) == e2r.STAGES
    assert SubtaskProcessor.check_exists(demo, cfg)
    depth = DepthPoseProcessor(cfg)
    frames, fps = depth._load_frames(demo)
    assert len(frames) == 4 and fps == 30 and depth._model is None


def test_published_egotouch_if_available(tmp_path):
    root = e2r.gpu_report.DEFAULT_ROOT
    if not (root / "annotations/current.json").exists():
        pytest.skip("本地没有已发布批次")
    report = e2r.gpu_report.collect()
    clip = next(
        (
            c
            for c in report["clips"]
            if c["id"] == "ego/egotouch/ep000905" and any(t.get("goal") for t in c["tasks"])
        ),
        None,
    )
    if not clip:
        pytest.skip("当前批次无已发布的 EgoTouch 905")
    source = Path(__file__).resolve().parents[1] / "sources/ego/episode_000905.mp4"
    m = e2r.bundle(source, clip, tmp_path / "sample")
    assert m["license"] == "MIT" and "LICENSE-TOUCHANYTHING.txt" in m["files"]
    exported = [(d["task_id"], d["source_start_frame"], d["source_end_frame"]) for d in m["demos"]]
    assert exported == [(t["id"], t["a"], t["b"]) for t in clip["tasks"] if t.get("goal")]

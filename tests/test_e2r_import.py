"""Offline Ego2Robot writer compatibility, provenance and rejection tests."""

import json
from pathlib import Path
import subprocess
import sys

import av
import numpy as np
import pytest

from pyramid import storage
from pyramid.e2r_import import export_unit, load

N = 6


def overlay(path, n=N):
    with av.open(str(path), "w") as f:
        stream = f.add_stream("mpeg4", rate=20)
        stream.codec_context.width = 64
        stream.codec_context.height = 48
        stream.codec_context.pix_fmt = "yuv420p"
        for i in range(n):
            rgb = np.full((48, 64, 3), 40 + i * 16, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            for packet in stream.encode(frame):
                f.mux(packet)
        for packet in stream.encode():
            f.mux(packet)


@pytest.fixture
def pair(tmp_path):
    npz = tmp_path / "training_data_Panda_shoulders.npz"
    video = tmp_path / "video_overlay_Panda_shoulders.mp4"
    overlay(video)
    td = {
        "valid": np.array([1, 1, 1, 1, 0, 1], bool),
        "valid_left": np.array([1, 1, 1, 0, 1, 1], bool),
        "valid_right": np.ones(N, bool),
        "frame_indices": np.arange(N),
        "source_frame_indices": np.array([0, 1, 2, 4, 5, 6]),
        "hand_detected_left": np.ones(N, bool),
        "hand_detected_right": np.ones(N, bool),
        "both_hands_nd": np.zeros(N, bool),
        "is_blend": np.zeros(N, bool),
        "coverage": np.full(N, 0.25),
        "overlap_ratio": np.array([0, 0, 0, 0, 2, 0]),
        "base_search_err": np.array(0.001),
        "base_search_time": np.array(5.2),
    }
    for side, k in zip(("left", "right"), (1, -1)):
        p = np.column_stack([np.arange(N) * 0.01, np.full(N, k * 0.1), np.full(N, 0.3)])
        q = np.tile(np.array([0.5, 0.5, 0.5, 0.5]), (N, 1))
        vals = dict(
            actual_pos=p,
            actual_orixyzw=q,
            actual_joints=np.repeat(p[:, 0:1], 7, axis=1),
            actual_gripper=np.full((N, 2), 0.02),
            action_pos=p + 0.0005,
            action_orixyzw=q.copy(),
            action_gripper=np.zeros(N),
            gripper_width=np.full(N, 0.04),
            base_pos=np.zeros_like(p),
            base_ori=np.tile([0.0, 0, 0, 1], (N, 1)),
            tracking_error=np.full(N, 0.001),
        )
        td.update({name + "_" + side: x for name, x in vals.items()})
    np.savez_compressed(npz, **td)
    return npz, video, td


def test_observations_targets_masks_and_roundtrip(pair, tmp_path):
    path, video, td = pair
    ep = load(path, video, "摆放积木")
    assert (ep.kind, ep.dataset, ep.fps) == ("sim", "Ego2Robot", 20.0)
    assert ep.meta["synthetic"] and ep.meta["quarantined"] and not ep.meta["trainable"]
    assert (
        ep.meta["frame"]["scope"] == "source_world"
        and ep.meta["frame"]["quaternion_order"] == "xyzw"
    )
    assert ep.videos == {"ego_view": video}
    np.testing.assert_allclose(ep.timestamps, np.arange(N) / 20)
    sig = ep.signals
    assert "observation.state.gripper" not in sig
    assert sig["observation.state.gripper_qpos"].shape == (N, 4)
    assert sig["observation.gripper_width"].shape == (N, 2)
    x = sig["observation.state.eef_pose"]
    np.testing.assert_array_equal(x[:, :3], td["actual_pos_left"])
    np.testing.assert_array_equal(x[:, 7:10], td["actual_pos_right"])
    np.testing.assert_array_equal(
        sig["action.target.eef_pose"][:-1, :3], td["action_pos_left"][1:]
    )
    np.testing.assert_array_equal(sig["action.eef_pose"], x[[1, 2, 3, 4, 5, 5]])
    np.testing.assert_array_equal(sig["valid.frame"], td["valid"])
    np.testing.assert_array_equal(sig["valid.left"], td["valid_left"])
    np.testing.assert_array_equal(sig["valid.state"], [1, 1, 1, 0, 0, 1])
    np.testing.assert_array_equal(sig["valid.action"], [1, 1, 0, 0, 0, 0])
    np.testing.assert_array_equal(sig["action_is_pad"], [0, 0, 0, 0, 0, 1])
    assert ep.meta["validation"]["source_gaps"] == 1
    output = tmp_path / "quarantine"
    report = export_unit(ep, output)
    assert report["status"] == "review"
    assert report == json.loads((output / "quality.json").read_text())
    info = json.loads((output / storage.META).read_bytes())
    assert info["splits"] == {"quarantine": "0:1"} and not info["custom"]["trainable"]
    restored = storage.read_unit(output)
    assert restored.meta == ep.meta and restored.task == "摆放积木"
    assert "video_ego_view" in {
        c["code"] for c in report["checks"] if c["status"] == "pass"
    }
    with pytest.raises(FileExistsError):
        export_unit(ep, output)


def test_vendor_training_sequence_save(pair):
    # Use only the vendored numeric data model. No renderer, network or GPU.
    upstream = pytest.importorskip(
        "third_party.ego2robot_blog.ego2robot.processors.ego2robot_data"
    )
    path, video, td = pair
    seq = upstream.TrainingDataSequence()
    for i in range(N):
        vals = {
            k: td[k][i]
            for k in upstream.TrainingData.__dataclass_fields__
            if k != "frame_idx"
        }
        seq.add_frame(upstream.TrainingData(frame_idx=i, **vals))
    seq.save(str(path))
    with np.load(path, allow_pickle=False) as raw:
        fields = dict(raw)
    # The downstream robot_inpaint save step adds source indices and diagnostics.
    fields.update({k: v for k, v in td.items() if k not in fields})
    np.savez_compressed(path, **fields)
    ep = load(path, video)
    assert ep.meta["validation"]["valid_frames"] == 5
    np.testing.assert_allclose(ep.signals["observation.tracking_error"], 0.001)


def test_legacy_source_map_and_camera(pair, tmp_path):
    path, video, td = pair
    ids = td.pop("source_frame_indices")
    td["valid"][:] = td["valid_left"][:] = True
    np.savez(path, **td)
    with pytest.raises(ValueError, match="source_frame_indices"):
        load(path, video)
    folder = tmp_path / "action_processor"
    folder.mkdir()
    np.savez(folder / "actions_right_shoulders.npz", union_indices=ids)
    np.savez(
        tmp_path / "cam_extrinsics.npz",
        R_w2c=np.tile(np.eye(3), (7, 1, 1)),
        t_w2c=np.arange(21).reshape(7, 3),
    )
    (tmp_path / "cam_intrinsics.json").write_text(
        json.dumps({"left": dict(fx=100.0, fy=90.0, cx=32.0, cy=24.0)})
    )
    ep = load(path, video)
    assert ep.meta["camera"]["extrinsics"] and ep.meta["camera"]["intrinsics"]
    np.testing.assert_array_equal(ep.signals["source_frame_index"], ids)
    np.testing.assert_array_equal(
        ep.signals["observation.cam_extrinsics.t_w2c"][:, 0], ids * 3
    )
    np.testing.assert_array_equal(ep.signals["valid.action"], [1, 1, 0, 1, 1, 0])
    np.savez(folder / "actions_left_shoulders.npz", union_indices=np.arange(6))
    with pytest.raises(ValueError, match="union_indices"):
        load(path, video)


@pytest.mark.parametrize(
    "key,bad",
    [
        ("unused", np.asarray([{}], dtype=object)),
        ("valid_left", np.full(N, 2)),
        ("valid_right", np.zeros(N - 1)),
        ("source_frame_indices", np.array([0, 1, 2, 1, 4, 5], dtype="uint64")),
        ("actual_joints_left", np.zeros((N, 6))),
        ("actual_pos_left", np.full((N, 3), np.nan)),
        ("action_orixyzw_right", np.zeros((N, 4))),
        ("gripper_width_left", np.full(N, -0.01)),
        ("coverage", np.full(N, 1.2)),
    ],
)
def test_malformed_input_rejected(pair, key, bad):
    path, video, td = pair
    td[key] = bad
    np.savez(path, **td)
    with pytest.raises(ValueError, match=key):
        load(path, video)


def test_wrong_pair_and_video_length(pair, tmp_path):
    path, video, _ = pair
    other = tmp_path / "video_overlay_FR3_shoulders.mp4"
    overlay(other)
    with pytest.raises(ValueError, match="配对"):
        load(path, other)
    overlay(video, N - 1)
    with pytest.raises(ValueError, match="帧数"):
        load(path, video)


def test_single_arm_no_phantom_side(pair, tmp_path):
    _, video, td = pair
    td["actual_orixyzw_right"][:] = np.nan
    path = tmp_path / "training_data_Panda_single_arm.npz"
    video = video.rename(tmp_path / "video_overlay_Panda_single_arm.mp4")
    np.savez(path, **td)
    ep = load(path, video)
    assert ep.meta["active_sides"] == ["left"]
    assert ep.signals["observation.state.eef_pose"].shape == (N, 7)
    assert ep.signals["observation.state.joint_position"].shape == (N, 7)


def test_cli_quarantine_invalid_ratio(pair, tmp_path):
    path, video, td = pair
    td["valid"][2:] = False
    np.savez(path, **td)
    out = tmp_path / "new-unit"
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "pyramid.e2r_import",
            str(path),
            str(video),
            "--task",
            "example",
            "--output",
            str(out),
        ],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1 and json.loads(result.stdout)["status"] == "fail"
    assert not storage.read_unit(out).meta["validation"]["passes_invalid_ratio_gate"]
    assert not (tmp_path / "current.json").exists()


def test_alternate_morphology_keeps_native_dimensions(pair, tmp_path):
    _, video, td = pair
    for side in ("left", "right"):
        td[f"actual_joints_{side}"] = np.zeros((N, 6))
        td[f"actual_gripper_{side}"] = np.zeros((N, 8))
    path = tmp_path / "training_data_UR5e_shoulders_colorfull.npz"
    video = video.rename(tmp_path / "video_overlay_UR5e_shoulders_colorfull.mp4")
    np.savez_compressed(path, **td)
    ep = load(path, video)
    assert ep.meta["robot_type"] == "UR5e" and ep.meta["color"] == "full"
    assert ep.meta["gripper"]["qpos_dims"] == [8, 8]
    assert ep.signals["observation.state.joint_position"].shape == (N, 12)
    assert ep.signals["observation.state.gripper_qpos"].shape == (N, 16)


def test_broken_camera_and_changed_video(pair, tmp_path):
    path, video, _ = pair
    ep = load(path, video)
    (tmp_path / "cam_intrinsics.json").write_text(
        json.dumps({"fx": None, "fy": 1, "cx": 1, "cy": 1})
    )
    with pytest.raises(ValueError, match="内参"):
        load(path, video)
    with video.open("ab") as stream:
        stream.write(b"modified")
    dest = tmp_path / "refuse-changed"
    with pytest.raises(ValueError, match="内容已改变"):
        export_unit(ep, dest)
    assert not dest.exists()

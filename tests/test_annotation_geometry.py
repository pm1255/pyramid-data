"""Projection and contact evidence must remain independent of semantic guesses."""
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from pyramid import frames, hifi, umi
from pyramid.annotation.geometry import closures, load_evidence, nearest_mask, pose_at, project, spatial
from pyramid.annotation.motion import GRIP, JOINT, POSE
from pyramid.model import Episode
from pyramid.storage import digest, slug

ANCHOR = "episode_right_anchor"


def sample():
    t = np.arange(10) / 20
    x = np.tile([0., 0., 1., 0., 0., 0., 1.], (len(t), 2))
    x[:, 7] = .05
    g = np.ones((len(t), 2))
    g[3:7, 1] = [.8, .6, .4, .2]
    g[7:, 1] = .2
    return Episode("umi", "fixture", "trial", 20, t, signals={POSE: x, GRIP: g},
                   meta={"frame": {"status": "verified", "scope": ANCHOR},
                         "gripper": {"open_direction": "positive", "unit": "normalized"}})


def camera():
    return {"K": [[100, 0, 16], [0, 80, 12], [0, 0, 1]],
            "camera_from_reference": np.eye(4).tolist(),
            "resolution": [32, 24], "reference_frame": ANCHOR,
            "tip_offsets_m": {"right": [0, 0, 0]}}


def sensor(**overrides):
    src = {"source": "tactile", "frame": 6, "side": "right", "object_id": "cube"}
    return {**src, **overrides}


def track(name="obj", frame=6):
    return {"id": name, "observations": [{"frame": frame, "box": [0, 0, 32, 24],
                                          "mask": name + ".png"}]}


def mask(root, name="obj", x=22, y=13):
    root.mkdir(exist_ok=True)
    m = np.zeros((24, 32), np.uint8)
    m[y, x] = 255
    assert cv2.imwrite(str(root / (name + ".png")), m)


def test_projection_rotates_local_tip_then_applies_extrinsics():
    cal = dict(camera(), tip_offset_m=[.1, 0, 0])
    cal["camera_from_reference"][0][3] = -.2
    cal["camera_from_reference"][2][3] = 1
    q = Rotation.from_euler("z", 90, degrees=True).as_quat()
    np.testing.assert_allclose(project([0, 0, 1, *q], cal), [6, 16])
    assert project([0, 0, -1, *q], cal) is None
    assert project([0, 0, -2, *q], cal) is None


@pytest.mark.parametrize("key,value", [
    ("K", np.diag([-1, 1, 1])), ("K", [[1, 0, 0], [0, 1, 0], [1, 0, 1]]),
    ("camera_from_reference", np.diag([-1, 1, 1, 1])),
    ("camera_from_reference", np.diag([1, 2, .5, 1])),
    ("camera_from_reference", np.diag([1, 1, 1, 2])),
    ("tip_offset_m", [0, 0, np.nan]), ("tip_offset_m", [0, 0]),
    ("model", "fisheye"), ("distortion", [0, .1, 0, 0]),
])
def test_bad_calibration(key, value):
    cal = dict(camera(), tip_offset_m=[0, 0, 0])
    cal[key] = value
    with pytest.raises(ValueError):
        project([0, 0, 1, 0, 0, 0, 1], cal)


def test_pose_requires_valid_state_verified_reference_and_unit_quaternion():
    ep = sample()
    assert pose_at(ep, 0, "right", {})["xyz_m"] == [.05, 0, 1]
    assert pose_at(ep, 0, "left", {})["xyz_m"] == [0, 0, 1]
    assert pose_at(ep, 0, "single", {}) is None
    ep.meta["frame"]["scope"] = "tool_axes_only"
    assert pose_at(ep, 0, "right", {}) is None
    ep.meta["frame"]["scope"] = ANCHOR
    ep.signals[POSE][0, 13] = .5
    with pytest.raises(ValueError, match="四元数"):
        pose_at(ep, 0, "right", {})
    ep.signals["valid.source_state_right_left"] = np.zeros((10, 2), bool)
    assert pose_at(ep, 0, "right", {}) is None


def test_joint_record_requires_explicit_synchronized_eef_poses(tmp_path):
    ep = sample()
    del ep.signals[POSE]
    ep.signals[JOINT] = np.zeros((10, 12))
    ep.kind = "sim"
    assert pose_at(ep, 0, "right", {}) is None
    seq = [None] * 10
    seq[6] = [0., 0., 1., 1., 0., 0., 0.]
    e = {"reference_frame": "base", "eef_poses_m_xyzw": {"right": seq},
         "contacts": [sensor(source="simulator", object_id=0)]}
    assert pose_at(ep, 1, "right", e) is None
    item = spatial(ep, {}, tmp_path, e)[0]
    assert item["evidence"] == "sensor" and item["grasp_pose"]["reference_frame"] == "base"
    np.testing.assert_allclose(item["grasp_pose"]["rotvec_rad"], [np.pi, 0, 0])
    seq.pop()
    with pytest.raises(ValueError, match="长度"):
        spatial(ep, {}, tmp_path, e)


def test_only_foreground_of_matching_frame_can_be_a_neighbor(tmp_path):
    mask(tmp_path, x=1, y=1)
    r = {"resolution": [32, 24], "tracks": [track()]}
    assert nearest_mask(tmp_path, r, 6, [21, 12]) is None  # Inside box but far from mask.
    assert nearest_mask(tmp_path, r, 5, [1, 1]) is None
    assert nearest_mask(tmp_path, r, 6, [-.1, 1]) is None
    assert nearest_mask(tmp_path, r, 6, [7.1, 1]) is None
    assert nearest_mask(tmp_path, r, 6, [7, 1])["error_px"] == 6
    mask(tmp_path, "close", 5, 1)
    r["tracks"].append(track("close"))
    assert nearest_mask(tmp_path, r, 6, [7, 1])["track"] == "close"
    r["resolution"] = [24, 32]
    with pytest.raises(ValueError, match="分辨率"):
        nearest_mask(tmp_path, r, 6, [7, 1])
    r["tracks"][0]["observations"][0]["mask"] = "../obj.png"
    with pytest.raises(ValueError, match="路径"):
        nearest_mask(tmp_path, r, 6, [7, 1])


def test_projection_or_direct_tip_does_not_create_sensor_evidence(tmp_path):
    ep = sample()
    r = {"cam": {"resolution": [32, 24], "tracks": [track()]}}
    mask(tmp_path / "cam")
    e = {"calibration": {"cam": camera()}}
    [item] = spatial(ep, r, tmp_path, e)
    assert item["evidence"] == "projection_candidate"
    assert item["grasp_pose"] is None and "point_m" not in item
    obs = item["projections"]["cam"]
    assert obs["tip"] == [21, 12] and obs["nearest_object"]["uv"] == [22, 13]
    assert obs["nearest_object"]["error_px"] == pytest.approx(np.sqrt(2))
    ep.meta["frame"]["status"] = "unverified"
    [item] = spatial(ep, r, tmp_path, e)
    assert item["evidence"] == "closure_only" and not item["projections"]
    [item] = spatial(ep, r, tmp_path, {"tip_pixels": {"cam": {"right": {"6": [22, 13]}}}})
    assert item["evidence"] == "projection_candidate" and item["pose_at_event"] is None
    ep.signals[GRIP][:] = 1
    assert spatial(ep, r, tmp_path, e) == []


@pytest.mark.parametrize("change", [{"reference_frame": "other"}, {"resolution": [24, 32]}])
def test_mismatched_camera_cannot_be_used_even_with_tip_override(tmp_path, change):
    r = {"cam": {"resolution": [32, 24], "tracks": []}}
    e = {"calibration": {"cam": {**camera(), **change}},
         "tip_pixels": {"cam": {"right": {"6": [22, 13]}}}}
    with pytest.raises(ValueError, match="相机"):
        spatial(sample(), r, tmp_path, e)


def test_closure_polarity_unknown_direction_and_jitter(tmp_path):
    ep = sample()
    [item] = spatial(ep, {}, tmp_path, {})
    assert (item["start"], item["frame"], item["side"]) == (2, 6, "right")
    assert item["evidence"] == "closure_only" and item["grasp_pose"] is None
    ep.meta["gripper"]["open_direction"] = "negative"
    assert list(closures(ep)) == []
    ep.signals[GRIP] = (1 - ep.signals[GRIP]) * 90
    ep.meta["gripper"].update(range=[90, 0], unit="raw")
    [item] = closures(ep)
    assert item["gripper_start"] < item["gripper_end"]
    ep.meta["gripper"]["open_direction"] = "unknown"
    assert list(closures(ep)) == []
    ep = sample()
    ep.signals[GRIP][:] = 1
    ep.signals[GRIP][3, 0] = 0
    ep.signals[GRIP][4:6, 1] = .9
    assert list(closures(ep)) == []


@pytest.mark.parametrize("key", ["valid.state", "valid.source_state_right_left", "valid.action",
                                 "valid.source_action_right_left", "action_is_pad", "nan", "gap", "clock"])
def test_closures_do_not_cross_invalid_transitions(key):
    ep = sample()
    ep.signals[GRIP][3:, 1] = 0
    assert len(list(closures(ep))) == 1
    if key == "nan":
        ep.signals[GRIP][2, 1] = np.nan
    elif key == "gap":
        ep.timestamps[3:] += .5
    elif key == "clock":
        ep.timestamps[3] = ep.timestamps[2]
    else:
        ep.signals[key] = np.full(10, key != "action_is_pad")
        ep.signals[key][2] = key == "action_is_pad"
    assert list(closures(ep)) == []


def test_version_bound_sensor_evidence_is_independent_of_closing(tmp_path):
    ep = sample()
    path = tmp_path / (slug(ep) + ".json")
    config = SimpleNamespace(evidence=tmp_path)
    assert load_evidence(ep, config, "sha") == {}
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"episode_id": slug(ep), "data_sha256": "sha",
                                "reference_frame": "base",
                                "contacts": [sensor(point_m=[.1, .2, .3]),
                                             sensor(side="left"), sensor(frame=0)]}))
    with pytest.raises(ValueError, match="轨迹版本"):
        load_evidence(ep, config, "stale")
    evidence = load_evidence(ep, config, "sha")
    assert evidence["digest"] == digest(path)
    before, right, left, closing = spatial(ep, {}, tmp_path, evidence)
    assert all(row["evidence"] == "sensor" for row in (before, left, right))
    assert before["grasp_pose"] is None and left["grasp_pose"] is None
    assert right["grasp_pose"] == right["pose_at_event"]
    assert right["grasp_pose_status"] == "candidate"
    assert right["point_m"] == [.1, .2, .3] and right["point_frame"] == "base"
    assert closing["evidence"] == "closure_only" and closing["grasp_pose"] is None


@pytest.mark.parametrize("bad", [{"frame": True}, {"frame": 10}, {"frame": -1},
                                 {"source": "vision"}, {"side": "single"}, {"object_id": ""},
                                 {"contact": False}, {"valid": False}, {"point_m": [1, 2, 3]}])
def test_reject_bad_contact_or_missing_reference(tmp_path, bad):
    with pytest.raises(ValueError):
        spatial(sample(), {}, tmp_path, {"contacts": [sensor(**bad)]})


@pytest.mark.parametrize("adapter", [umi, hifi])
def test_bundled_umi_closures_without_sensor_claims(adapter, tmp_path):
    base = Path(__file__).resolve().parents[1] / "sources" / adapter.__name__.split(".")[-1]
    if not base.is_dir():
        pytest.skip("本地未安装该数据源")
    count = 0
    for sample_ep in adapter.load(base):
        ep = frames.canonical(sample_ep)
        items = spatial(ep, {}, tmp_path, {})
        json.dumps(items, allow_nan=False)
        count += len(items)
        for item in items:
            assert item["evidence"] == "closure_only" and item["grasp_pose"] is None
            assert (item["pose_at_event"] is not None) == (ep.meta["frame"]["scope"] == ANCHOR)
            direction = ep.meta["gripper"]["open_direction"]
            assert (item["gripper_start"] < item["gripper_end"]) == (direction == "negative")
    assert count > 0


def test_sensor_object_id_independent_of_closest_track(tmp_path):
    ep = sample()
    r = {"cam": {"resolution": [32, 24], "tracks": [track()]}}
    mask(tmp_path / "cam")
    e = {"calibration": {"cam": camera()}, "contacts": [sensor()]}
    external, candidate = spatial(ep, r, tmp_path, e)
    assert external["object_id"] == "cube"
    assert external["projections"]["cam"]["nearest_object"]["track"] == "obj"
    assert "point_m" not in external
    assert external["evidence"] == "sensor"
    assert "object_id" not in candidate and candidate["evidence"] == "projection_candidate"
    with pytest.raises(ValueError, match="重复"):
        spatial(ep, r, tmp_path, {"contacts": [sensor(), sensor()]})


def test_gripper_only_data_cannot_manufacture_pose_or_contact(tmp_path):
    ep = sample()
    del ep.signals[POSE]
    ep.signals[GRIP] = ep.signals[GRIP][:, 1]
    [item] = spatial(ep, {}, tmp_path, {})
    assert item["side"] == "single" and item["evidence"] == "closure_only"
    assert item["pose_at_event"] is None and item["grasp_pose"] is None
    ep.signals["valid.frame"] = np.zeros(10, dtype=bool)
    assert spatial(ep, {}, tmp_path, {}) == []

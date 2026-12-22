"""Motion labels are derived from observed states, never from action targets."""

import json
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from pyramid import frames, hifi, robot, sim, umi
from pyramid.annotation.motion import GRIP, JOINT, POSE, describe, events
from pyramid.model import Episode


def make(fps=20, hands=1):
    t = np.arange(3 * fps + 1) / fps
    state = np.zeros((len(t), 7 * hands))
    state[:, 6::7] = 1
    return Episode(
        "umi",
        "fixture",
        "trial",
        fps,
        t,
        signals={POSE: state, GRIP: np.ones((len(t), hands))},
        meta={
            "gripper": {
                "range": [0, 1],
                "unit": "normalized",
                "open_direction": "positive",
            }
        },
    )


def test_bimanual_relative_rotation_and_grip():
    ep = make(hands=2)
    ep.meta["frame"] = {"status": "verified", "scope": "episode_right_anchor"}
    x = ep.signals[POSE]
    q0 = Rotation.from_euler("x", 90, degrees=True)
    x[:, 3:7] = q0.as_quat()
    x[-1, 3:7] = -(q0 * Rotation.from_euler("z", 30, degrees=True)).as_quat()
    x[-1, 10:14] *= -1
    x[-1, :3] = [0.03, 0, -0.04]
    ep.signals[GRIP][-1, 1] = 0
    result = describe(ep, 0, 60)
    assert result["valid"] and result["reference_frame"] == "episode_right_anchor"
    left, right = result["hands"]["left"], result["hands"]["right"]
    np.testing.assert_allclose(left["rotation_vector_deg"], [0, 0, 30], atol=1e-9)
    assert left["direction"] == "+X/-Z" and left["distance_m"] == pytest.approx(0.05)
    assert (
        right["rotation_deg"] == pytest.approx(0)
        and right["gripper"]["change"] == "close"
    )
    assert left["gripper"]["change"] == "stable"
    assert "左手" in result["text"] and "右手" in result["text"]


@pytest.mark.parametrize("fps", [10, 20, 25, 50])
def test_motion_candidates_time_based(fps):
    ep = make(fps)
    t = ep.timestamps
    t += 0.003 * np.sin(5 * t)
    ep.signals[POSE][:, 0] = 0.2 * np.clip(t - 1, 0, 1)
    times = [t[e["frame"]] for e in events(ep) if e["source"] == "motion"]
    np.testing.assert_allclose(times, [1, 2], atol=0.1)


def test_turn_return_and_native_axes():
    ep = make()
    ep.signals[POSE][:, 0] = 0.2 * (1.5 - abs(ep.timestamps - 1.5))
    r = describe(ep, 0, 60)
    data = r["hands"]["single"]
    assert r["reference_frame"] == "source_native" and "源坐标" in r["text"]
    assert data["path_length_m"] == pytest.approx(0.60)
    assert data["distance_m"] == 0 and "move_return" in data["primitives"]
    assert any(abs(e["frame"] - 30) <= 1 and "转向" in e["reason"] for e in events(ep))


def test_spike_is_not_a_boundary():
    ep = make()
    ep.signals[POSE][:, 0] = 0.0001 * np.sin(ep.timestamps * 21)
    ep.signals[GRIP][30] = 0.1
    assert not events(ep)


@pytest.mark.parametrize(
    "openness,expected",
    [("positive", "close"), ("negative", "open"), ("unknown", "decrease")],
)
def test_gripper_polarity(openness, expected):
    ep = make()
    ep.meta["gripper"]["open_direction"] = openness
    ep.signals[GRIP][:, 0] = 1 - np.clip((ep.timestamps - 1) * 2, 0, 1)
    r = describe(ep, 0, 60)
    assert r["hands"]["single"]["gripper"]["change"] == expected
    assert len([e for e in events(ep) if e["source"] == "gripper"]) == 2
    if openness == "unknown":
        assert (
            "读数减小" in r["text"]
            and "张开" not in r["text"]
            and "收拢" not in r["text"]
        )


@pytest.mark.parametrize(
    "bad",
    [
        "valid.state",
        "valid.frame",
        "valid.source_state_right_left",
        "frame_valid",
        "in_valid_range",
        "quat",
        "gripper",
        "clock",
        "gap",
    ],
)
def test_invalid_data_splits_without_bridging(bad):
    ep = make()
    if bad == "quat":
        ep.signals[POSE][30, 3:] = 0
    elif bad == "gripper":
        ep.signals[GRIP][30] = np.nan
    elif bad == "clock":
        ep.timestamps[30] = ep.timestamps[29]
    elif bad == "gap":
        ep.timestamps[30:] += 2
    else:
        ep.signals[bad] = np.ones(61, dtype=bool)
        ep.signals[bad][30] = False
    r = describe(ep, 0, 60)
    assert not r["valid"] and not r["hands"] and not r["text"]
    assert describe(ep, 0, 29)["valid"] and describe(ep, 31, 60)["valid"]
    assert [e["frame"] for e in events(ep) if e["source"] == "validity"] == (
        [29, 30] if bad in ("gap", "clock") else [29, 31]
    )


@pytest.mark.parametrize(
    "key,disabled",
    [
        ("action_is_pad", True),
        ("valid.action", False),
        ("valid.source_action_right_left", False),
    ],
)
def test_action_interval_excludes_endpoint(key, disabled):
    ep = make()
    ep.signals[key] = np.full(61, not disabled)
    ep.signals[key][30] = disabled
    assert describe(ep, 0, 30)["valid"]
    assert not describe(ep, 0, 31)["valid"]
    assert describe(ep, 31, 60)["valid"]
    with pytest.raises(ValueError):
        describe(ep, 0, 61)


def test_unverified_dual_joints_no_xyz_or_assumed_degrees():
    ep = make(hands=2)
    del ep.signals[POSE]
    ep.kind = "robot"
    ep.meta.update(
        joint_unit="source_native",
        unit_verified=False,
        joint_names=["left_j1", "left_j2", "right_j1", "right_j2"],
    )
    ep.signals[JOINT] = np.zeros((61, 4))
    ep.signals[JOINT][-1] = [-1, 2, 3, -1]
    ep.signals["action.joint_position"] = np.ones((61, 4)) * 99
    r = describe(ep, 0, 60)
    assert r["reference_frame"] == "joint_space"
    assert r["hands"]["left"]["dominant_joint"] == "left_j2"
    assert r["hands"]["right"]["delta_joint"] == [3, -1]
    assert "delta_xyz_m" not in r["hands"]["left"]
    assert "单位待核实" in r["text"] and "°" not in r["text"]


def test_no_ego_motion_from_images():
    ep = make()
    ep.kind = "ego"
    ep.signals = {}
    assert not describe(ep, 0, 60)["valid"]
    assert events(ep) == []


@pytest.mark.parametrize("adapter", [sim, robot, umi, hifi])
def test_bundled_source_motion(adapter):
    base = (
        Path(__file__).resolve().parents[1]
        / "sources"
        / adapter.__name__.split(".")[-1]
    )
    if not base.is_dir():
        pytest.skip("本地未安装该数据源")
    count = 0
    for sample in adapter.load(base):
        ep = frames.canonical(sample)
        candidates = events(ep)
        assert all(
            0 < e["frame"] < len(ep.timestamps) - 1 and 0 <= e["score"] <= 1
            for e in candidates
        )
        b = min(round(ep.fps), len(ep.timestamps) - 1)
        r = describe(ep, 0, b)
        json.dumps([r, candidates], allow_nan=False)
        assert r["valid"], (sample.key, r["issues"])
        hands = r["hands"]
        field = POSE if POSE in ep.signals else JOINT
        x = ep.signals[field].astype(float)
        delta = (x[b] - x[0]).reshape(len(hands), -1)
        for i, hand in enumerate(hands.values()):
            if field == POSE:
                np.testing.assert_allclose(hand["delta_xyz_m"], delta[i, :3])
            else:
                np.testing.assert_allclose(hand["delta_joint"], delta[i])
        count += 1
    assert count

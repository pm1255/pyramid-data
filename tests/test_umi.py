import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from pyramid import umi

SAMPLES = Path(__file__).resolve().parents[1] / "sources" / "umi"
HY_PATH = SAMPLES / "hy-2da08b75aa-000000.json"


def sample(path):
    return json.loads(path.read_bytes())


@pytest.mark.skipif(
    not HY_PATH.is_file(), reason="Optional integration test with 12 UMI exports"
)
def test_public_examples_profiles_masks_and_audit():
    episodes = list(umi.load(SAMPLES))
    assert len({(e.dataset, e.key) for e in episodes}) == len(episodes) == 12
    assert sum(len(e.timestamps) for e in episodes) == 6099
    assert sum(e.meta["action_audit"]["pairs"] for e in episodes) == 6087
    assert sum(e.meta["frame"]["status"] == "verified" for e in episodes) == 6
    for e in episodes:
        json.dumps(e.meta, allow_nan=False)
        assert e.kind == "umi" and e.videos == {}
        assert (
            e.meta["action_audit"]["status"]
            == e.meta["source_action_audit"]["status"]
            == "passed"
        )
        assert e.meta["action_semantics"] == "absolute_next_pose"
        assert all(a.shape[0] == len(e.timestamps) for a in e.signals.values())
        raw = SAMPLES / e.meta["source"]
        assert e.meta["source_sha256"] == hashlib.sha256(raw.read_bytes()).hexdigest()
        source = sample(raw)
        assert source["info"]["custom"]["gripper"] == e.meta["gripper"]
        for key in e.meta["source_masks"]:
            np.testing.assert_array_equal(e.signals[key], source["data"][key])
        for key in (umi.GRIP, umi.TARGET):
            np.testing.assert_array_equal(e.signals[key], source["data"][key])
        if e.dataset == "HiFi-UMI-2K":
            assert e.meta["frame"]["roundtrip_deg"] < 1e-8
            for key in (umi.STATE, umi.ACTION):
                np.testing.assert_array_equal(e.signals[key], source["data"][key])


def test_hy_permutation_is_local_for_both_hands_and_action(samples):
    (ep,) = umi.load(samples.hy)
    src = sample(samples.hy)["data"]
    assert ep.meta["frame"]["roundtrip_deg"] < 1e-8
    assert ep.meta["frame"]["scope"] == "tool_axes_only"
    assert not ep.meta["frame"]["world_aligned"]
    assert not ep.meta["frame"]["origin_shifted"]
    for k in (umi.STATE, umi.ACTION):
        original = np.asarray(src[k]).reshape(-1, 7)
        mapped = ep.signals[k].reshape(-1, 7)
        np.testing.assert_array_equal(mapped[:, :3], original[:, :3])
        r = Rotation.from_quat(original[:, 3:]).as_matrix()
        # Column vectors of the new tool basis must point along old Z, X, Y.
        np.testing.assert_allclose(
            Rotation.from_quat(mapped[:, 3:]).as_matrix(),
            r[:, :, [2, 0, 1]],
            atol=1e-12,
        )
        restored, _ = umi.rotate_pose(
            mapped, np.array(umi.HY_C).T, np.ones(len(mapped), bool)
        )
        np.testing.assert_allclose(restored, original, atol=1e-12)
    assert ep.meta["gripper_action_semantics"] == "source_command"
    assert not np.allclose(ep.signals[umi.GRIP][1:], ep.signals[umi.TARGET][:-1])


def test_disabled_samples_untouched_and_mirrors_rejected():
    rows = np.array([[0, 0, 0, 0, 0, 0, 1], [101, 5, 0, 0, 0, 0, 0]])
    out, err = umi.rotate_pose(rows, umi.HY_C, [True, False])
    assert err < 1e-8
    np.testing.assert_array_equal(out[1], rows[1])
    with pytest.raises(ValueError, match="quaternion"):
        umi.rotate_pose(rows, umi.HY_C, [True, True])
    with pytest.raises(ValueError, match="proper rotation"):
        umi.rotate_pose(rows, np.diag([1, -1, 1]), [True, False])


def test_fastumi_remains_unverified_even_when_next_state_matches(samples):
    found = set()
    for path in (samples.fast, samples.single):
        (ep,) = umi.load(path)
        found.add(ep.signals[umi.STATE].shape[1])
        assert ep.meta["action_audit"]["status"] == "passed"
        assert ep.meta["frame"]["status"] == "unverified"
        assert ep.meta["frame"]["C"] is None
        assert ep.meta["frame"]["roundtrip_deg"] is None
        for k in (umi.STATE, umi.ACTION):
            np.testing.assert_array_equal(ep.signals[k], sample(path)["data"][k])
    assert found == {7, 14}


def test_zero_pairs_and_no_action_are_not_passed(samples, tmp_path):
    doc = sample(samples.hy)
    path = tmp_path / "source.json"
    doc["data"]["valid.action"] = [0] * doc["episode"]["length"]
    path.write_text(json.dumps(doc))
    (ep,) = umi.load(path)
    assert ep.meta["action_audit"]["status"] == "not_tested"
    assert not ep.signals["valid.action"].any()
    for k in (umi.ACTION, umi.TARGET, "valid.action"):
        del doc["data"][k]
    path.write_text(json.dumps(doc))
    (ep,) = umi.load(path)
    assert umi.ACTION not in ep.signals
    assert ep.meta["action_semantics"] == "none"
    assert ep.meta["action_audit"]["status"] == "not_tested"


def test_genrobot_world_delta_noncommuting_rotations_and_padding(tmp_path):
    t = np.array([[0, 0, 0], [0.2, 0, 0], [1, 0, 0]])
    r = Rotation.from_euler("xyz", [[1, 0, 0], [0, 2, 0], [0, 0, 1]])
    gap = np.array([[0.005], [0.01], [0.008]])
    hand = np.c_[t, r.as_quat(), gap]
    head = np.tile([0, 0, 0, 0, 0, 0, 1], (3, 1))
    state = np.c_[head, hand, hand]
    one = np.r_[t[1] - t[0], (r[1] * r[0].inv()).as_quat(), gap[1] - gap[0]]
    action = np.zeros((3, 16))
    action[0] = np.r_[one, one]
    names = [s + d for s in ("left_", "right_") for d in (*umi.XYZQ, "gripper_m")]
    spec = {
        "observation.state": {
            "shape": [23],
            "names": ["vio_" + d for d in umi.XYZQ] + names,
        },
        "action": {"shape": [16], "names": [n.replace("_", "_d", 1) for n in names]},
    }
    doc = {
        "unit": "GenRobot-500h",
        "episode": {"episode_index": 0, "length": 3, "tasks": []},
        "info": {
            "robot_type": "das_finger_bimanual",
            "features": spec,
            "fps": 30,
            "finger_export": {
                "action_frame": "shared_world",
                "state_frame": "shared_world",
            },
        },
        "data": {
            "timestamp": [0, 1 / 30, 2 / 30],
            "episode_index": [0] * 3,
            "frame_index": [0, 1, 2],
            "in_valid_range": [1, 1, 1],
            "frame_valid": [1, 1, 0],
            "action_is_pad": [0, 1, 1],
            "observation.state": state.tolist(),
            "action": action.tolist(),
        },
    }
    path = tmp_path / "samples.zip"
    with ZipFile(path, "w") as z:
        z.writestr(
            "demo/catalog_samples/hh_genrobot/0123456789/episode_000000/source.json",
            json.dumps(doc),
        )
    (ep,) = umi.load(path)
    assert ep.meta["action_semantics"] == "world_delta"
    assert ep.meta["frame"]["status"] == "unverified"
    assert ep.meta["action_audit"]["pairs"] == 1
    assert ep.meta["action_audit"]["status"] == "passed"
    np.testing.assert_array_equal(ep.signals[umi.ACTION][:, :7], action[:, :7])
    np.testing.assert_array_equal(ep.signals["observation.state.head_pose"], head)
    ep.signals[umi.ACTION][0, 0] += 0.05
    assert umi.audit_actions(ep.signals, "world_delta")["status"] == "failed"


@pytest.mark.parametrize("problem", ["order", "unit", "duplicate", "dataset", "frames"])
def test_incompatible_inputs_are_not_silently_rotated(samples, tmp_path, problem):
    doc = sample(samples.hy)
    if problem == "order":
        doc["info"]["features"][umi.STATE]["names"][3] = "left_qw"
    elif problem == "unit":
        doc["info"]["custom"]["eef"]["position_unit"] = "mm"
    elif problem == "duplicate":
        doc["standardization"] = {}
    elif problem == "dataset":
        doc["info"]["custom"]["source"]["dataset"] = "Other"
    else:
        doc["data"]["frame_index"][4] = 6
    path = tmp_path / "source.json"
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError):
        list(umi.load(path))


def test_manifest_hash_enforced(samples, tmp_path):
    (tmp_path / "manifest.json").write_text(
        json.dumps({"samples": [{"file": "unit.json", "sha256": "bad"}]})
    )
    (tmp_path / "unit.json").write_bytes(samples.hy.read_bytes())
    with pytest.raises(ValueError, match="SHA-256"):
        list(umi.load(tmp_path))

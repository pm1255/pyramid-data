"""Independent geometric checks on the native and exported UMI samples."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from pyramid import frames, hifi, umi

SOURCES = Path(__file__).resolve().parents[1] / "sources"
HY_SAMPLES = sorted((SOURCES / "umi").glob("hy-*.json"))
HIFI_OVERLAP = SOURCES / "umi" / "hifi-a069ebdbff-000000.json"


def assert_pose_near(a, b, metres=2e-7, degrees=1e-5):
    """Check physical rotations, treating opposite quaternion signs as equal."""
    assert a.shape == b.shape
    a, b = a.reshape(-1, 7), b.reshape(-1, 7)
    dp = np.linalg.norm(a[:, :3] - b[:, :3], axis=1)
    dr = Rotation.from_quat(a[:, 3:]).inv() * Rotation.from_quat(b[:, 3:])
    assert dp.max() <= metres
    assert np.rad2deg(dr.magnitude().max()) <= degrees


def right_in_left(x):
    """Return the position and orientation of the right tool in the left tool frame."""
    left, right = x.astype(float).reshape(-1, 2, 7).transpose(1, 0, 2)
    inverse = Rotation.from_quat(left[:, 3:]).inv()
    displacement = np.einsum(
        "nij,nj->ni", inverse.as_matrix(), right[:, :3] - left[:, :3]
    )
    rotation = inverse * Rotation.from_quat(right[:, 3:])
    return np.column_stack([displacement, rotation.as_quat()])


@pytest.mark.skipif(
    not HIFI_OVERLAP.is_file() or not (SOURCES / "hifi/sample.parquet").is_file(),
    reason="Optional matching HiFi exports",
)
def test_hifi_native_vs_exported_episode_zero():
    (native,) = hifi.load(SOURCES / "hifi", ids=[0])
    (exported,) = umi.load(HIFI_OVERLAP)
    assert native.fps == exported.fps == 25 and native.task == exported.task
    assert len(native.timestamps) == len(exported.timestamps) == 453
    np.testing.assert_array_equal(native.timestamps, exported.timestamps)
    for k in ("valid.frame", "valid.state", "valid.action", umi.GRIP, umi.TARGET):
        np.testing.assert_array_equal(native.signals[k], exported.signals[k])
    normalized = frames.canonical(native)
    other = frames.canonical(exported)
    for k in (umi.STATE, umi.ACTION):
        assert_pose_near(native.signals[k], exported.signals[k], metres=0)
        restored = frames.to_source(normalized.signals[k], normalized.meta["frame"])
        assert_pose_near(restored, exported.signals[k])
        assert_pose_near(normalized.signals[k], other.signals[k], degrees=2e-5)


@pytest.mark.parametrize(
    "path", HY_SAMPLES or [None], ids=lambda p: p.stem if p else "generated"
)
def test_hy_inverse_and_relative_pose(path, samples):
    path = path or samples.hy
    raw = json.loads(path.read_bytes())["data"]
    (local,) = umi.load(path)
    anchored = frames.canonical(local)
    frame = anchored.meta["frame"]
    assert frame["scope"] == "episode_right_anchor"
    assert not frame["world_aligned"] and not frame["physical_tip_aligned"]
    assert local.meta["frame"]["scope"] == "tool_axes_only"
    assert anchored.meta["action_audit"]["status"] == "passed"
    assert frame["position_roundtrip_m"] < 2e-7
    assert frame["rotation_roundtrip_deg"] < 1e-5
    t = np.asarray(frame["world_from_episode"])
    assert t.shape == (4, 4)
    right = np.asarray(raw[umi.STATE])[frame["anchor_index"], 7:]
    np.testing.assert_allclose(t[:3, 3], right[:3], atol=1e-10)
    source_r = Rotation.from_quat(right[3:]).as_matrix()
    np.testing.assert_allclose(t[:3, :3], source_r[:, [2, 0, 1]], atol=1e-10)
    anchor = anchored.signals[umi.STATE][frame["anchor_index"], 7:]
    assert_pose_near(anchor, np.array([0, 0, 0, 0, 0, 0, 1]))
    for k in (umi.STATE, umi.ACTION):
        out = anchored.signals[k]
        original = np.asarray(raw[k])
        # Inverse must undo *both* the shared reference and the Hy tool basis.
        restored = frames.to_source(out, json.loads(json.dumps(frame)))
        assert_pose_near(restored, original)
        assert_pose_near(
            right_in_left(out),
            right_in_left(local.signals[k]),
            metres=3e-7,
            degrees=2e-5,
        )
        np.testing.assert_array_equal(
            local.signals[k].reshape(-1, 7)[:, :3], original.reshape(-1, 7)[:, :3]
        )
    for k in (umi.GRIP, umi.TARGET):
        np.testing.assert_array_equal(anchored.signals[k], np.asarray(raw[k]))
    with pytest.raises(ValueError):
        frames.canonical(anchored)


def test_fastumi_not_anchored_or_relabelled(samples):
    for src in (samples.fast, samples.single):
        (ep,) = umi.load(src)
        out = frames.canonical(ep)
        assert out.meta["frame"]["status"] == "unverified"
        assert "world_from_episode" not in out.meta["frame"]
        for k in (umi.STATE, umi.ACTION):
            np.testing.assert_array_equal(
                out.signals[k], np.asarray(json.loads(src.read_bytes())["data"][k])
            )
            with pytest.raises(ValueError):
                frames.to_source(out.signals[k], out.meta["frame"])


def test_anchor_skips_invalid_rows_and_keeps_sentinels(samples):
    (ep,) = umi.load(samples.hy)
    ep.signals["valid.frame"][:2] = False
    ep.signals["valid.state"][2] = False
    for k in (umi.STATE, umi.ACTION):
        ep.signals[k][:2, :] = 0.0
    out = frames.canonical(ep)
    assert out.meta["frame"]["anchor_index"] == 3
    for k in (umi.STATE, umi.ACTION):
        np.testing.assert_array_equal(out.signals[k][:2], np.zeros((2, 14)))
    assert_pose_near(out.signals[umi.STATE][3, 7:], np.array([0, 0, 0, 0, 0, 0, 1]))


@pytest.mark.parametrize(
    "corruption", ["mask", "matrix", "dataset", "delta", "quaternion", "nan"]
)
def test_canonical_rejects_invalid_inputs(samples, corruption):
    (ep,) = umi.load(samples.hy)
    if corruption == "mask":
        ep.signals["valid.state"][:] = False
    elif corruption == "matrix":
        ep.meta["frame"]["C"] = np.diag([-1, 1, 1]).tolist()
    elif corruption == "dataset":
        ep = replace(ep, dataset="FastUMI-100K")
    elif corruption == "delta":
        ep.meta["action_semantics"] = "world_delta"
    elif corruption == "quaternion":
        ep.signals[umi.STATE][4, 3:7] = 0
    else:
        ep.signals[umi.ACTION][5, 0] = np.nan
    with pytest.raises(ValueError):
        frames.canonical(ep)


def test_hifi_rejects_wrong_shape_or_rotation():
    with pytest.raises(ValueError):
        hifi.unpack(np.zeros((1, 19)), np.ones((1, 19), bool))
    with pytest.raises(ValueError):
        hifi.unpack(np.zeros((1, 20)), np.ones((1, 20), bool))


@pytest.mark.parametrize("part", ["rotation", "last_row", "translation", "reflection"])
def test_inverse_rejects_corrupted_transform(samples, part):
    (ep,) = umi.load(samples.hy)
    out = frames.canonical(ep)
    frame = out.meta["frame"]
    if part == "rotation":
        frame["world_from_episode"][0][0] += 0.05
    elif part == "last_row":
        frame["world_from_episode"][3][2] = 0.2
    elif part == "translation":
        frame["world_from_episode"][0][3] = np.nan
    else:
        frame["C"] = np.diag([-1, 1, 1]).tolist()
    with pytest.raises(ValueError):
        frames.to_source(out.signals[umi.STATE], frame)


@pytest.mark.parametrize("problem", ["source", "ordering", "sixd", "hash"])
@pytest.mark.skipif(
    not (SOURCES / "hifi/sample.parquet").is_file(),
    reason="Optional native HiFi sample",
)
def test_native_hifi_rejects_misleading_metadata(tmp_path, problem):
    source = SOURCES / "hifi"
    meta = json.loads((source / "source.json").read_bytes())
    if problem == "source":
        meta["repo"] = "another/dataset"
    elif problem == "ordering":
        meta["action_layout"]["per_side"][:2] = ["y", "x"]
    elif problem == "sixd":
        meta["state_layout"]["rotation_6d_layout"] = "first_two_columns"
    else:
        meta["sample_sha256"] = "wrong"
    (tmp_path / "sample.parquet").write_bytes((source / "sample.parquet").read_bytes())
    (tmp_path / "source.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError):
        list(hifi.load(tmp_path))


def test_normalized_sign_continuity_per_hand_and_target_agreement(samples):
    native = (
        hifi.load(SOURCES / "hifi")
        if (SOURCES / "hifi/sample.parquet").is_file()
        else []
    )
    for ep in [*native, *(next(umi.load(path)) for path in [samples.hy, *HY_SAMPLES])]:
        out = frames.canonical(ep)
        q = {}
        for k in (umi.STATE, umi.ACTION):
            q[k] = out.signals[k].reshape(-1, 2, 7)[:, :, 3:]
            valid = q[k][umi._mask(out.signals, k)]
            assert np.all(np.sum(valid[1:] * valid[:-1], axis=2) >= 0)
        state = umi._mask(out.signals, umi.STATE)
        usable = state[:-1] & state[1:] & umi._mask(out.signals, umi.ACTION)[:-1]
        # For these shifted pose targets, agree in serialized sign too.
        np.testing.assert_allclose(
            q[umi.STATE][1:][usable], q[umi.ACTION][:-1][usable], atol=1e-6
        )

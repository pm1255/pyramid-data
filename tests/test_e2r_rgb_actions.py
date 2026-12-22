"""Offline geometry checks using synthetic camera observations and no model downloads."""

import hashlib
import json

import numpy as np
import pytest

pytest.importorskip("scipy")
from scipy.spatial.transform import Rotation
from scripts import e2r_rgb_actions as rgb


def observations(n=11):
    """Two non-planar hands, in metres, with known pinhole observations."""
    t = np.linspace(-1, 1, n)
    d = np.linspace(0, 1, 21)
    local = np.zeros((n, 2, 21, 3))
    local[..., 0] = 0.025 * np.sin(3 * np.pi * d)
    local[..., 1] = -0.09 * d
    local[..., 2] = 0.02 * np.sin(2 * np.pi * d)
    wrists = np.zeros((n, 2, 3))
    wrists[:, :, 0] = [-0.08, 0.09]
    wrists[:, :, 1] = 0.04 + 0.025 * t[:, None]
    wrists[:, :, 2] = np.array([0.65, 0.8]) + t[:, None] * 0.025
    return local, wrists


def project(points, K):
    homogeneous = points @ K.T
    return homogeneous[..., :2] / homogeneous[..., 2:]


def test_depth_recovers_independent_roots_with_unknown_xy():
    local, wrist = observations()
    xyz = wrist[:, :, None] + local
    rays = xyz[..., :2] / xyz[..., 2:]
    estimated = rgb.estimate_roots(rays, local)
    np.testing.assert_allclose(estimated, wrist[..., 2], atol=1e-12)
    # Monocular depth here depends on the metric scale of the local hand.
    np.testing.assert_allclose(rgb.estimate_roots(rays, local * 1.5), estimated * 1.5)


def test_depth_rejects_collapsed_projection_or_negative_solution():
    local, wrist = observations()
    xyz = wrist[:, :, None] + local
    rays = xyz[..., :2] / xyz[..., 2:]
    with pytest.raises(ValueError, match="Non-positive wrist depth"):
        rgb.estimate_roots(rays, -local)
    rays[5, 1] = rays[5, 1, 0]
    with pytest.raises(ValueError, match="Degenerate hand projection"):
        rgb.estimate_roots(rays, local)


def test_rigid_reprojection_and_registration_reference():
    local, wrists = observations()
    n = len(local)
    K = np.array([[345.0, 0, 309], [0, 330.0, 232], [0, 0, 1.0]])
    uv = project(local + wrists[:, :, None], K)
    t = np.linspace(0, 1, n)
    registration = np.tile(np.eye(3), (n, 1, 1))
    rotation = Rotation.from_rotvec(np.outer(t, [0.0, 0.0, 0.28])).as_matrix()
    registration[:, :2, :2] = rotation[:, :2, :2] * (1 + 0.1 * t[:, None, None])
    registration[:, :2, 2] = np.stack([12 * t, -6 * t], axis=-1)
    world, R, trans, plane, z, raw = rgb.lift(uv, local, registration[:, :2], K)
    assert world.shape == (n, 2, 21, 3)
    np.testing.assert_allclose(raw, wrists[..., 2], atol=1e-11)
    np.testing.assert_allclose(
        R.transpose(0, 2, 1) @ R, np.tile(np.eye(3), (n, 1, 1)), atol=1e-12
    )
    np.testing.assert_allclose(np.linalg.det(R), np.ones(n), atol=1e-12)
    cam = np.einsum("tij,thkj->thki", R, world) + trans[:, None, None]
    assert np.all(cam[..., 2] > 0)
    np.testing.assert_allclose(cam[:, :, 0, 2], z, atol=1e-12)
    np.testing.assert_allclose(project(cam, K), uv, atol=1e-10)
    np.testing.assert_allclose(world[:, :, 0, 2], plane[:, None] - z, atol=1e-12)
    # Replacing the atlas coordinate system leaves reconstruction unchanged.
    other = (
        np.array([[0.0, -1.0, 120.0], [1.0, 0.0, 7.0], [0.0, 0.0, 1.0]]) @ registration
    )
    for actual, expected in zip(
        rgb.lift(uv, local, other[:, :2], K), (world, R, trans, plane, z, raw)
    ):
        np.testing.assert_allclose(actual, expected, atol=1e-10)


def test_static_tabletop_basis_and_scale():
    local, wrists = observations()
    wrists[:, :, 2] = 0.65
    K = np.array([[260.0, 0, 161], [0, 260.0, 121], [0, 0, 1.0]])
    uv = project(local + wrists[:, :, None], K)
    T = np.tile(np.eye(2, 3), (len(local), 1, 1))
    xyz, R, trans, plane, z, _ = rgb.lift(uv, local, T, K)
    np.testing.assert_allclose(z, 0.65)
    np.testing.assert_allclose(plane, 0.725)
    np.testing.assert_allclose(xyz[:, :, 0, 0], -wrists[..., 1])
    np.testing.assert_allclose(xyz[:, :, 0, 1], -wrists[..., 0])
    np.testing.assert_allclose(xyz[:, :, 0, 2], 0.075)
    np.testing.assert_allclose(R[0], [[0, -1, 0], [-1, 0, 0], [0, 0, -1]])
    np.testing.assert_allclose(trans[0], [0, 0, 0.725])


@pytest.mark.parametrize(
    "fault", ["missing", "wrong_frames", "reflected", "zero_focal", "scale"]
)
def test_invalid_lift_inputs(fault):
    local, wrists = observations()
    K = np.array([[260.0, 0, 160], [0, 260.0, 120], [0, 0, 1.0]])
    uv = project(local + wrists[:, :, None], K)
    T = np.tile(np.eye(2, 3), (len(local), 1, 1))
    if fault == "missing":
        uv[1, 1, 5, 1] = np.nan
    elif fault == "wrong_frames":
        T = T[:-1]
    elif fault == "reflected":
        T[3, 0, 0] = -1
    elif fault == "zero_focal":
        K[1, 1] = 0
    else:
        local *= 100
    with pytest.raises(ValueError):
        rgb.lift(uv, local, T, K)


def poses(n=5):
    p = np.tile([0.0, 0.0, 0.12, 0.0, 0.0, 0.0, 1.0], (n, 2, 1))
    p[:, 0, :2] = [0.03, 0.04]
    p[:, 1, 2] = 0.18
    return p


def test_tabletop_preserves_centres_and_already_downward_axis():
    p = poses()
    p[:, 0, 3:] = Rotation.from_euler("y", -15, degrees=True).as_quat()
    p[:, 1, 3:] = Rotation.from_euler("y", 50, degrees=True).as_quat()
    p[1::2, :, 3:] *= -1
    original = p.copy()
    out = rgb.tabletop_approach(p.reshape(-1, 14), 30).reshape(p.shape)
    np.testing.assert_array_equal(p, original)
    np.testing.assert_array_equal(out[..., :3], p[..., :3])
    np.testing.assert_allclose(np.linalg.norm(out[..., 3:], axis=-1), 1.0)
    for i, angle in enumerate((30, 50)):
        approach = Rotation.from_quat(out[:, i, 3:]).as_matrix()[:, :, 0]
        np.testing.assert_allclose(
            approach[:, 2], -np.sin(np.deg2rad(angle)), atol=1e-12
        )
    assert np.all((out[1:, :, 3:] * out[:-1, :, 3:]).sum(axis=-1) >= 0)
    np.testing.assert_array_equal(rgb.tabletop_approach(p, 0), p)


def test_separation_symmetric_xy_correction_only():
    p = poses()
    p[1, 0, 1] = 0.17
    result = rgb.separate(p.reshape(-1, 14), 0.11).reshape(p.shape)
    np.testing.assert_allclose(result[:, :, :2].mean(1), p[:, :, :2].mean(1))
    np.testing.assert_allclose(
        result[0, :, :2] - p[0, :, :2], [[0.018, 0.024], [-0.018, -0.024]]
    )
    np.testing.assert_array_equal(result[:, :, 2:], p[:, :, 2:])
    np.testing.assert_array_equal(result[1], p[1])
    dist = np.linalg.norm(result[:, 0, :2] - result[:, 1, :2], axis=1)
    np.testing.assert_allclose(
        dist, np.maximum(0.11, np.linalg.norm(p[:, 0, :2], axis=1))
    )
    np.testing.assert_array_equal(rgb.separate(p, 0), p)


def test_ambiguous_or_out_of_range_constraints_fail_closed():
    p = poses()
    p[2, 1, :2] = p[2, 0, :2]
    with pytest.raises(ValueError, match="Ambiguous"):
        rgb.separate(p, 0.05)
    p[1, 1, 3:] = Rotation.from_euler("y", -90, degrees=True).as_quat()
    with pytest.raises(ValueError, match="Ambiguous"):
        rgb.tabletop_approach(p, 10)
    for method, limit in ((rgb.separate, 0.21), (rgb.tabletop_approach, 76)):
        for invalid in (-1, limit, np.nan):
            with pytest.raises(ValueError, match="Invalid"):
                method(p, invalid)


def pipeline_inputs(tmp_path, fault=None):
    local, wrist = observations()
    n = len(local)
    fps = 30.0
    K = np.array([[40.0, 0, 40], [0, 40.0, 30], [0, 0, 1.0]])
    # The RGB detector ran at twice the cleaned video's resolution.
    uv = 2 * project(local + wrist[:, :, None], K)
    valid = np.ones((n, 2), bool)
    if fault == "missing_hand":
        valid[3, 1] = False
    metadata = dict(
        video_sha256="a" * 64,
        size=[160, 120],
        side_order=["right", "left"] if fault == "order" else ["left", "right"],
    )
    timestamps = np.arange(n) / fps
    if fault == "timestamps":
        timestamps[4] += 0.01
    hands = tmp_path / "hands.npz"
    np.savez(
        hands,
        fps=fps,
        uv=uv,
        local=local,
        valid=valid,
        timestamps=timestamps,
        metadata=json.dumps(metadata),
    )
    clean = tmp_path / "clean"
    clean.mkdir()
    np.save(clean / "mask.npy", np.ones((n, 60, 80), bool))
    np.save(clean / "T.npy", np.tile(np.eye(2, 3), (n, 1, 1)))
    summary = dict(
        frames=n,
        fps=fps,
        source_sha256=metadata["video_sha256"],
        hands_sha256=hashlib.sha256(hands.read_bytes()).hexdigest(),
    )
    if fault in ("source_sha256", "hands_sha256"):
        summary[fault] = "b" * 64
    if fault in ("fps", "frames"):
        summary[fault] += 1
    (clean / "summary.json").write_text(json.dumps(summary))
    return hands, clean, tmp_path / "output"


@pytest.mark.parametrize(
    "fault, reason",
    [
        ("missing_hand", "two detected hands"),
        ("order", "two detected hands"),
        ("timestamps", "Nonuniform"),
        ("source_sha256", "Different RGB"),
        ("hands_sha256", "Different RGB"),
        ("fps", "Different source timelines"),
        ("frames", "Different source timelines"),
        ("hfov", "field of view"),
    ],
)
def test_reject_before_retarget_or_writing(tmp_path, monkeypatch, fault, reason):
    hands, clean, out = pipeline_inputs(tmp_path, fault)
    monkeypatch.setattr(rgb, "retarget", lambda _: pytest.fail("unexpected retarget"))
    with pytest.raises(ValueError, match=reason):
        rgb.run(hands, clean, out, hfov=5 if fault == "hfov" else 90)
    assert not out.exists()


def test_geometry_output_is_explicitly_an_estimate(tmp_path, monkeypatch):
    hands, clean, out = pipeline_inputs(tmp_path)

    def fixture_motion(points):
        # The separately tested upstream retargeter is outside this geometry test.
        p = poses(len(points)).reshape(-1, 14)
        grip = np.full((len(points), 2), 0.055)
        return dict(pose=p, smooth_pose=p, grip=grip, smooth_grip=grip)

    monkeypatch.setattr(rgb, "retarget", fixture_motion)
    summary = rgb.run(hands, clean, out, hfov=90, minimum_down=30, separation=0.11)
    assert json.loads((out / "geometry.json").read_text()) == summary
    assert summary["calibrated"] is False and summary["trainable"] is False
    assert summary["source"] == "RGB only" and summary["resolution"] == [80, 60]
    assert summary["max_tool_translation_m"] == pytest.approx(0.03)
    with (
        np.load(out / "estimates.npz", allow_pickle=False) as estimates,
        np.load(out / "input.npz", allow_pickle=False) as data,
    ):
        n = summary["frames"]
        np.testing.assert_array_equal(data["source_frame_indices"], np.arange(n))
        np.testing.assert_array_equal(data["pose"], estimates["commanded_pose"])
        np.testing.assert_allclose(data["K"], [[40, 0, 40], [0, 40, 30], [0, 0, 1]])
        np.testing.assert_allclose(estimates["raw_root_z"], observations()[1][..., 2])
        assert data["depth"].shape == (n, 1, 1)
        np.testing.assert_array_equal(data["depth"][:, 0, 0], estimates["plane_z"])
        assert data["mask"].shape == (n, 60, 80) and data["valid"].all()

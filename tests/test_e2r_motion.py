"""Numerical comparisons with the original local Ego2Robot processors."""
from pathlib import Path
from types import SimpleNamespace
import warnings

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from pyramid import umi
from pyramid.e2r_motion import _quats, retarget, smooth

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "third_party" / "ego2robot_blog"


@pytest.fixture(scope="module")
def original():
    if not (UPSTREAM / "configs" / "vitra.yaml").exists():
        pytest.skip("本地未安装 Ego2Robot 源码")
    for name in ("ego2robot", "omegaconf", "natsort", "cv2", "mediapy"):
        pytest.importorskip(name)
    with warnings.catch_warnings():
        from ego2robot.processors.action_processor import ActionProcessor
        from ego2robot.processors.smoothing_processor import SmoothingProcessor
        from omegaconf import OmegaConf
    return ActionProcessor, SmoothingProcessor, OmegaConf


def keypoints(n=30):
    """Two distinct hand spans, smooth motion and an off-axis finger."""
    t = np.arange(n)
    h = np.zeros((n, 2, 21, 3))
    h[:, :, [4, 8, 12], 0] = .11
    h[:, :, 4, 2] = [-.018, -.027]
    h[:, :, 8, 2] = [.03, .04]
    h[:, :, 12, 2] = [.05, .06]
    r = Rotation.from_euler("y", t[:, None] * .036).as_matrix()
    h = np.einsum("tij,thkj->thki", r, h)
    h[:, :, :, 0] += .002 * t[:, None, None]
    h[:, :, :, 1] += np.array([.25, -.25])[None, :, None]
    return h


def test_world_retarget_matches_authors_identity_extrinsics(original, tmp_path):
    action, smoothing, config = original
    cfg = config.load(UPSTREAM / "configs" / "vitra.yaml")
    cfg.data_root_dir = cfg.processed_data_root_dir = str(tmp_path)
    processor = action(cfg)
    processor._K = None  # No camera visibility claim for world-space data.
    h = keypoints()
    before = h.copy()
    result = retarget(h)
    np.testing.assert_array_equal(h, before)
    assert set(result) == {"pose", "grip", "smooth_pose", "smooth_grip"}
    n = len(h)
    assert result["pose"].shape == result["smooth_pose"].shape == (n, 14)
    assert result["grip"].shape == result["smooth_grip"].shape == (n, 2)
    np.testing.assert_allclose(result["grip"][0], [.054, .073])
    np.testing.assert_allclose(result["pose"][0, [0, 1, 2, 7, 8, 9]],
                               [.11, .25, .009, .11, -.25, .0095])
    extrinsics = {"R_c2w": np.tile(np.eye(3), (n, 1, 1)), "t_c2w": np.zeros((n, 3))}
    for side in (0, 1):
        seq = SimpleNamespace(kpts_3d=h[:, side], hand_detected=np.ones(n, bool))
        expected, valid = processor._process_hand_sequence_with_extrinsics(
            seq, extrinsics, is_left=(side == 0)
        )
        assert valid.all()
        pose = result["pose"].reshape(n, 2, 7)[:, side]
        np.testing.assert_allclose(pose[:, :3], expected.ee_pts)
        np.testing.assert_allclose(result["grip"][:, side], expected.ee_widths)
        np.testing.assert_allclose(Rotation.from_quat(pose[:, 3:]).as_matrix(),
                                   expected.ee_oris, atol=3e-7)
        np.testing.assert_allclose(result["smooth_grip"][:, side],
                                   smoothing.gaussian_process_smoothing(expected.ee_widths))
        sp = result["smooth_pose"].reshape(n, 2, 7)[:, side]
        np.testing.assert_allclose(sp[:, :3], smoothing.gaussian_process_smoothing(expected.ee_pts))
        sr = smoothing.gaussian_slerp_smoothing(expected.ee_oris, sigma=10., kernel_size=21)
        np.testing.assert_allclose(Rotation.from_quat(sp[:, 3:]).as_matrix(), sr, atol=3e-7)


def test_near_closed_hand_freezes_orientation_not_midpoint(original):
    h = keypoints(5)
    h[2, 0, [8, 12]] = h[2, 0, 4] + np.array([0, .005, 0])
    result = retarget(h)
    assert result["grip"][2, 0] == pytest.approx(.005)
    np.testing.assert_allclose(result["pose"][2, 3:7], result["pose"][1, 3:7])
    np.testing.assert_allclose(result["pose"][2, :3], h[2, 0, 4] + [0, .0025, 0])


@pytest.mark.parametrize("n", [1, 4, 31])
def test_one_hand_scalar_signed_grip_no_alias_and_quaternion_continuity(original, n):
    q = Rotation.from_euler("x", np.linspace(2, 4, n)[:, None]).as_quat()
    q[1::2] *= -1
    p = np.column_stack([np.zeros((n, 3)), q])
    g = np.full(n, -.045)
    out, grip = smooth(p, g)
    assert not np.shares_memory(out, p) and not np.shares_memory(grip, g)
    np.testing.assert_allclose(grip, g)
    np.testing.assert_allclose(np.linalg.norm(out[:, 3:], axis=1), 1)
    assert np.all(np.sum(out[1:, 3:] * out[:-1, 3:], axis=1) >= 0)


def test_source_hifi_real_radians(original):
    source = ROOT / "sources" / "umi"
    if not list(source.glob("hifi-*.json")):
        pytest.skip("本地没有 HiFi-UMI 轨迹")
    ep = next(e for e in umi.load(source) if e.dataset == "HiFi-UMI-2K")
    assert ep.meta["gripper"]["unit"] == "rad"
    p, g = ep.signals[umi.STATE], ep.signals[umi.GRIP]
    out, grip = smooth(p, g)
    assert out.shape == p.shape and grip.shape == g.shape
    assert np.isfinite(out).all()
    np.testing.assert_allclose(np.linalg.norm(out.reshape(-1, 7)[:, 3:], axis=1), 1)
    for hand in (0, 1):
        expected = original[1].gaussian_process_smoothing(g[:, hand].astype(float))
        np.testing.assert_allclose(grip[:, hand], expected)


@pytest.mark.parametrize("error", ["empty", "one_hand", "nan", "millimetres", "collapsed"])
def test_bad_hand_data(error):
    h = keypoints()
    if error == "empty":
        h = h[:0]
    elif error == "one_hand":
        h = h[:, :1]
    elif error == "nan":
        h[1, 0, 0, 0] = np.nan
    elif error == "millimetres":
        h *= 1000
    else:
        h[1, 0] = 0
    with pytest.raises(ValueError):
        retarget(h)


def test_no_made_up_frame_for_entirely_singular_hand(original):
    h = keypoints()
    h[:, 0, 8] = h[:, 0, 4]
    h[:, 0, 12] = h[:, 0, 4]
    with pytest.raises(ValueError, match="方向"):
        retarget(h)


@pytest.mark.parametrize("matrix", [np.diag([-1, 1, 1]), np.diag([1, 2, .5])])
def test_reject_reflection_or_nonorthogonal(matrix):
    with pytest.raises(ValueError, match="正交"):
        _quats(matrix[None])


def test_invalid_pose_or_gripper():
    p = np.tile([0., 0., 0., 0., 0., 0., 1.], (5, 2))
    g = np.zeros((5, 2))
    for x, y in [(p[:0], g[:0]), (p[:, :8], g), (p, g[:, 0]), (p, g[:-1]), (2 * p, g),
                 (p, np.full_like(g, np.inf))]:
        with pytest.raises(ValueError):
            smooth(x, y)

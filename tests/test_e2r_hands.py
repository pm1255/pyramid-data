"""Synthetic HandSequence rows and an encoded local MP4. No renderer required."""

import json

import av
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from pyramid import e2r_hands, storage

N = 6


def _movie(path, n=N, irregular=False):
    with av.open(str(path), "w") as out:
        stream = out.add_stream("mpeg4", rate=20)
        stream.codec_context.width = 64
        stream.codec_context.height = 48
        stream.codec_context.pix_fmt = "yuv420p"
        for i in range(n):
            f = av.VideoFrame.from_ndarray(
                np.full((48, 64, 3), 25 * i, dtype=np.uint8), format="rgb24"
            )
            f.pts = i + int(irregular and i >= 3)
            for packet in stream.encode(f):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)


def _sample(root, layout="vitra", fixed=False):
    (root / "hand_processor").mkdir(parents=True)
    _movie(root / "video_L.mp4")
    # Both cameras and hands move. The first camera also differs from world.
    angles = np.linspace(15, 15 if fixed else 29, N)
    r = Rotation.from_euler("z", angles[:, None], degrees=True).as_matrix()
    t = np.column_stack([angles * 0.001, angles * 0.002, angles * 0.003])
    inv = r.transpose(0, 2, 1)
    origin = -np.einsum("tij,tj->ti", inv, t)
    k = 1 if fixed else N
    np.savez(
        root / "cam_extrinsics.npz",
        R_w2c=r[:k],
        t_w2c=t[:k],
        R_c2w=inv[:k],
        t_c2w=origin[:k],
        frame_indices=np.arange(k),
    )
    world = np.zeros((N, 2, 21, 3))
    world[:, :, :, 2] = 0.65
    world[:, :, :, 0] = (
        np.array([-0.12, 0.14])[None, :, None] + np.arange(N)[:, None, None] * 0.003
    )
    for finger in range(5):
        joints = slice(1 + 4 * finger, 5 + 4 * finger)
        world[:, :, joints, 0] += 0.014 * (finger - 2)
        world[:, :, joints, 1] -= np.array([0.04, 0.06, 0.08, 0.10])
        world[:, :, joints, 2] += 0.002 * finger
    for j, side in enumerate(("left", "right")):
        camera = np.einsum("tij,tkj->tki", r, world[:, j]) + t[:, None, :]
        if layout == "egodex":
            camera = camera[:, [0, *range(5, 21), *range(1, 5)]]
        np.savez_compressed(
            root / "hand_processor" / f"hand_data_{side}.npz",
            hand_detected=np.ones(N, dtype=bool),
            frame_indices=np.arange(N),
            kpts_3d=camera,
            kpts_2d=np.zeros((N, 21, 2), dtype=np.int32),
        )
    return np.einsum("ij,thkj->thki", r[0], world) + t[0]


def _replace(path, **patch):
    with np.load(path, allow_pickle=False) as src:
        values = dict(src)
    values.update(patch)
    np.savez_compressed(path, **values)


@pytest.mark.parametrize("layout", ["vitra", "egodex"])
@pytest.mark.parametrize("fixed", [False, True])
def test_first_camera_frame_and_layout(tmp_path, layout, fixed):
    target = _sample(tmp_path, layout, fixed)
    clip, movie, work, extra = e2r_hands.load(tmp_path, layout)
    assert movie == tmp_path / "video_L.mp4"
    assert (
        clip["mode"] == "hands"
        and clip["dataset"] == "Ego2Robot"
        and clip["kind"] == "ego"
    )
    assert clip["fps"] == 20 and clip["frames"] == N and clip["trainable"] is False
    meta = clip["provenance"]
    assert meta["layout"] == layout and meta["output_layout"] == "vitra"
    assert meta["position_unit"] == "m" and not meta["gravity_verified"]
    assert meta["source_files"] == {
        p.relative_to(tmp_path).as_posix(): storage.digest(p)
        for p in tmp_path.rglob("*")
        if p.is_file()
    }
    json.dumps(clip, allow_nan=False)
    assert extra == {} and set(work) == {"hands"}
    assert work["hands"].shape == (N, 2, 21, 3)
    # Compare all 21 joints, both sides, in the same stationary reference.
    np.testing.assert_allclose(work["hands"], target, atol=1e-12)


@pytest.mark.parametrize(
    "name",
    [
        "video_L.mp4",
        "cam_extrinsics.npz",
        "hand_processor/hand_data_left.npz",
        "hand_processor/hand_data_right.npz",
    ],
)
def test_missing_required_input(tmp_path, name):
    _sample(tmp_path)
    (tmp_path / name).unlink()
    with pytest.raises(ValueError):
        e2r_hands.load(tmp_path, "vitra")


@pytest.mark.parametrize(
    "name",
    [
        "demo",
        "demo/hand_processor",
        "demo/video_L.mp4",
        "demo/hand_processor/hand_data_left.npz",
        "demo/cam_extrinsics.npz",
    ],
)
def test_reject_symlinks(tmp_path, name):
    folder = tmp_path / "demo"
    _sample(folder)
    path = tmp_path / name
    elsewhere = path.rename(tmp_path / "moved")
    path.symlink_to(elsewhere, target_is_directory=elsewhere.is_dir())
    with pytest.raises(ValueError):
        e2r_hands.load(folder, "vitra")


@pytest.mark.parametrize(
    "key,bad",
    [
        ("hand_detected", np.array([1, 1, 0, 1, 1, 1])),
        ("frame_indices", np.array([0, 1, 3, 4, 5, 6])),
        ("frame_indices", np.arange(N, dtype=float)),
        ("kpts_3d", np.full((N, 21, 3), np.nan)),
        ("kpts_3d", np.zeros((N, 21, 3))),
        ("kpts_3d", np.zeros((N, 25, 3))),
        ("unused", np.array([{}], dtype=object)),
    ],
)
def test_invalid_hand_frame(tmp_path, key, bad):
    _sample(tmp_path)
    _replace(tmp_path / "hand_processor/hand_data_right.npz", **{key: bad})
    with pytest.raises(ValueError):
        e2r_hands.load(tmp_path, "egodex")


def test_reject_unscaled_and_unknown_layout(tmp_path):
    _sample(tmp_path)
    with pytest.raises(ValueError, match="显式"):
        e2r_hands.load(tmp_path, "auto")
    path = tmp_path / "hand_processor/hand_data_left.npz"
    with np.load(path, allow_pickle=False) as src:
        millimetres = src["kpts_3d"] * 1000
    _replace(path, kpts_3d=millimetres)
    with pytest.raises(ValueError, match="米"):
        e2r_hands.load(tmp_path, "vitra")


@pytest.mark.parametrize(
    "bad",
    [
        dict(frame_indices=np.arange(1, N + 1)),
        dict(R_w2c=np.tile(np.diag([1.0, 1.0, -1.0]), (N, 1, 1))),
        dict(t_w2c=np.full((N, 3), np.nan)),
        dict(t_c2w=np.zeros((N, 3))),
    ],
)
def test_bad_extrinsics(tmp_path, bad):
    _sample(tmp_path)
    _replace(tmp_path / "cam_extrinsics.npz", **bad)
    with pytest.raises(ValueError, match="外参"):
        e2r_hands.load(tmp_path, "vitra")


def test_video_length_and_pts(tmp_path):
    _sample(tmp_path)
    movie = tmp_path / "video_L.mp4"
    _movie(movie, n=N - 1)
    with pytest.raises(ValueError, match="帧数"):
        e2r_hands.load(tmp_path, "vitra")
    _movie(movie, irregular=True)
    with pytest.raises(ValueError, match="时间轴"):
        e2r_hands.load(tmp_path, "vitra")


def test_inbox_uses_explicit_layout_and_skips_invalid_demo(tmp_path):
    from pyramid.ego2robot import _imports

    inbox = tmp_path / "inbox/ego2robot-egodex"
    target = _sample(inbox / "demo", "egodex")
    (inbox / "broken").mkdir()
    warnings = []
    entries = list(_imports(tmp_path / "workspace", warnings))
    assert len(entries) == 1 and len(warnings) == 1 and "broken" in warnings[0]
    clip, _, work, extra = entries[0]
    assert clip["provenance"]["layout"] == "egodex" and extra == {}
    np.testing.assert_allclose(work["hands"], target, atol=1e-12)


def test_wholly_degenerate_grasp_stays_out_of_replay(tmp_path):
    _sample(tmp_path)
    path = tmp_path / "hand_processor/hand_data_left.npz"
    with np.load(path, allow_pickle=False) as src:
        xyz = src["kpts_3d"]
    xyz[:, 8] = xyz[:, 4]
    xyz[:, 12] = xyz[:, 4]
    _replace(path, kpts_3d=xyz)
    with pytest.raises(ValueError, match="抓取方向"):
        e2r_hands.load(tmp_path, "vitra")


def test_optional_camera_matrix_and_column_flags(tmp_path):
    target = _sample(tmp_path)
    intr = tmp_path / "cam_intrinsics.json"
    intr.write_text(json.dumps({"left": {"fx": 100, "fy": 100, "cx": 32, "cy": 24}}))
    _replace(
        tmp_path / "hand_processor/hand_data_right.npz", hand_detected=np.ones((N, 1))
    )
    # Only world-to-camera is required. No projection is authorized by intrinsics alone.
    with np.load(tmp_path / "cam_extrinsics.npz", allow_pickle=False) as src:
        ext = {k: src[k] for k in ("R_w2c", "t_w2c")}
    np.savez(tmp_path / "cam_extrinsics.npz", **ext)
    clip, _, work, extra = e2r_hands.load(tmp_path, "vitra")
    assert extra == {}
    assert clip["provenance"]["source_files"]["cam_intrinsics.json"] == storage.digest(
        intr
    )
    np.testing.assert_allclose(work["hands"], target, atol=1e-12)

"""Verify the real mesh and twin if the optional Ego2Robot environment is installed."""

import json
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation


@pytest.fixture(scope="module")
def worker():
    pytest.importorskip("ego2robot")
    pytest.importorskip("mink")
    from pyramid import e2r_worker

    return e2r_worker


@pytest.mark.parametrize("human", [False, True])
def test_symmetric_rigid_placement_preserves_both_hands(worker, human):
    positions = np.array(
        [[[0.1, 0.2, 0.3], [-0.2, 0.0, 0.1]], [[0.2, 0.3, 0.37], [-0.1, 0.11, 0.14]]]
    )
    rotations = Rotation.from_euler("y", [[30], [0], [40], [180]], degrees=True)
    p = np.concatenate([positions, rotations.as_quat().reshape(2, 2, 4)], axis=-1)
    target, world, tool = worker.placement(p.reshape(-1, 14), human)
    points = target[:, :, :3]
    assert np.allclose(np.linalg.det(world[:3, :3]), 1)
    assert np.allclose(np.linalg.det(tool), 1)
    assert np.allclose((points - world[:3, 3]) @ world[:3, :3], positions)
    assert np.allclose(
        np.linalg.norm(points[:, 0] - points[:, 1], axis=1),
        np.linalg.norm(positions[:, 0] - positions[:, 1], axis=1),
    )
    assert np.allclose(
        Rotation.from_quat(target[:, :, 3:].reshape(-1, 4)).as_matrix(),
        world[:3, :3] @ rotations.as_matrix() @ tool,
    )


def test_original_dual_ik_and_geometry(worker, tmp_path):
    path = Path(__file__).resolve().parents[1] / "evidence/hands/demo.npz"
    if not path.is_file():
        pytest.skip("本地无 Humanola 参考片段")
    twin = worker.PlaybackTwin()
    with np.load(path, allow_pickle=False) as src:
        d = worker.replay(twin, {"hands": src["hands"]})
    assert d["body"].shape == (250, 22, 7)
    assert d["joints"].shape == (250, 2, 7)
    assert np.allclose(np.linalg.norm(d["body"][:, :, 3:], axis=-1), 1)
    assert np.all((d["width_m"] >= 0) & (d["width_m"] <= 0.08))
    assert np.allclose(
        np.linalg.norm(d["actual"] - d["target"][:, :, :3], axis=-1) * 1000, d["errors"][:, :, 0]
    )
    assert np.percentile(d["errors"][:, :, 0], 95) < 1.0
    assert np.count_nonzero(d["contacts"]) > 0
    mesh = tmp_path / "panda.bin"
    twin.mesh(mesh)
    raw = mesh.read_bytes()
    end = 4 + int.from_bytes(raw[:4], "little")
    chunks = json.loads(raw[4:end])
    assert set(x[0] for x in chunks) == set(range(11))
    assert len(raw) == end + sum(x[2] for x in chunks) * 6 * 4
    assert np.isfinite(np.frombuffer(raw, dtype="<f4", offset=end)).all()

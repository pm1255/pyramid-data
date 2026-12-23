"""The page export is testable without checkpoints, MP4s or a simulator."""

import json
from pathlib import Path

import numpy as np
import pytest

from scripts.export_embodiment import hand_diagram, project, tracking, verify_digest


def test_diagram_is_quantized_with_a_shared_scale():
    uv = np.random.default_rng(2026).uniform(0, 80, (250, 2, 21, 2))
    uv[:, 1, :, 0] += 120
    points = hand_diagram(uv)
    assert points.shape == (250, 2, 12, 2)
    assert np.issubdtype(points.dtype, np.integer)
    assert np.all(points[:, 0, :, 0] < points[:, 1, :, 0])
    np.testing.assert_array_equal(points, hand_diagram(2 * uv + 50))
    uv[16, 0, 4] = np.nan
    with pytest.raises(ValueError, match="Non-finite"):
        hand_diagram(uv)


def test_replay_recomputes_tracking_and_refuses_mismatched_frames():
    signals = {"source_frame_indices": np.arange(250)}
    rows = [{"source_frame": i, "strict_state": True} for i in range(250)]
    for side, target in (("left", [3, 4, 0]), ("right", [0, 0, 8])):
        signals["actual_pos_" + side] = np.zeros((250, 3))
        signals["action_pos_" + side] = np.tile(target, (250, 1)) / 1000
        for row in rows:
            row[side] = {"position_error_mm": 5 if side == "left" else 8}
    np.testing.assert_allclose(tracking(signals, rows), np.tile([5, 8], (250, 1)))
    rows[2]["right"]["position_error_mm"] = 0
    with pytest.raises(ValueError, match="tracking"):
        tracking(signals, rows)
    signals["source_frame_indices"][0] = 1
    with pytest.raises(ValueError, match="mapping"):
        tracking(signals, rows)


def test_export_rejects_unverified_sources(tmp_path):
    path = tmp_path / "verification.json"
    path.write_text(json.dumps(dict(source="RGB only", trainable=True)))
    with pytest.raises(ValueError, match="isolated"):
        project(tmp_path, tmp_path / "hands.npz")
    with pytest.raises(ValueError, match="digest"):
        verify_digest(path, "0" * 64)


def test_public_page_contains_only_quantized_points_and_diagnostics():
    path = Path(__file__).resolve().parents[1] / "docs" / "embodiment-data.js"
    data = json.loads(
        path.read_text().strip().removeprefix("window.EMBODIMENT = ").removesuffix(";")
    )
    assert set(data) == {"frames", "fps", "p95", "alerts"}
    assert data["fps"] == 30
    frames = np.asarray(data["frames"], dtype=float)
    assert frames.shape == (250, 90)
    assert np.isfinite(frames).all()
    xy = frames[:, 2:].reshape(-1, 2)
    assert np.array_equal(xy, np.rint(xy))
    assert np.all((xy >= 0) & (xy <= [160, 92]))
    worst = frames[:, :2].max(axis=1)
    assert data["alerts"] == np.flatnonzero(worst > 10).tolist() == list(range(28, 37))
    assert data["p95"] == pytest.approx(np.percentile(worst, 95), abs=0.01)
    assert int(worst.argmax()) == 32

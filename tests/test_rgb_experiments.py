"""These tests require no external models, simulator, GPU, or network access."""

import json
from pathlib import Path

import numpy as np
import pytest

from scripts import arm_diagnostics, e2r_rgb_depth, hand_spans
from scripts.e2r_rgb_clean import torso_boxes
from scripts.export_transfer import prepare_clip
from scripts.run_rgb_robot import checksum


def test_longest_spans_and_clip_boundaries():
    valid = np.array([[1, 1], [1, 1], [1, 0], [1, 1], [0, 0], [1, 1], [1, 1], [1, 1]])
    assert hand_spans.spans(valid) == [(3, 5, 8), (2, 0, 2), (1, 3, 4)]
    assert hand_spans.spans(valid * 0) == []
    with pytest.raises(ValueError):
        hand_spans.spans(valid * 2)


def test_reject_wrong_source_and_gaps_before_encoding(tmp_path):
    movie = tmp_path / "in.mp4"
    movie.write_bytes(b"fixture")
    dest = tmp_path / "take"
    tracks = tmp_path / "hands.npz"
    meta = dict(source="RGB only", video_sha256=checksum(movie), frames=3, fps=30)
    np.savez(
        tracks,
        metadata=json.dumps(meta),
        uv=np.zeros((3, 2, 21, 2)),
        local=np.zeros((3, 2, 21, 3)),
        valid=[[1, 1], [1, 0], [1, 1]],
        handedness_score=np.zeros((3, 2)),
    )
    with pytest.raises(ValueError, match="Incomplete hands"):
        prepare_clip(movie, tracks, dest, 0, 3)
    with pytest.raises(ValueError, match="length"):
        prepare_clip(movie, tracks, dest, 0, 4)
    movie.write_bytes(b"other input")
    with pytest.raises(ValueError, match="Unmatched"):
        prepare_clip(movie, tracks, dest, 0, 3)
    assert not dest.exists()


def test_bottom_shirt_gate():
    shirt = [0.9, "a white shirt", [10, 30, 40, 95]]
    laundry = [0.9, "a shirt", [10, 20, 40, 60]]
    assert torso_boxes({0: [laundry, shirt]}, 100) == {0: [shirt]}
    assert torso_boxes({0: [shirt], 15: [laundry]}, 100) == {}


def test_depth_sampling_and_cache_provenance(tmp_path):
    frame_ids = e2r_rgb_depth.keyframes(250)
    assert len(frame_ids) == 26 and frame_ids[0] == 0 and frame_ids[-1] == 249
    assert np.all(np.diff(frame_ids) > 0)
    assert e2r_rgb_depth.keyframes(2).tolist() == [0, 1]
    with pytest.raises(ValueError):
        e2r_rgb_depth.keyframes(1)
    f = tmp_path / "metric.npz"
    data = dict(sha256="movie", fps=30, wh=[6, 4], models=json.dumps({"model": "rev"}))
    np.savez(f, depth=np.ones((3, 4, 6)), **data)
    args = ("movie", (6, 4), 3, 30, {"model": "rev"})
    e2r_rgb_depth.check_cache(f, *args)
    with pytest.raises(ValueError, match="different movie"):
        e2r_rgb_depth.check_cache(f, "other", *args[1:])
    with pytest.raises(ValueError, match="different movie"):
        e2r_rgb_depth.check_cache(f, *args[:-1], {"model": "other"})
    np.savez(f, depth=np.zeros((3, 4, 6)), **data)
    with pytest.raises(ValueError, match="Invalid cached"):
        e2r_rgb_depth.check_cache(f, *args)
    with pytest.raises(ValueError, match="model file"):
        e2r_rgb_depth.verify_models(tmp_path)


def test_depth_decode_from_public_clip():
    movie = Path(__file__).resolve().parents[1] / "docs/media/cases/box.mp4"
    frames, fps = e2r_rgb_depth.read(movie, 80)
    assert len(frames) == 180 and fps == pytest.approx(25)
    assert frames[0].shape == (64, 80, 3)


def test_extended_grid_and_tracking():
    offsets = set(arm_diagnostics.candidate_offsets())
    assert len(offsets) == 90 and (0.40, 0.34, 0.60) in offsets
    result = arm_diagnostics.tracking(
        dict(
            tracking_error_left=np.array([0.004, 0.012, 0.001]),
            tracking_error_right=np.array([0.005, 0.007, 0.002]),
            source_frame_indices=np.array([10, 11, 13]),
        )
    )
    assert result["peak_mm"] == pytest.approx(12)
    assert result["peak_source_frame"] == 11
    assert result["frames_over_10mm"] == 1

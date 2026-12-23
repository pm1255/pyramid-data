"""The release montage must match the audited 250-frame study."""

from contextlib import ExitStack
from pathlib import Path

import av
import numpy as np
import pytest

from scripts.export_arms import STEM, MODELS, diagnostics
from scripts.run_rgb_robot import checksum, read_json
from scripts.verify_replay import CLIP, COUNT, FPS, WIDTH, HEIGHT, decoded, SHA256

MEDIA = Path(__file__).resolve().parents[1] / "docs/media"


def test_three_arm_movie_tracks_same_camera_frames():
    meta = read_json(MEDIA / (STEM + ".json"))["meta"]
    path = MEDIA / (STEM + ".mp4")
    assert checksum(path) == meta["video_sha256"]
    assert checksum(MEDIA / (STEM + ".jpg")) == meta["poster_sha256"]
    assert meta["top_row_sha256"] == SHA256
    assert meta["layout"] == [["rgb", "panda"], ["ur5e", "iiwa"]]
    assert (meta["frames"], meta["fps"]) == (COUNT, FPS)
    assert not meta["calibrated"] and not meta["trainable"]
    with ExitStack() as stack:
        top = decoded(stack.enter_context(av.open(str(CLIP))), (2 * WIDTH, HEIGHT))
        grid = decoded(stack.enter_context(av.open(str(path))), (2 * WIDTH, 2 * HEIGHT))
        for source, rendered in zip(top, grid, strict=True):
            # Compare luma for every frame, allowing for a second lossy encode.
            a = source.to_ndarray(format="yuv420p")[:HEIGHT]
            b = rendered.to_ndarray(format="yuv420p")[:HEIGHT]
            assert np.abs(np.subtract(a, b, dtype=np.int16)).mean() < 3


@pytest.mark.parametrize(
    "name,peak,alerts", [("Panda", 32, 9), ("UR5e", 130, 0), ("IIWA", 91, 7)]
)
def test_public_metrics(name, peak, alerts):
    row = read_json(MEDIA / (STEM + ".json"))[name.lower()]
    assert (row["dof"], row["gripper_joints"], row["max_opening_mm"]) == MODELS[name]
    assert row["strict_states"] == COUNT
    assert row["strict_actions"] == COUNT - 1
    assert row["contact_frames"] == row["self_contact_frames"] == 0
    assert row["interpolated_contact_samples"] == 0
    check = diagnostics(row["errors_mm"])
    assert check["peak_frame"] == row["peak_frame"] == peak
    assert len(check["alerts"]) == alerts
    assert check["alerts"] == row["alerts"]
    for key in ("peak_mm", "p95_mm"):
        assert check[key] == pytest.approx(row[key], abs=1.1e-6)


def test_error_profile_takes_worse_hand_per_frame_and_strict_threshold():
    errors = np.zeros((COUNT, 2))
    errors[5] = [10, 1]
    errors[20] = [0, 12]
    errors[30] = [14, 0]
    assert diagnostics(errors)["alerts"] == [20, 30]
    assert diagnostics(errors)["peak_frame"] == 30
    for invalid in (errors[:-1], errors[:, :1], -errors, np.full_like(errors, np.nan)):
        with pytest.raises(ValueError, match="distances"):
            diagnostics(invalid)

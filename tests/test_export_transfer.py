"""Regression checks for the Humanola excerpts and opt-in torso mask."""

from pathlib import Path

import av
import numpy as np
import pytest

from scripts.e2r_rgb_clean import refine
from scripts.export_transfer import SAMPLES, FPS
from scripts.run_rgb_robot import checksum, read_json, timeline

MEDIA = Path(__file__).resolve().parents[1] / "docs/media/transfer"


def test_skip_shirt_preserves_hand_mask_and_default_is_unchanged():
    images = [np.full((180, 300, 3), 255, np.uint8)]
    masks = np.zeros((1, 180, 300), np.uint8)
    masks[:, 15:65, 20:40] = 1
    boxes = {0: [(0.9, "white shirt", [90, 100, 190, 180])]}
    enabled = refine("humanola", images, masks.copy(), boxes)
    assert enabled[0, 130, 120] == enabled[0, 25, 25] == 1
    for detections in (boxes, {0: []}):
        actual = refine("humanola", images, masks.copy(), detections, skip_shirt=True)
        assert np.array_equal(actual, masks)


@pytest.mark.parametrize("sample", SAMPLES)
def test_movie_timeline_and_ik_metrics(sample):
    digest, start, stop = SAMPLES[sample]
    report = read_json(MEDIA / "metrics.json")[sample]
    path = MEDIA / (sample + ".mp4")
    n = stop - start
    assert report["source_sha256"] == digest
    assert [report["start"], report["stop"], report["frames"], report["fps"]] == [
        start,
        stop,
        n,
        FPS,
    ]
    assert report["robot"] == "Panda" and not report["trainable"]
    assert report["shirt_refinement"] == (sample == "006")
    assert timeline(path, n, FPS) == dict(
        width=1536, height=480, frames=n, fps=FPS, sha256=report["video_sha256"]
    )
    with av.open(str(path)) as movie:
        assert len(movie.streams) == 1
    assert checksum(MEDIA / (sample + ".jpg")) == report["poster_sha256"]
    errors = np.array(report["errors_mm"])
    assert errors.shape == (n, 2)
    worst = errors.max(axis=1)
    assert int(worst.argmax()) == report["peak_frame"]
    assert worst.max() == pytest.approx(report["peak_mm"], abs=6e-6)
    assert np.percentile(worst, 95) == pytest.approx(report["p95_mm"], abs=6e-6)
    assert int((worst > 50).sum()) == report["position_failures"]
    accepted = np.ones(n, bool)
    accepted[report["failed_frames"]] = False
    assert accepted.sum() == report["strict_states"]
    assert (accepted[1:] & accepted[:-1]).sum() == report["strict_actions"]
    if sample == "007":
        assert report["strict_states"] == 70 and report["peak_frame"] == 59
        assert len(report["contact_intervals"]) == 5
        assert report["contact_frames"] == 0 and report["cross_contact_samples"] == 28
    else:
        assert accepted.all() and not report["contact_intervals"]

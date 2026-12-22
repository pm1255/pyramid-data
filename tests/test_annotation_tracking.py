"""Real ALOHA sample and synthetic edge cases. No network or automatic model downloads."""
from itertools import islice
import json
import os
from pathlib import Path

import av
import cv2
import numpy as np
import pytest

from pyramid.annotation.tracking import track

ROOT = Path(__file__).resolve().parents[1]
ALOHA = ROOT / "sources/sim/videos/chunk-000/observation.images.top/episode_000000.mp4"


def aloha(n):
    with av.open(str(ALOHA)) as clip:
        return [f.to_ndarray(format="rgb24") for f in islice(clip.decode(video=0), n)]


@pytest.mark.skipif(os.getenv("TEST_GROUNDED_SAM2") != "1", reason="Explicit local weights test")
def test_grounded_sam2_real(tmp_path):
    frames = aloha(6)
    data = track(frames, tmp_path, backend="grounded_sam2", model_dir=ROOT / ".models",
                 query="a red cube.")
    print(json.dumps(data, ensure_ascii=False)[:1200])
    assert data["backend"] == "grounded_sam2"
    target = data["tracks"][0]
    assert target["seed"]["origin"] == "grounding_dino"
    assert [o["frame"] for o in target["observations"]] == list(range(6))
    for item in target["observations"]:
        mask = cv2.imread(str(tmp_path / item["mask"]), cv2.IMREAD_GRAYSCALE)
        assert mask.shape == frames[0].shape[:2]
        assert mask[261, 364] and 0 < item["score"] <= 1


@pytest.mark.skipif(not ALOHA.is_file(), reason="Optional ALOHA video from scripts/fetch_sim.py")
def test_aloha_full_clip_offline_auto(tmp_path):
    data = track(aloha(400), tmp_path)
    assert data["backend"] == "opencv" and not data["verified"]
    target, = data["tracks"]
    assert target["seed"]["origin"] == "color"
    obs = target["observations"]
    assert len(obs) == 400 and target["status"] == "candidate"
    assert obs[0]["box"][0] > 340 and obs[-1]["box"][0] < 260
    for item in obs[::40]:
        mask = cv2.imread(str(tmp_path / item["mask"]), cv2.IMREAD_GRAYSCALE)
        x, y, w, h = cv2.boundingRect(mask)
        assert mask.shape == (480, 640) and cv2.countNonZero(mask) == item["area"]
        assert item["box"] == [x, y, x+w, y+h]
        assert 0 < item["score"] <= 1
    json.dumps(data, allow_nan=False)


def squares(rgb):
    frames = np.zeros((10, 80, 120, 3), dtype=np.uint8)
    for t, frame in enumerate(frames):
        frame[20:34, 10+t*6:24+t*6] = rgb
    return list(frames)


def test_motion_without_color_and_no_false_semantics(tmp_path):
    data = track(squares(175), tmp_path, backend="opencv", query="a cup")
    target, = data["tracks"]
    assert target["seed"]["origin"] == "motion"
    assert target["label"] == "运动区域" and data["issues"]
    assert target["coverage"] == 1
    assert target["observations"][-1]["box"] == [64, 20, 78, 34]


def test_seed_reverse_occluded_recovered_and_no_fabricated_boxes(tmp_path):
    frames = squares([240, 20, 45])
    frames[7].fill(0)
    data = track(frames, tmp_path, seeds=[{"frame": 5, "label": "候选",
                                        "box": [40, 20, 54, 34], "score": .83}])
    target, = data["tracks"]
    assert not target["verified"] and data["issues"]
    obs = target["observations"]
    assert [o["frame"] for o in obs] == [i for i in range(10) if i != 7]
    assert all(o["score"] <= .83 for o in obs)


def test_no_object_or_model(tmp_path):
    blank = [np.zeros((80, 120, 3), np.uint8)]
    assert track(blank, tmp_path)["tracks"] == []
    assert not list(tmp_path.rglob("*.png"))
    with pytest.raises(FileNotFoundError, match="model_dir"):
        track(blank, tmp_path, backend="grounded_sam2")
    with pytest.raises(ValueError, match="RGB"):
        track([blank[0].astype(float)], tmp_path)
    with pytest.raises(ValueError, match="帧号"):
        track(blank, tmp_path, seeds=[{"frame": 1, "label": "x", "box": [0, 0, 1, 1]}])
    with pytest.raises(ValueError, match="检测框"):
        track(blank, tmp_path, seeds=[{"frame": 0, "label": "x", "box": [0, 0, 0, 0]}])

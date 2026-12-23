"""The public examples contain only approved summaries, never source text."""

import json
from pathlib import Path

import pytest

from scripts.export_evidence import evidence, interval, measure
from scripts.verify_tags import compare, verify


def test_window_public_fields():
    hand = dict(
        valid=True,
        primitives=["move"],
        distance_m=0.011,
        delta_xyz_m=[0, 0.011, 0],
        rotation_deg=2,
        gripper={"change": "stable"},
    )
    right = dict(
        hand,
        distance_m=0.02,
        delta_xyz_m=[0, 0, -0.02],
        gripper={"change": "close"},
        primitives=["move", "rotate", "gripper_close"],
    )
    window = dict(
        start=184,
        end=200,
        path="private",
        episode_id="unpublished ID",
        measurement=dict(
            valid=True,
            reference_frame="episode_right_anchor",
            hands=dict(left=hand, right=right),
        ),
    )
    assert measure(window) == [
        184,
        200,
        1.1,
        2.0,
        dict(
            coordination="右侧为主",
            motion="双侧不同运动",
            gripper="闭合",
            direction="-Z",
        ),
    ]
    window["publish_measurement"] = False
    with pytest.raises(ValueError, match="Unexpected labels"):
        measure(window)


@pytest.mark.parametrize(
    "frames", [[], [4, 1], [1, 1], [-1, 1], [1, 5], ["1", 2], [True, 2]]
)
def test_frame_ranges(frames):
    with pytest.raises(ValueError):
        evidence((0, 4), dict(status="verified", evidence_frames=frames))


def test_interval_and_status():
    assert interval(dict(start=1, end=2)) == (1, 2)
    with pytest.raises(ValueError):
        interval(dict(start=4, end=3))
    with pytest.raises(ValueError):
        evidence((1, 2), dict(status="rejected", evidence_frames=[1]))


def test_timeline_snapshot():
    page = Path(__file__).resolve().parents[1] / "docs/evidence-data.js"
    umi, ego = json.loads(
        page.read_text().removeprefix("window.EXAMPLES = ").rstrip(";\n")
    )
    assert umi["goal"][:2] == [184, 275]
    assert umi["windows"][0][:4] == [184, 200, 1.08, 2.08]
    assert len(umi["windows"]) == 6 and len(umi["motions"]) == 1
    assert ego["windows"] == [] and len(ego["motions"]) == 2
    for case in (umi, ego):
        a, b, ticks = case["goal"]
        assert 0 <= a <= min(ticks) <= max(ticks) <= b < case["frames"]
        for start, end, points in case["motions"]:
            assert a <= start <= min(points) < max(points) <= end <= b


def test_verify_disagreements(tmp_path):
    with pytest.raises(ValueError, match="Specify"):
        verify(tmp_path)
    with pytest.raises(ValueError, match="Invalid"):
        verify(tmp_path, "../runs")
    with pytest.raises(ValueError, match="Different"):
        compare([{"x": 1}], [{"x": 2}], "window")
    with pytest.raises(ValueError):
        compare(["a"], ["a", "b"], "episode")

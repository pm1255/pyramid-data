"""The public trajectory should change coordinate frames without distorting motion."""

import json
from math import dist
from itertools import combinations

from scripts.export_alignment import DEST


def test_published_alignment():
    raw = DEST.read_text(encoding="utf-8")
    data = json.loads(raw.removeprefix("window.ALIGNMENT=").removesuffix(";\n"))
    frames = data["frames"]
    assert len(frames) == len(data["source"]) == len(data["aligned"]) == 31
    assert sorted(set(frames)) == frames
    assert frames[0] == 0 and frames[-1] == 452
    assert {184, 200, 275} <= set(frames)
    assert data["aligned"][0][1] == [0, 0, 0]

    # A common rigid transform preserves cross-hand and cross-time distances.
    # Each of the four endpoints is rounded to 0.01 mm in each axis.
    points = [
        (source[hand], aligned[hand])
        for source, aligned in zip(data["source"], data["aligned"], strict=True)
        for hand in range(2)
    ]
    for (a, x), (b, y) in combinations(points, 2):
        assert abs(dist(a, b) - dist(x, y)) < 0.035

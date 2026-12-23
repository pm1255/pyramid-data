"""Regression checks for the public, de-identified motion plot."""

import hashlib
import json
from collections import Counter

import pytest

from scripts.export_map import TARGET, export
from scripts.export_study import SKILLS


def parse(js):
    return json.loads(js.removeprefix("window.MOTION_MAP=").removesuffix(";\n"))


def test_map_matches_study():
    plot = parse(TARGET.read_text(encoding="utf-8"))
    assert plot["variance"] == [15.32, 11.38]
    pts = plot["points"]
    assert len(pts) == 1130
    assert Counter(p[3] for p in pts) == {0: 904, 1: 113, 2: 113}
    assert {p[2] for p in pts} == set(range(1, 13))
    assert all(len(p) == 9 and p[4] in SKILLS for p in pts)
    assert sum(p[7] < 0 for p in pts if p[3] == 0) == 22
    assert all(p[7] is None and p[8] == 0 for p in pts if p[3] != 0)
    assert pts[0][2:] == [8, 0, "取出", 18.08, 3.04, 0.3402, 43.218]


def test_map_discards_source_metadata_and_rejects_changes(tmp_path):
    summary = {
        "files": {},
        "trajectory": {
            "meta": {
                "count": 1,
                "fit_count": 1,
                "explained_ratio": [0.2, 0.1],
            }
        },
    }
    for name, record in [
        (
            "trajectories",
            dict(cluster="C01", x=0.25, y=-0.12, duration_s=10, path_m=1.5),
        ),
        ("tags", dict(skill="放置", task="private instruction")),
        (
            "scores",
            dict(split="train", cosine=-0.1, pair_weights={"combined": 0.00001}),
        ),
    ]:
        raw = json.dumps({"id": "internal-identity", **record}).encode()
        filename = name + ".jsonl"
        (tmp_path / filename).write_bytes(raw)
        summary["files"][filename] = hashlib.sha256(raw).hexdigest()
    (tmp_path / "summary.json").write_text(json.dumps(summary))
    assert parse(export(tmp_path)) == {
        "variance": [20, 10],
        "points": [[0.25, -0.12, 1, 0, "放置", 10, 1.5, -0.1, 10]],
    }
    (tmp_path / "tags.jsonl").write_text("{}")
    with pytest.raises(ValueError, match="checksum"):
        export(tmp_path)

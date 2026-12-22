"""Check the public label export using generated inputs only."""

import hashlib
import json
from pathlib import Path

import pytest

from scripts.export_tags import TAG_VERSION, UNKNOWN, export, extract


def episode(i, **fields):
    return {
        "id": f"private-episode-{i}",
        "version": TAG_VERSION,
        "published": True,
        "matches": {"skill": [{"text": "private phrase"}]},
        "verified": [{"value": "private evidence"}],
        "skill": "放置",
        "skills": ["放置", "打开", "打开"],
        "object": "杯子",
        "objects": ["杯子", "桌布"],
        "scene": UNKNOWN,
        "scenes": [],
        "context": UNKNOWN,
        "contexts": [],
        "motion": UNKNOWN,
        "coordination": UNKNOWN,
        "direction": UNKNOWN,
        "gripper": UNKNOWN,
        **fields,
    }


def prepare(folder, records, count=None):
    tags = b"".join(json.dumps(r).encode() + b"\n" for r in records)
    summary = {
        "tag_version": TAG_VERSION,
        "totals": {"all": len(records) if count is None else count},
        "files": {"tags.jsonl": hashlib.sha256(tags).hexdigest()},
    }
    (folder / "tags.jsonl").write_bytes(tags)
    (folder / "summary.json").write_text(json.dumps(summary))


def parse(path):
    js = path.read_text(encoding="utf-8")
    assert js.startswith("window.TAG_STATS = ") and js.endswith(";\n")
    assert "private" not in js and UNKNOWN not in js
    return json.loads(js.partition(" = ")[2][:-2])


def test_multiple_mentions_and_missing_measurements(tmp_path):
    prepare(
        tmp_path,
        [
            episode(1, motion="平移", coordination="双侧活动"),
            episode(2, published=False),
            episode(3, skill="打开", skills=["打开"], coordination="右侧为主"),
            episode(4, skill=UNKNOWN, skills=[], coordination="右侧为主"),
        ],
    )
    export(tmp_path, tmp_path / "public")
    result = parse(tmp_path / "public/tags.js")
    d = result["dimensions"]
    assert result["total"] == 4
    assert d["skill"] == {
        "known": 3,
        "primary": [["放置", 2], ["打开", 1]],
        "all": [["打开", 3], ["放置", 2]],
    }
    assert d["object"]["known"] == 4
    assert d["scene"] == dict(known=0, primary=[], all=[])
    assert d["motion"]["primary"] == d["motion"]["all"] == [["平移", 1]]
    assert d["coordination"]["known"] == 3
    assert result["cross"] == {
        "rows": ["打开", "放置"],
        "columns": ["双侧活动", "右侧为主"],
        "counts": [[0, 1], [1, 0]],
    }


@pytest.mark.parametrize(
    "bad",
    [
        {"version": "private"},
        {"skills": ["放置", "private"]},
        {"objects": ["杯子", "放置"]},
        {"object": "桌布"},
        {"direction": "private"},
        {"published": False, "motion": "平移"},
    ],
)
def test_unapproved_labels_never_reach_the_page(tmp_path, bad):
    prepare(tmp_path, [episode(1, **bad)])
    with pytest.raises(ValueError):
        export(tmp_path, tmp_path / "public")
    assert not (tmp_path / "public/tags.js").exists()


def test_integrity_before_aggregation(tmp_path):
    prepare(tmp_path, [episode(1), episode(1)])
    with pytest.raises(ValueError, match="episode ID"):
        extract(tmp_path)
    prepare(tmp_path, [episode(1)], count=2)
    with pytest.raises(ValueError, match="Incomplete"):
        extract(tmp_path)
    (tmp_path / "tags.jsonl").write_bytes(b"")
    with pytest.raises(ValueError, match="checksum"):
        extract(tmp_path)


def test_public_snapshot_conserves_counts():
    result = parse(Path(__file__).resolve().parents[1] / "docs/tags.js")
    for facet in result["dimensions"].values():
        assert sum(n for _, n in facet["primary"]) == facet["known"] <= result["total"]
        assert all(0 < n <= facet["known"] for _, n in facet["all"])
    cross = result["cross"]
    assert len(cross["rows"]) == len(cross["counts"])
    assert all(len(row) == len(cross["columns"]) for row in cross["counts"])
    assert sum(map(sum, cross["counts"])) <= min(
        result["dimensions"][key]["known"] for key in ("skill", "coordination")
    )

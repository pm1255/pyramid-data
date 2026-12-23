"""Exercise the paper's comparison using only generated records."""

import hashlib
import json
from pathlib import Path

import pytest

from scripts.export_trace import TAG_VERSION, extract


@pytest.fixture
def run():
    files = {name: [] for name in ("train", "tags", "scores", "trajectories")}
    # Both d and a match the first case. Choose by identifier, not by input
    # order or gradient score.
    for key, cluster, item, direction, cosine in [
        ("d", "C02", "餐盒", "+X", 0.95),
        ("c", "C04", "牙刷", "-Y", 0.2),
        ("b", "C10", "餐盒", "-Z", 0.5),
        ("a", "C08", "餐盒", "+X", 0.3),
    ]:
        key = "private-" + key
        files["train"].append(
            dict(
                episode_id=key,
                dataset="HiFi-UMI-2K",
                skill="取出",
                cluster=cluster,
                split="train",
                recipe="combined",
                pairs=20,
                pair_probability=0.01,
            )
        )
        measured = dict(
            motion="平移",
            gripper="稳定",
            direction=direction,
            coordination="左侧为主" if item == "牙刷" else "双侧活动",
        )
        files["tags"].append(
            dict(
                id=key,
                published=True,
                version=TAG_VERSION,
                skill="取出",
                object=item,
                scene="未知",
                context="未知",
                **measured,
                counts={k: {v: 21} for k, v in measured.items()},
                verified=[{"type": "子任务", "value": "private description"}],
            )
        )
        files["scores"].append(
            dict(
                id=key,
                split="train",
                pairs=20,
                cosine=cosine,
                pair_weights=dict(
                    baseline=1 / 80, coverage=0.011, gradient=0.009, combined=0.01
                ),
            )
        )
        files["trajectories"].append(
            dict(
                id=key,
                cluster=cluster,
                duration_s=2,
                path_m=1,
                speed_mps=[[i / 100, 0.1] for i in range(16)],
            )
        )
    return files


def write_run(folder, files):
    train = dict(episodes=4, pairs=80)
    summary = {"proxy": {"seed": 42, "splits": {"train": train}}, "files": {}}
    for name, records in files.items():
        path = folder / (name + ".jsonl")
        body = b"".join(json.dumps(row).encode() + b"\n" for row in records)
        path.write_bytes(body)
        summary["files"][path.name] = hashlib.sha256(body).hexdigest()
    (folder / "summary.json").write_text(json.dumps(summary), encoding="utf-8")


def test_select_before_scoring_and_export_rounded_aggregates(tmp_path, run):
    write_run(tmp_path, run)
    result = extract(tmp_path)
    assert "private" not in json.dumps(result)
    assert [c["cosine"] for c in result["cases"]] == [0.3, 0.5, 0.2]
    assert result["groups"] == {"C02": 1, "C04": 1, "C08": 1, "C10": 1}
    case = result["cases"][0]
    assert case["labels"] == [
        "取出",
        "餐盒",
        "未知",
        "未知",
        "平移",
        "双侧活动",
        "+X",
        "稳定",
    ]
    assert case["cmps"] == [[2 * i + 0.5 for i in range(8)], [10] * 8]
    assert case["ppm"] == [12500, 11000, 9000, 10000]
    assert case["modes"] == [21, 21, 21]


@pytest.mark.parametrize(
    "name, changes, message",
    [
        ("tags", {"published": False}, "Unmatched"),
        ("tags", {"scene": "private scene"}, "Unknown label"),
        ("scores", {"split": "test"}, "Unmatched"),
        ("trajectories", {"speed_mps": [[0, 0]]}, "16 bins"),
        ("train", {"skill": "放置"}, "Inconsistent"),
    ],
)
def test_inconsistent_records_are_rejected(tmp_path, run, name, changes, message):
    run[name][-1].update(changes)
    write_run(tmp_path, run)
    with pytest.raises(ValueError, match=message):
        extract(tmp_path)


def test_checksum_is_checked_before_case_selection(tmp_path, run):
    write_run(tmp_path, run)
    (tmp_path / "train.jsonl").write_bytes(b"")
    with pytest.raises(ValueError, match="checksum"):
        extract(tmp_path)


def test_public_snapshot_agrees_with_the_annotation_example():
    docs = Path(__file__).resolve().parents[1] / "docs"
    page = (docs / "trace.js").read_text(encoding="utf-8")
    study = json.JSONDecoder().raw_decode(page.split("const observations = ", 1)[1])[0]
    evidence = (docs / "evidence-data.js").read_text(encoding="utf-8")
    example = json.JSONDecoder().raw_decode(evidence.split("window.EXAMPLES = ", 1)[1])[
        0
    ][0]
    a, b, c = study["cases"]
    assert a["windows"] == example["measured"]
    assert a["seconds"] == (example["frames"] - 1) / example["fps"]
    assert sum(study["groups"].values()) == 74
    assert a["cluster"] == b["cluster"] != c["cluster"]
    assert a["ppm"][1] == b["ppm"][1] < c["ppm"][1]
    assert a["ppm"][3] < c["ppm"][3] < b["ppm"][3]
    assert c["cosine"] < a["cosine"] < b["cosine"]

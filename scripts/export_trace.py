"""Recreate the three worked examples on the project page, without source IDs.

    python -m scripts.export_trace path/to/analysis/runs/RUN --check

Without --check, print the compact aggregate snapshot used in docs/trace.js.
Selection is specific to this case study. Rank by episode ID within the matching
label group, before looking at gradients. A needs a verified subtask, B needs
at least 20 adjacent pairs and C needs a left-active toothbrush example.
"""

import argparse
from collections import Counter
import json
import math
from pathlib import Path

from scripts.export_study import RECIPES, check, number, rows
from scripts.export_tags import TAG_VERSION, UNKNOWN, VOCABULARY


def _case(row, tag, trajectory, score, total_pairs):
    check(
        row["dataset"] == "HiFi-UMI-2K"
        and row["split"] == score["split"] == "train"
        and row["pairs"] == score["pairs"]
        and row["recipe"] == "combined"
        and row["pair_probability"] == score["pair_weights"]["combined"]
        and row["cluster"] == trajectory["cluster"]
        and tag["published"] is True
        and tag["version"] == TAG_VERSION,
        "Unmatched training evidence",
    )
    windows = number(score["pairs"], 1) + 1
    for field in VOCABULARY:
        check(tag[field] in VOCABULARY[field] or tag[field] == UNKNOWN, "Unknown label")
    for field in ("motion", "coordination", "direction", "gripper"):
        hist = tag["counts"][field]
        check(
            set(hist) <= set(VOCABULARY[field])
            and sum(number(n) for n in hist.values()) == windows,
            "Invalid motion histogram",
        )
    weights = [number(score["pair_weights"][k], 0, 1) for k in RECIPES]
    check(math.isclose(weights[0] * total_pairs, 1), "Nonuniform baseline")
    # Show eight mean speeds per hand, never individual poses or measurements.
    speed = trajectory["speed_mps"]
    check(len(speed) == 16 and all(len(v) == 2 for v in speed), "Expected 16 bins")
    return {
        "cluster": row["cluster"],
        "labels": [tag[k] for k in VOCABULARY],
        "seconds": round(number(trajectory["duration_s"]), 2),
        "metres": round(number(trajectory["path_m"]), 2),
        "cmps": [
            [
                round(50 * (number(speed[i][side]) + number(speed[i + 1][side])), 1)
                for i in range(0, 16, 2)
            ]
            for side in range(2)
        ],
        "windows": windows,
        "modes": [
            tag["counts"][field][tag[field]]
            for field in ("motion", "coordination", "direction")
        ],
        "cosine": round(number(score["cosine"], -1, 1), 4),
        "ppm": [round(w * 1e6, 4) for w in weights],
    }


def extract(folder):
    summary = json.loads((folder / "summary.json").read_bytes())
    splits = summary["proxy"]["splits"]
    check(summary["proxy"]["seed"] == 42, "Expected study seed 42")

    def index(file, key="id"):
        result = {}
        for row in rows(folder, summary, file):
            check(row[key] not in result, "Duplicate record")
            result[row[key]] = row
        return result

    train = index("train.jsonl", "episode_id")
    tags = index("tags.jsonl")
    scores = index("scores.jsonl")
    trajectories = index("trajectories.jsonl")
    check(
        len(train) == splits["train"]["episodes"]
        and all(
            t["split"] == "train" and t["skill"] == tags[k]["skill"]
            for k, t in train.items()
        ),
        "Inconsistent split or skill",
    )
    cohort = sorted(k for k, t in train.items() if t["skill"] == "取出")
    clusters = Counter(train[k]["cluster"] for k in cohort)
    check(set(clusters) == {"C02", "C04", "C08", "C10"}, "Unexpected clusters")

    def first(item, direction, condition):
        for key in cohort:
            tag = tags[key]
            if (
                tag["object"] == item
                and tag["direction"] == direction
                and condition(tag, train[key])
            ):
                return _case(
                    train[key],
                    tag,
                    trajectories[key],
                    scores[key],
                    splits["train"]["pairs"],
                )
        raise ValueError("Missing case")

    return {
        "groups": dict(sorted(clusters.items())),
        "cases": [
            first(
                "餐盒",
                "+X",
                lambda t, _: any(v["type"] == "子任务" for v in t["verified"]),
            ),
            first("餐盒", "-Z", lambda _, r: r["pairs"] >= 20),
            first("牙刷", "-Y", lambda t, _: t["coordination"] == "左侧为主"),
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    snapshot = extract(args.run)
    if args.check:
        page = Path(__file__).resolve().parents[1] / "docs" / "trace.js"
        content = page.read_text(encoding="utf-8").split("const observations = ", 1)[1]
        check(
            json.JSONDecoder().raw_decode(content)[0] == snapshot,
            "Study snapshot differs",
        )
    else:
        print(json.dumps(snapshot, ensure_ascii=False, allow_nan=False))

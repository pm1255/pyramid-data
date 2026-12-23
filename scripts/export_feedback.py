"""Audit aggregate training gradient signs and validation support in docs/mixing.js.

python -m scripts.export_feedback path/to/analysis/runs/RUN --check

Without --check, print the public numeric snapshot. The validation losses are
only for the model selected at step 200. Never export IDs or raw gradients.
"""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re

from scripts.export_study import check, extract, number, rows


def extract_feedback(folder):
    study, steps = extract(folder)
    summary = json.loads((folder / "summary.json").read_bytes())
    proxy = summary["proxy"]
    check(proxy["selected"] == "combined", "Expected the published combined run")
    check(steps == list(range(0, 201, 20)), "Unexpected budget")
    skills = {row["id"]: row["skill"] for row in rows(folder, summary, "tags.jsonl")}
    negative, clips, pairs = Counter(), Counter(), Counter()
    for row in rows(folder, summary, "scores.jsonl"):
        name = skills[row["id"]]
        if row["split"] == "train":
            negative[name] += number(row["cosine"], -1, 1) < 0
        if row["split"] == "validation":
            clips[name] += 1
            pairs[name] += number(row["pairs"], 1)
    losses = {}
    for row in proxy["validation_by_skill"]:
        name = row["skill"]
        check(name not in losses and row["pairs"] == pairs[name], "Inconsistent skill")
        losses[name] = number(row["loss"])
    check(set(losses) == set(clips) <= set(study["skills"]), "Unmatched skill")
    check(
        sum(clips.values()) == proxy["splits"]["validation"]["episodes"],
        "Missing validation record",
    )
    check(
        sum(pairs.values()) == proxy["splits"]["validation"]["pairs"],
        "Missing validation pair",
    )
    mse = math.fsum(v * pairs[k] for k, v in losses.items()) / sum(pairs.values())
    selected = next(r for r in study["recipes"] if r["id"] == "combined")
    check(
        math.isclose(mse, selected["validation_loss"]),
        "Skill losses disagree with curve",
    )
    return {
        name: [
            negative[name],
            clips[name],
            pairs[name],
            round(losses[name], 4) if name in losses else None,
        ]
        for name in study["skills"]
    }


def snapshot():
    code = (Path(__file__).resolve().parents[1] / "docs" / "mixing.js").read_text(
        encoding="utf-8"
    )
    return json.loads(re.search(r"const feedback = (\{.*?\});", code, re.S)[1])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = extract_feedback(args.run)
    if args.check:
        check(snapshot() == data, "Mixing figure differs from study")
    else:
        print(json.dumps(data, ensure_ascii=False))

"""Export aggregate results for the public project page.

    python scripts/export_study.py path/to/analysis/runs/RUN --out docs

The run must contain summary.json, train.jsonl and scores.jsonl. The training
manifest maps episodes to skills and contains only the selected recipe. The
score file supplies the probabilities of the other three recipes. The join
stays in memory. Only approved category names and numeric summaries leave it.
This script uses only Python's standard library.
"""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path


RECIPES = ("baseline", "coverage", "gradient", "combined")
SKILLS = frozenset(
    "放置 折叠 拿取 取出 打开 更换 推动 关闭 清理 卷起 擦洗 摆正 放回".split()
)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def number(value, low=0, high=math.inf):
    check(
        type(value) in (int, float) and math.isfinite(value) and low <= value <= high,
        "Invalid numeric statistic",
    )
    return value


def rows(folder, summary, name):
    data = (folder / name).read_bytes()
    check(
        hashlib.sha256(data).hexdigest() == summary["files"][name],
        "Run checksum mismatch",
    )
    for line in data.splitlines():
        yield json.loads(line)


def aggregate(folder, summary, skills, selected):
    scores = {}
    for record in rows(folder, summary, "scores.jsonl"):
        if record["split"] == "train":
            key = record["id"]
            check(key not in scores, "Duplicate training score")
            scores[key] = record["probabilities"]
    counts = {skill: 0 for skill in skills}
    masses = {skill: {name: [] for name in RECIPES} for skill in skills}
    for row in rows(folder, summary, "train.jsonl"):
        skill = row["skill"]
        check(skill in counts and row["split"] == "train", "Invalid training group")
        probabilities = scores.pop(row["episode_id"], None)
        check(probabilities is not None, "Missing or duplicate training episode")
        check(
            row["recipe"] == selected and row["probability"] == probabilities[selected],
            "Training manifest and scores disagree",
        )
        counts[skill] += 1
        for name in RECIPES:
            masses[skill][name].append(number(probabilities[name], 0, 1))
    expected = summary["proxy"]["splits"]["train"]["episodes"]
    check(
        not scores and sum(counts.values()) == expected, "Incomplete training manifest"
    )
    shares = [
        dict(
            name=skill,
            episodes=counts[skill],
            **{name: math.fsum(masses[skill][name]) for name in RECIPES},
        )
        for skill in skills
    ]
    for name in RECIPES:
        check(
            math.isclose(math.fsum(s[name] for s in shares), 1), "Invalid sampling mass"
        )
    return shares


def extract(folder):
    summary = json.loads((folder / "summary.json").read_bytes())
    proxy = summary["proxy"]
    skills = proxy["skills"]
    check(proxy["status"] == "ok", "No completed proxy study")
    check(
        isinstance(skills, list)
        and len(set(skills)) == len(skills)
        and set(skills) <= SKILLS,
        "Unapproved or repeated skill category",
    )
    matrix = [[number(value, -1, 1) for value in row] for row in proxy["matrix"]]
    size = len(skills)
    check(
        len(matrix) == size and all(len(row) == size for row in matrix), "Matrix shape"
    )
    selected = proxy["selected"]
    candidates = {r["id"]: r for r in proxy["recipes"]}
    repeated = {r["id"]: r for r in proxy["stability"]["recipes"]}
    check(
        selected in RECIPES and set(candidates) == set(RECIPES), "Expected four recipes"
    )
    budget = proxy["budget"]
    steps, interval = budget["steps"], budget["interval"]
    check(
        type(steps) is int and type(interval) is int and 0 < interval <= steps,
        "Bad budget",
    )
    recipes = []
    for name in RECIPES:
        r, rep = candidates[name], repeated[name]
        curve = [number(value) for value in r["curve"]]
        check(
            len(curve) == 1 + math.ceil(steps / interval)
            and curve[-1] == r["validation_loss"],
            "Inconsistent validation curve",
        )
        recipes.append(
            dict(
                id=name,
                curve=curve,
                validation_loss=curve[-1],
                ess=number(r["ess"]),
                mean=number(rep["mean"]),
                std=number(rep["std"]),
                wins=number(rep["wins"]),
            )
        )
    test = {
        "baseline": number(proxy["baseline_test_loss"]),
        selected: number(proxy["test_loss"]),
    }
    shares = aggregate(folder, summary, skills, selected)
    study = dict(
        recipes=recipes, skills=skills, matrix=matrix, shares=shares, test=test
    )
    return study, [min(i * interval, steps) for i in range(len(recipes[0]["curve"]))]


def export(folder, out):
    study, steps = extract(folder)
    out.mkdir(parents=True, exist_ok=True)
    js = json.dumps(study, ensure_ascii=False, allow_nan=False, indent=2)
    (out / "study.js").write_text("window.STUDY = " + js + ";\n", encoding="utf-8")
    with (out / "recipes.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        fields = ["validation_loss", "ess", "mean", "std", "wins"]
        writer.writerow(
            ["recipe", *fields, "test_loss", *(f"validation_step_{s}" for s in steps)]
        )
        for recipe in study["recipes"]:
            name = recipe["id"]
            writer.writerow(
                [
                    name,
                    *(recipe[k] for k in fields),
                    study["test"].get(name),
                    *recipe["curve"],
                ]
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument(
        "--out", type=Path, default=Path(__file__).resolve().parents[1] / "docs"
    )
    args = parser.parse_args()
    export(args.run, args.out)

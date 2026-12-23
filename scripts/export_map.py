"""Rebuild the public motion plot from one checked analysis run.

python -m scripts.export_map path/to/analysis/runs/RUN --check

Only quantized projections, controlled categories and scalar diagnostics are
published. No paths, instructions, recording IDs or source trajectories leave
this exporter. Point numbers are local to the figure.
"""

import argparse
import json
import re
from pathlib import Path

from scripts.export_study import SKILLS, check, number, rows

TARGET = Path(__file__).resolve().parents[1] / "docs" / "map-data.js"
SPLITS = ("train", "validation", "test")


def export(folder):
    summary = json.loads((folder / "summary.json").read_bytes())

    def indexed(name):
        result = {}
        for row in rows(folder, summary, name + ".jsonl"):
            check(row["id"] not in result, "Duplicate episode")
            result[row["id"]] = row
        return result

    tracks, tags, scores = map(indexed, ("trajectories", "tags", "scores"))
    check(tracks.keys() == scores.keys() <= tags.keys(), "Incomplete join")
    output = []
    for key, track in tracks.items():
        label, score = tags[key]["skill"], scores[key]
        check(label in SKILLS, "Unknown skill")
        check(re.fullmatch(r"C\d{2}", track["cluster"]), "Unknown cluster")
        split = SPLITS.index(score["split"])
        weight = score["pair_weights"]["combined"]
        cosine = score["cosine"]
        if split:
            check(cosine is None and weight == 0, "Selection data on a holdout")
        else:
            cosine = round(number(cosine, -1, 1), 4)
        output.append(
            [round(number(track[axis], -100, 100), 4) for axis in ("x", "y")]
            + [
                int(track["cluster"][1:]),
                split,
                label,
                round(number(track["duration_s"]), 2),
                round(number(track["path_m"]), 2),
                cosine,
                round(number(weight, 0, 1) * 1e6, 3),
            ]
        )
    meta = summary["trajectory"]["meta"]
    check(meta["count"] == len(output), "Wrong point count")
    check(meta["fit_count"] == sum(p[3] == 0 for p in output), "Wrong fit count")
    explained = [round(number(x, 0, 1) * 100, 2) for x in meta["explained_ratio"]]
    data = {"variance": explained, "points": output}
    return (
        "window.MOTION_MAP="
        + json.dumps(data, ensure_ascii=False, separators=(",", ":"))
        + ";\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    content = export(args.run)
    if args.check:
        check(
            content == TARGET.read_text(encoding="utf-8"), "Projection snapshot differs"
        )
    else:
        TARGET.write_text(content, encoding="utf-8")

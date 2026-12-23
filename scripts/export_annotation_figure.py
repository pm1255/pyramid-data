"""Recheck the two annotation strips against the recorded automatic decisions.

    python -m scripts.export_annotation_figure ANNOTATION_RUN --check

Only numeric frame references and box geometry enter the figure. Goal and mask
files are exact byte copies. Inspect the proposed media before sharing a new run.
"""

import argparse
import json
from pathlib import Path

from scripts.export_cases import checked_json, digest
from scripts.export_study import check, rows

DOCS = Path(__file__).resolve().parents[1] / "docs"
MEDIA = DOCS / "media/annotation"
CASES = (("hifi", 184, 264, 275, 275), ("ego", 121, 195, 236, 0))


def extract(run):
    summary = json.loads((run / "summary.json").read_bytes())
    accepted = {r["id"]: r for r in rows(run, summary, "accepted.jsonl")}
    goals = list(rows(run, summary, "goals.jsonl"))
    check(not list(rows(run, summary, "contacts.jsonl")), "Unexpected contact labels")
    result = []
    for (name, first, review, end, frame), goal in zip(CASES, goals, strict=True):
        row = accepted[goal["episode_id"]]
        folder = run / row["path"]
        check(folder.resolve().is_relative_to(run.resolve()), "Unexpected unit path")
        hashes = checked_json(folder / "checksums.json", row["checksums"])
        rec = checked_json(folder / "record.json", hashes["record.json"])
        (task,) = [s for s in rec["subtasks"] if s["publish"]]
        ((camera, image),) = goal["images"].items()
        check(
            first == task["start"]
            and end == goal["frame"] == task["end"]
            and goal["publish"]
            and goal["subtask_id"] == task["id"]
            and task["outcome"] == "succeeded"
            and rec["data_sha256"] == goal["data_sha256"]
            and rec["episode_id"] == goal["episode_id"],
            "Subtask and goal evidence differ",
        )
        queries = []
        for stage, size in [
            ("subtask", "4B"),
            ("verify_goal", "8B"),
            ("review_goal", "8B"),
        ]:
            (call,) = [
                c
                for c in rec["inference"]
                if c["stage"] == stage
                and c["frames"][0] == first
                and c["frames"][-1] == end
            ]
            check(call["model"] == f"Qwen3-VL-{size}-Instruct", "Judge changed")
            queries.append(call["frames"])
        check(review in queries[2], "Preview was not a recheck frame")
        tracker = rec["tracking"][camera]
        (track,) = tracker["tracks"]
        obs = {o["frame"]: o for o in track["observations"]}
        item = obs[frame]
        mask = f"objects/{camera}/" + item["mask"]
        check(
            tracker["backend"] == "opencv"
            and not track["verified"]
            and (end in obs) == (frame == end),
            "Unexpected track",
        )
        for source, target in [(image, "goal.jpg"), (mask, "mask.png")]:
            check(
                digest(folder / source)
                == hashes[source]
                == digest(MEDIA / f"{name}-{target}"),
                "Published file differs from recorded image",
            )
        result.append(
            dict(
                name=name,
                queries=queries,
                review=review,
                tasks=[s["end"] for s in rec["subtasks"]],
                motion=[m["end"] for m in rec["motions"]],
                closures=[
                    c["frame"]
                    for c in rec["contacts"]
                    if c["type"] == "closure_candidate"
                ],
                frame=frame,
                box=item["box"],
                area=item["area"],
                missing=rec["frames"] - len(obs),
            )
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotation_run", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = extract(args.annotation_run)
    if args.check:
        code = (DOCS / "annotation-figure.js").read_text()
        check(
            json.loads(code.split("const records = ", 1)[1].split(";", 1)[0]) == data,
            "Published annotation records changed",
        )
    else:
        print(json.dumps(data))

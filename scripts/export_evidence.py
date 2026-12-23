"""Build the two audited timeline examples for the paper page.

Run from the checkout with python -m scripts.export_evidence ANNOTATION_RUN
MERGED_DIR --out docs. The site has hand-written bilingual captions for exactly
these two published subtask spans. Fail closed on different evidence. Never
serialize input strings, file names, raw poses, images or session identifiers.
"""

import argparse
import hashlib
import json
from pathlib import Path

from pyramid.analysis_tags import window_tags
from scripts.export_study import check, number, rows

# The order here matches the two case tabs on the page.
CASES = (
    ("umi", 453, 25, (184, 275), [(184, 200)], 30, 5),
    ("ego", 353, 30, (121, 236), [(133, 152), (152, 174)], 0, 3),
)
LABELS = {
    "coordination": ["右侧为主", "双侧活动"],
    "motion": ["双侧不同运动", "平移", "平移与转动"],
    "gripper": ["闭合", "稳定"],
    "direction": ["-Z", "-X", "+Z"],
}


def interval(record):
    a, b = record["start"], record["end"]
    check(type(a) is int and type(b) is int and 0 <= a < b, "Invalid span")
    return a, b


def evidence(span, record):
    frames = record["evidence_frames"]
    check(
        record["status"] == "verified"
        and frames
        and all(type(f) is int and span[0] <= f <= span[1] for f in frames)
        and frames == sorted(set(frames)),
        "Invalid evidence frames",
    )
    return [*span, frames]


def measure(window):
    hands = window["measurement"]["hands"]
    check(window["measurement"]["valid"] is True, "Unverified measurement")
    distances = [
        round(number(hands[s]["distance_m"], 0, 5) * 100, 2) for s in ("left", "right")
    ]
    tags = window_tags(window)
    # Restrict the display vocabulary to these six reviewed measurements.
    check(all(tags[k] in vocab for k, vocab in LABELS.items()), "Unexpected labels")
    return [*interval(window), *distances, {k: tags[k] for k in LABELS}]


def extract(ann, merged):
    summary = json.loads((ann / "summary.json").read_bytes())
    manifest = (merged / "manifest.jsonl").read_bytes()
    check(
        hashlib.sha256(manifest).hexdigest() == summary["manifest_sha256"],
        "Wrong source manifest",
    )
    index = {x["id"]: x for x in map(json.loads, manifest.splitlines())}
    tasks = list(rows(ann, summary, "subtasks.jsonl"))
    motions = list(rows(ann, summary, "motion_cot.jsonl"))
    check(len(tasks) == 2 and len(motions) == 3, "Captions require the study run")
    keys = {t["episode_id"] for t in tasks}
    counts = {
        r["id"]: r["counts"]
        for r in rows(ann, summary, "accepted.jsonl")
        if r["id"] in keys
    }
    windows = [
        w for w in rows(ann, summary, "measurements.jsonl") if w["episode_id"] in keys
    ]
    result = []
    for kind, n, fps, span, expected, total, candidates in CASES:
        found = [t for t in tasks if index[t["episode_id"]]["kind"] == kind]
        check(len(found) == 1, "Missing or ambiguous example")
        t = found[0]
        key = t["episode_id"]
        raw = index[key]
        check(
            raw["status"] == "pass"
            and raw["n"] == n
            and raw["fps"] == fps
            and t["publish"] is True
            and interval(t) == span
            and t["outcome"] == "succeeded"
            and counts[key]["subtask_candidates"] == candidates,
            "Unexpected source or subtask",
        )
        children = [m for m in motions if m["episode_id"] == key]
        readings = [w for w in windows if w["episode_id"] == key]
        check(
            len(readings) == total
            and [interval(x) for x in children] == expected
            and all(
                m["subtask_id"] == t["id"] and m.get("publish_semantic", True) is True
                for m in children
            )
            and all(m["data_sha256"] == t["data_sha256"] for m in children + readings),
            "Mismatched measurement or motion evidence",
        )
        visible = [measure(w) for w in readings if span[0] <= w["start"] < span[1]]
        case = dict(
            frames=n,
            fps=fps,
            candidates=candidates,
            goal=evidence(span, t),
            motions=[evidence(interval(m), m["semantic"]) for m in children],
            measured=total,
            windows=visible,
        )
        if kind == "umi":
            check(
                [x[:2] for x in visible]
                == [
                    [184, 200],
                    [200, 213],
                    [213, 228],
                    [228, 247],
                    [247, 264],
                    [264, 275],
                ],
                "Unexpected measurement spans",
            )
            unit = (merged / raw["path"]).resolve()
            check(unit.is_relative_to(merged.resolve().parents[1]), "Invalid unit path")
            source = (unit / "meta/source.json").read_bytes()
            hashes = json.loads((unit / "checksums.json").read_bytes())
            check(
                hashlib.sha256(source).hexdigest() == hashes["meta/source.json"]
                and hashes["data/chunk-000/file-000.parquet"] == t["data_sha256"],
                "Mismatched frame metadata",
            )
            frame = json.loads(source)["metadata"]["frame"]
            check(
                frame["scope"] == "episode_right_anchor" and frame["anchor_index"] == 0,
                "Unregistered reference frame",
            )
            case["roundtrip"] = [
                float(format(number(frame[k], 0, 0.001), ".3g"))
                for k in ("position_roundtrip_m", "rotation_roundtrip_deg")
            ]
        result.append(case)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotation_run", type=Path)
    parser.add_argument("merged_dir", type=Path)
    parser.add_argument("--out", type=Path, default=Path("docs"))
    args = parser.parse_args()
    public = extract(args.annotation_run, args.merged_dir)
    args.out.mkdir(exist_ok=True, parents=True)
    (args.out / "evidence-data.js").write_text(
        "window.EXAMPLES = "
        + json.dumps(public, ensure_ascii=False, allow_nan=False)
        + ";\n",
        encoding="utf-8",
    )

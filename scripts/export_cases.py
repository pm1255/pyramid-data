"""Trace the four short web excerpts to the audited study without exporting model text."""

import argparse
import hashlib
import json
from pathlib import Path

from scripts.export_study import check, rows
from scripts.export_trace import _case
from scripts.fetch_ego import CLIPS

MEDIA = Path(__file__).resolve().parents[1] / "docs/media/cases"
STUDY = "d62f17da2c8c22d312fc5c31c0de6606f5e727b41fb7edd8320fc949102246d7"
# Source episode, first frame, exclusive stop, poster in original episode frames.
EXCERPTS = {
    "towel": (200, 210, 437, 351),
    "box": (400, 93, 273, 192),
    "drawer": (600, 93, 464, 235),
    "microwave": (1096, 0, 213, 90),
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked_json(path, expected):
    data = path.read_bytes()
    check(hashlib.sha256(data).hexdigest() == expected, "Evidence checksum mismatch")
    return json.loads(data)


def extract(workspace, analysis):
    study = checked_json(analysis / "summary.json", STUDY)
    identity = study["identity"]
    ann = workspace / "annotations/runs" / identity["token"]
    summary = checked_json(ann / "summary.json", identity["summary_sha256"])
    manifest = workspace / summary["manifest"]
    check(digest(manifest) == summary["manifest_sha256"], "Source manifest mismatch")
    source = {r["id"]: r for r in map(json.loads, manifest.read_bytes().splitlines())}
    accepted = {r["id"]: r for r in rows(ann, summary, "accepted.jsonl")}
    held = {r["id"]: r for r in rows(ann, summary, "quarantine.jsonl")}

    def index(name, key="id"):
        return {r[key]: r for r in rows(analysis, study, name + ".jsonl")}

    tags, train = index("tags"), index("train", "episode_id")
    trajectories, scores = index("trajectories"), index("scores")
    result = {}
    for name, (episode, start, stop, poster) in EXCERPTS.items():
        ego = name == "microwave"
        key = (
            f"ego/egotouch/ep{episode:06}"
            if ego
            else f"umi/HiFi-UMI-2K/native-0000-{episode:06}"
        )
        row = (held if ego else accepted)[key]
        unit = ann / "units" / key
        hashes = checked_json(unit / "checksums.json", row["checksums"])
        record = checked_json(unit / "record.json", hashes["record.json"])
        counts = row["counts"]
        rejected = record["subtasks"]
        check(
            record["episode_id"] == key
            and source[key]["status"] == record["source_status"] == "pass"
            and source[key]["n"] == record["frames"] >= stop > poster >= start >= 0
            and source[key]["fps"] == record["fps"]
            and counts == record["counts"]
            and len(rejected) == counts["subtask_candidates"]
            and all(x["status"] == "rejected" and not x["publish"] for x in rejected)
            and counts["subtasks"] == counts["semantic"] == 0
            and tags[key]["published"] == (not ego),
            "Case or publication decision changed",
        )
        case = dict(
            episode=episode,
            frames=record["frames"],
            fps=int(record["fps"]),
            start=start,
            stop=stop,
            poster=poster,
            grade=row["grade"],
            candidates=len(rejected),
            rejected=[[x["start"], x["end"]] for x in rejected],
            **{
                k: counts[k] for k in ("subtasks", "semantic", "measurements", "tracks")
            },
            cluster=None,
            cosine=None,
            pair_ppm=None,
            video_sha256=digest(MEDIA / f"{name}.mp4"),
            poster_sha256=digest(MEDIA / f"{name}.jpg"),
        )
        if ego:
            check(
                key not in train and counts["measurements"] == 0,
                "Unexpected training data",
            )
            case["source_sha256"] = CLIPS[episode][2]
        else:
            sidecar = checked_json(unit / "evidence.json", hashes["evidence.json"])
            case["source_sha256"] = sidecar["cameras"]["main"]["sha256"]
            stats = _case(
                train[key],
                tags[key],
                trajectories[key],
                scores[key],
                study["proxy"]["splits"]["train"]["pairs"],
            )
            check(
                train[key]["data_sha256"]
                == record["data_sha256"]
                == sidecar["data_sha256"]
                and stats["windows"] == counts["measurements"],
                "Trajectory or measurement mismatch",
            )
            case.update(
                cluster=stats["cluster"],
                cosine=stats["cosine"],
                pair_ppm=stats["ppm"],
                coordination=tags[key]["coordination"],
                active_windows=stats["modes"][1],
                direction=tags[key]["direction"],
            )
        result[name] = case
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("analysis", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = extract(args.workspace, args.analysis)
    if args.check:
        check(
            data == json.loads((MEDIA / "cases.json").read_bytes()),
            "Published cases changed",
        )
    else:
        print(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False))

"""Publish one audited episode, with exact goals, masks and field-level decisions.

    python -m scripts.export_ego_episode /path/to/workspace --check

Only pinned inputs are allowed. No run directory, private configuration,
endpoint, execution log or unreviewed model response is copied wholesale.
"""

import argparse
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile, ZipInfo

from scripts.export_cases import STUDY, checked_json, digest
from scripts.export_study import check, rows
from scripts.fetch_ego import CLIPS
from pyramid.annotation.ontology import episode_ontology

ROOT = Path(__file__).resolve().parents[1]
MEDIA = ROOT / "docs/media/ego-905"
SAMPLES = MEDIA.parent / "samples"
EPISODE = "ego/egotouch/ep000905"
ANALYSIS = "1b9e85135e4e428a"
ANNOTATIONS = "02bc7049e21f75733bef4c13225372dae947541324c6ef38a2428d5d75ff8092"
WEB_VIDEO = "f209b66bd2e6ec977582d19db62ae47fe7e96e3e06908afafead3d70dbfb27ee"
STREAMS = (
    "subtasks",
    "motion_cot",
    "goals",
    "measurements",
    "contacts",
    "spatial_candidates",
)


def encode(data, indent=None):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, indent=indent).encode()


def verified(path, expected):
    data = path.read_bytes()
    check(hashlib.sha256(data).hexdigest() == expected, f"Changed input: {path.name}")
    return data


def bundle(exports):
    """Build an archive with stable filenames and timestamps, independent of platform."""
    files = {name: data for name, data in exports.items() if name != "data.js"}
    files["README.md"] = (MEDIA / "README.md").read_bytes()
    files["ego.mp4"] = verified(SAMPLES / "ego.mp4", WEB_VIDEO)
    files["LICENSE-EGOTOUCH.txt"] = (SAMPLES / "LICENSE-EGOTOUCH.txt").read_bytes()
    files["LICENSE-PYRAMID.txt"] = (ROOT / "LICENSE").read_bytes()
    files["SHA256SUMS"] = "".join(
        f"{hashlib.sha256(data).hexdigest()}  {name}\n"
        for name, data in sorted(files.items())
    ).encode()
    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as archive:
        for name, data in sorted(files.items()):
            entry = ZipInfo(name)
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, data)
    return buffer.getvalue()


def extract(workspace):
    workspace = workspace.resolve()
    analysis = workspace / "analysis/runs" / ANALYSIS
    study = checked_json(analysis / "summary.json", STUDY)
    identity = study["identity"]
    run = workspace / "annotations/runs" / identity["token"]
    summary = checked_json(run / "summary.json", identity["summary_sha256"])
    (accepted,) = (
        r for r in rows(run, summary, "accepted.jsonl") if r["id"] == EPISODE
    )
    (tags,) = (r for r in rows(analysis, study, "tags.jsonl") if r["id"] == EPISODE)
    check(accepted["checksums"] == ANNOTATIONS, "Unreviewed episode")
    folder = run / "units" / EPISODE
    source = workspace / accepted["unit"]
    exports = {"checksums.json": verified(folder / "checksums.json", ANNOTATIONS)}
    hashes = json.loads(exports["checksums.json"])
    for name, expected in hashes.items():
        path = folder / name
        check(
            path.resolve().is_relative_to(folder.resolve()), "Unexpected artifact path"
        )
        exports[name] = verified(path, expected)
    record = json.loads(exports["record.json"])
    check(
        record["episode_id"] == EPISODE and record["counts"] == accepted["counts"],
        "Annotation identity or counts changed",
    )
    metadata = checked_json(source / "checksums.json", record["source_checksums"])
    video = "videos/observation.images.cam_aux_0/chunk-000/file-000.mp4"
    check(
        (record["task"], record["frames"], metadata[video]) == CLIPS[905]
        and digest(source / video) == metadata[video],
        "Video source mismatch",
    )
    exports["quality.json"] = verified(
        source / "quality.json", record["quality_sha256"]
    )
    quality = json.loads(exports["quality.json"])
    check(
        quality["id"] == EPISODE and quality["status"] == record["source_status"],
        "QA mismatch",
    )
    streams = {}
    for key in STREAMS:
        selection = []
        for row in rows(run, summary, key + ".jsonl"):
            if row["episode_id"] == EPISODE:
                check(row["path"] == accepted["path"], "Unexpected record path")
                selection.append(dict(row, path="."))
        streams[key] = selection
    exports["publication.json"] = encode(streams, 2) + b"\n"
    exports["tags.json"] = encode(tags, 2) + b"\n"
    ontology = episode_ontology(record)
    exports["ontology.json"] = encode(ontology, 2) + b"\n"
    exports["data.js"] = (
        b"window.EGO905="
        + encode(dict(record=record, tags=tags, quality=quality, ontology=ontology))
        + b";\n"
    )
    exports["package.zip"] = bundle(exports)
    return exports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    files = extract(args.workspace)
    for name, data in files.items():
        dest = MEDIA / name
        check(dest.resolve() == dest, "Indirect destination")
        if args.check:
            check(dest.read_bytes() == data, f"Published file changed: {name}")
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
    print(
        f"{EPISODE} · {len(files)} files · {len(files['package.zip']):,} archive bytes"
    )


if __name__ == "__main__":
    main()

"""Rebuild the public HiFi A alignment figure from the checked study.

    python -m scripts.export_alignment workspace/merged/RUN --check

Only 31 published window endpoints, in millimetres, are used for the plot.
Source coordinates are reconstructed with the saved inverse, before rounding.
The CC BY 4.0 attribution and source revision are in docs/media/samples.
"""

import argparse
import json
from pathlib import Path

from pyramid.checks import check as inspect
from pyramid.frames import to_source
from pyramid.umi import STATE
from scripts.export_study import check

DEST = Path(__file__).resolve().parents[1] / "docs" / "alignment-data.js"
EPISODE = "umi/HiFi-UMI-2K/native-0000-000000"
DATA = "7ee1facdb38677edff3ea60c28d2d8bafc3ec5195f47273ebc401e15eb837aac"


def extract(folder):
    folder = folder.resolve()
    workspace = folder.parents[1]
    manifest = (folder / "manifest.jsonl").read_text().splitlines()
    (entry,) = (v for v in map(json.loads, manifest) if v["id"] == EPISODE)
    check(entry["license"] == "CC-BY-4.0" and entry["n"] == 453, "Expected HiFi A")
    base = (folder / entry["path"]).resolve()
    check(base.is_relative_to(workspace), "Unexpected data path")
    ep, report = inspect(base, persist=False)
    check(report["status"] == "pass" and report["id"] == EPISODE, "Invalid source")
    token = json.loads((workspace / "annotations/current.json").read_bytes())["token"]
    ann = (workspace / "annotations/runs" / token).resolve()
    check(ann.parent == workspace / "annotations/runs", "Unexpected annotation path")
    record = json.loads((ann / "units" / EPISODE / "record.json").read_bytes())
    check(
        record["data_sha256"] == DATA and record["episode_id"] == EPISODE, "Wrong take"
    )
    segments = [m for m in record["motions"] if m["publish_measurement"]]
    ids = [m["start"] for m in segments] + [segments[-1]["end"]]
    check(ids[0] == 0 and ids[-1] == 452 and len(ids) == 31, "Unexpected window count")
    check([m["end"] for m in segments] == ids[1:], "Noncontiguous measurements")
    frame = ep.meta["frame"]
    check(frame["anchor_index"] == 0, "Expected right-hand anchor at F0")
    aligned = ep.signals[STATE][ids]
    source = to_source(aligned, frame)

    def mm(poses):
        return (
            (poses.reshape(len(ids), 2, 7)[:, :, :3].astype(float) * 1000)
            .round(2)
            .tolist()
        )

    result = {"frames": ids, "source": mm(source), "aligned": mm(aligned)}
    return (
        "window.ALIGNMENT="
        + json.dumps(result, separators=(",", ":"), allow_nan=False)
        + ";\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("merged", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    js = extract(args.merged)
    if args.check:
        check(js == DEST.read_text(encoding="utf-8"), "Alignment snapshot changed")
    else:
        DEST.write_text(js, encoding="utf-8")

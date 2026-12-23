"""Recompute the discrete labels from saved evidence, without inference or training.

    python -m scripts.verify_tags demo-output
    python -m scripts.verify_tags workspace --run RUN_ID

Compare both episode and window records, including missing values and the
reference frame. No input records or file names are printed.
"""

import argparse
import json
import re
from pathlib import Path

from pyramid.analysis import read_published
from pyramid.analysis_tags import TAG_VERSION, window_tags
from scripts.export_study import check, rows


def compare(expected, recorded, kind):
    count = 0
    for count, (actual, saved) in enumerate(zip(expected, recorded, strict=True), 1):
        check(actual == saved, f"Different {kind} labels at row {count}")
    return count


def verify(root, run=None):
    root = Path(root).resolve()
    runs = root / "analysis/runs"
    if run is None:
        names = [p.parent.name for p in runs.glob("*/summary.json")]
        check(len(names) == 1, "Specify one analysis run with --run RUN_ID")
        run = names[0]
    check(re.fullmatch(r"[a-f0-9]{16}", run), "Invalid run ID")
    folder = runs / run
    summary = json.loads((folder / "summary.json").read_bytes())
    check(
        summary["run"] == run and summary["tag_version"] == TAG_VERSION,
        "Run or tag version mismatch",
    )
    # This also supports older runs after the active batch pointer has moved.
    marker = dict(
        token=summary["identity"]["token"],
        batch=summary["batch"],
        summary_sha256=summary["identity"]["summary_sha256"],
    )
    source, episodes, windows = read_published(root, marker)
    check(
        summary["measurements_sha256"] == source["files"]["measurements.jsonl"],
        "Measurement checksum mismatch",
    )
    records = (
        dict(id=r["id"], published=r["published"], grade=r["grade"], **r["tags"])
        for r in episodes
    )
    measurements = (
        {**window_tags(w), **{k: w[k] for k in ("episode_id", "id", "start", "end")}}
        for seq in windows.values()
        for w in seq
    )
    n = compare(records, rows(folder, summary, "tags.jsonl"), "episode")
    m = compare(measurements, rows(folder, summary, "windows.jsonl"), "window")
    check(
        n == summary["totals"]["all"] and m == summary["totals"]["measurements"],
        "Unexpected label counts",
    )
    return n, m


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--run")
    args = parser.parse_args()
    episodes, windows = verify(args.output, args.run)
    print(f"{TAG_VERSION} matched {episodes:,} episodes and {windows:,} windows.")

"""Reproduce the study's numeric source table and six QA examples.

    python -m scripts.export_corpus workspace/merged/RUN --check

Without --check the script prints a JSON snapshot for review. The static page
also contains hand-written explanations specific to that study. Never copy
local manifests, check descriptions or raw readings into the public page.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import av
import numpy as np

from pyramid.checks import check as inspect
from pyramid.umi import GRIP, STATE, TARGET, _mask
from scripts.export_study import check


SOURCES = {
    "HiFi-UMI-2K": "hifi",
    "Hy-UMI": "hy",
    "FastUMI-100K": "fast",
    "egotouch": "ego",
    "aloha_sim_transfer_cube_human": "sim",
    "real_so101_record_v1": "robot",
}


def bins(values, *, count=False):
    """Split at floor(i * length / 20). Never export single-frame traces."""
    values = np.asarray(values)
    check(
        values.ndim == 1 and len(values) >= 200 and np.isfinite(values).all(),
        "Expected a full-length diagnostic",
    )
    cuts = np.arange(1, 20) * len(values) // 20
    return [
        int(np.count_nonzero(block)) if count else round(float(block.max()), 3)
        for block in np.split(values, cuts)
    ]


def diagnostic(ep):
    x = ep.signals
    if ep.kind == "umi":
        valid = _mask(x, STATE)
        check(valid.all(), "Selected example must have complete state coverage")
        p = x[STATE].reshape(len(valid), -1, 7)[:, :, :3]
        distances = np.linalg.norm(np.diff(p, axis=0), axis=2)
        return bins(distances.max(axis=1) / np.diff(ep.timestamps))
    if ep.kind == "ego":
        check(len(ep.videos) == 1, "Expected one camera")
        with av.open(str(next(iter(ep.videos.values())))) as container:
            pts = np.array([float(f.time) for f in container.decode(video=0)])
        return bins(abs((pts - pts[0]) - ep.timestamps) * 1e6)
    if ep.kind == "sim":
        lo, hi = sorted(ep.meta["gripper"]["range"])
        g = np.column_stack((x[GRIP], x[TARGET]))
        return bins(np.any((g < lo - 1e-5) | (g > hi + 1e-5), axis=1), count=True)
    check(ep.kind == "robot", "Unknown source type")
    delta = np.diff(x["action.joint_position"], axis=0)
    return bins(abs(delta).max(axis=1) < 1e-7, count=True)


def extract(folder):
    """Study-specific manifest order selects the first example of each source."""
    summary = json.loads((folder / "summary.json").read_bytes())
    groups = {key: [] for key in SOURCES}
    seen = set()
    for line in (folder / "manifest.jsonl").read_bytes().splitlines():
        row = json.loads(line)
        check(row["id"] not in seen, "Duplicate episode")
        seen.add(row["id"])
        check(row["status"] in ("pass", "review", "fail"), "Unexpected QA status")
        check(type(row["n"]) is int and row["n"] > 0, "Invalid frame count")
        groups[row["dataset"]].append(row)
    check(len(seen) == summary["total"], "Inconsistent episode count")
    result = {}
    for source, episodes in groups.items():
        check(len(episodes) == summary["datasets"][source] > 0, "Incomplete source")
        totals = Counter(row["status"] for row in episodes)
        first = episodes[0]
        root = (folder / first["path"]).resolve()
        check(root.is_relative_to(folder.resolve().parent.parent), "Unexpected path")
        ep, report = inspect(root, persist=False)
        check(
            ep.dataset == source
            and report["id"] == first["id"]
            and report["status"] == first["status"]
            and len(ep.timestamps) == first["n"]
            and ep.fps == first["fps"],
            "Example does not match its manifest",
        )
        result[SOURCES[source]] = {
            "frames": sum(row["n"] for row in episodes),
            "passed": totals["pass"],
            "review": totals["review"],
            "failed": totals["fail"],
            "n": first["n"],
            "hz": float(ep.fps),
            "bins": diagnostic(ep),
        }
    check(sum(r["frames"] for r in result.values()) == summary["frames"], "Frame total")
    for key, status in (("passed", "pass"), ("review", "review"), ("failed", "fail")):
        check(
            sum(r[key] for r in result.values()) == summary["statuses"].get(status, 0),
            "QA total",
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = extract(args.folder)
    if args.check:
        page = Path(__file__).resolve().parents[1] / "docs" / "corpus.js"
        js = page.read_text(encoding="utf-8")
        payload = js.split("const snapshot = ", 1)[1].split(";", 1)[0]
        check(json.loads(payload) == data, "Public QA snapshot mismatch")
    else:
        print(json.dumps(data, allow_nan=False))

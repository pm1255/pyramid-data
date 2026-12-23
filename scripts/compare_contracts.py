"""Compare saved per-unit decisions to the built-in inspector, without modifying a run."""

import argparse
import json
from collections import Counter
from pathlib import Path

from pyramid.contract import GROUPS, inspect_contract
from pyramid.storage import verify_checksums


def compare(folder, workspace):
    folder = Path(folder).resolve()
    workspace = Path(workspace).resolve()
    if not folder.is_relative_to(workspace):
        raise ValueError("Batch outside workspace")
    totals = Counter()
    outcomes = Counter()
    seen = set()
    for line in (folder / "manifest.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        unit = (folder / row["path"]).resolve()
        if not unit.is_relative_to(workspace) or unit in seen:
            raise ValueError("Unexpected or duplicate unit")
        seen.add(unit)
        verify_checksums(unit)
        source = json.loads((unit / "meta/source.json").read_bytes())
        if (
            source["kind"] != row["kind"]
            or "/".join(source[k] for k in ("kind", "dataset", "key")) != row["id"]
        ):
            raise ValueError("Unit identity mismatch")
        if row["kind"] == "ego":
            totals["video_only"] += 1
            continue
        baseline = unit / "external-contract.json"
        if not baseline.exists():
            baseline = unit / "contract.json"
        saved = json.loads(baseline.read_bytes())
        if saved.get("engine", "").startswith("pyramid-v3-unit/"):
            raise ValueError(
                "Expected an external or historical baseline, got a built-in report"
            )
        if set(saved["checked_groups"]) != set(GROUPS):
            raise ValueError("Incompatible group set")
        current = inspect_contract(unit)
        totals["checked"] += 1

        def status(x):
            return "fail" if x["n_fail"] else "review" if x["n_warn"] else "pass"

        outcomes[f"{status(saved)} -> {status(current)}"] += 1
        if status(saved) != status(current):
            totals["different"] += 1
            print(row["id"], current["findings"])
    if not totals["checked"]:
        raise ValueError("No motion records")
    return {
        "checked": totals["checked"],
        "video_only": totals["video_only"],
        "different": totals["different"],
        "outcomes": dict(outcomes),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("--workspace", type=Path, required=True)
    args = parser.parse_args()
    report = compare(args.batch, args.workspace)
    print(json.dumps(report, indent=2))
    return int(report["different"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())

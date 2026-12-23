"""Compare saved per-unit decisions to the built-in inspector, without modifying a run."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from pyramid.checks import check
from pyramid.contract import GROUPS, inspect_contract
from pyramid.storage import verify_checksums


def compare(folder, workspace, *, full=False):
    folder = Path(folder).resolve()
    workspace = Path(workspace).resolve()
    if not folder.is_relative_to(workspace):
        raise ValueError("Batch outside workspace")
    totals = Counter()
    outcomes = Counter()
    seen = set()
    source_outcomes = Counter()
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
        if full:
            _, report = check(unit, persist=False)
            original = row["status"]
            if original not in ("pass", "review", "fail") or report["id"] != row["id"]:
                raise ValueError("Unknown source decision or mismatched ID")
            source_outcomes[f"{original} -> {report['status']}"] += 1
            if original != report["status"]:
                totals["source_changes"] += 1
                print(row["id"], original, report["status"], file=sys.stderr)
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
            print(row["id"], current["findings"], file=sys.stderr)
    if not totals["checked"]:
        raise ValueError("No motion records")
    result = {
        "checked": totals["checked"],
        "video_only": totals["video_only"],
        "different": totals["different"],
        "outcomes": dict(outcomes),
    }
    if full:
        result["source_checks"] = dict(
            checked=sum(source_outcomes.values()),
            different=totals["source_changes"],
            outcomes=dict(source_outcomes),
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument(
        "--full",
        action="store_true",
        help="Also recheck the full source decision for each row, including video-only units.",
    )
    args = parser.parse_args()
    report = compare(args.batch, args.workspace, full=args.full)
    print(json.dumps(report, indent=2))
    return int(
        report["different"] > 0
        or report.get("source_checks", {}).get("different", 0) > 0
    )


if __name__ == "__main__":
    raise SystemExit(main())

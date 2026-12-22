"""Export episode-level label counts for the public project page.

    python scripts/export_tags.py path/to/analysis/runs/RUN --out docs

Only the version, controlled categories and aggregate counts are released.
The four instruction facets count each matching category once per episode.
The four measurement facets use their published episode summaries.
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pyramid.analysis_tags import TAG_VERSION, UNKNOWN, _FIELDS
from scripts.export_study import check, rows


INSTRUCTION = {
    name: frozenset(_FIELDS[name]) for name in ("skill", "object", "scene", "context")
}
MEASURED = {
    "motion": "平移与转动 平移 往返平移 转动 往返转动 关节运动 基本静止 仅夹爪 双侧不同运动".split(),
    "coordination": "双侧活动 左侧为主 右侧为主 双侧低活动 单臂活动 单臂低活动".split(),
    "direction": "+X -X +Y -Y +Z -Z 无显著净移".split(),
    "gripper": "有开有合 张开 闭合 读数双向变化 读数增加 读数减小 变化后回位 稳定".split(),
}
VOCABULARY = {**INSTRUCTION, **MEASURED}


def ranked(counts):
    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))


def extract(folder):
    summary = json.loads((folder / "summary.json").read_bytes())
    check(summary["tag_version"] == TAG_VERSION, "Unsupported tag version")
    primary = {name: Counter() for name in VOCABULARY}
    mentions = {name: Counter() for name in VOCABULARY}
    joint, skills, activity = Counter(), Counter(), Counter()
    seen = set()
    for episode in rows(folder, summary, "tags.jsonl"):
        key = episode["id"]
        check(isinstance(key, str) and key and key not in seen, "Invalid episode ID")
        seen.add(key)
        check(episode["version"] == TAG_VERSION, "Inconsistent tag version")
        for name, allowed in VOCABULARY.items():
            label = episode[name]
            if name in INSTRUCTION:
                values = episode[name + "s"]
                check(
                    isinstance(values, list)
                    and all(isinstance(v, str) and v in allowed for v in values),
                    "Unapproved instruction category",
                )
                check(
                    label == (values[0] if values else UNKNOWN),
                    "Inconsistent primary category",
                )
                mentions[name].update(set(values))
            elif label != UNKNOWN:
                check(
                    episode["published"] is True and label in allowed,
                    "Unpublished or unapproved measurement",
                )
            if label != UNKNOWN:
                primary[name][label] += 1

        skill, side = episode["skill"], episode["coordination"]
        if UNKNOWN not in (skill, side):
            skills[skill] += 1
            activity[side] += 1
            joint[skill, side] += 1

    check(len(seen) == summary["totals"]["all"], "Incomplete episode set")
    dimensions = {
        name: {
            "known": sum(counts.values()),
            "primary": ranked(counts),
            "all": ranked(mentions[name] if name in INSTRUCTION else counts),
        }
        for name, counts in primary.items()
    }
    labels = [name for name, _ in ranked(skills)]
    columns = [name for name, _ in ranked(activity)]
    return {
        "version": TAG_VERSION,
        "total": len(seen),
        "dimensions": dimensions,
        "cross": {
            "rows": labels,
            "columns": columns,
            "counts": [[joint[s, a] for a in columns] for s in labels],
        },
    }


def export(folder, out):
    stats = extract(folder)
    js = json.dumps(stats, ensure_ascii=False, allow_nan=False, indent=2)
    out.mkdir(parents=True, exist_ok=True)
    (out / "tags.js").write_text("window.TAG_STATS = " + js + ";\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument(
        "--out", type=Path, default=Path(__file__).resolve().parents[1] / "docs"
    )
    args = parser.parse_args()
    export(args.run, args.out)

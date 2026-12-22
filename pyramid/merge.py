"""Build a deduplicated index of the current mixed batch and the HiFi native part."""

import json
import os
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

from .pipeline import ORDER, render
from .storage import read_unit, save
from .umi import ACTION, GRIP, STATE, TARGET


def identity(row, meta):
    if row["dataset"] != "HiFi-UMI-2K":
        return row["id"]
    if "source_episode" in meta:
        part = meta["source"].split("HiFi-UMI-2K/")[1]
        idx = meta["source_episode"]
    else:
        part = meta["source_unit"].split("hifi_umi_2k/")[1].replace("__", "/")
        idx = meta["source_episode_index"]
    return f"HiFi-UMI-2K/{part}/{idx}"


def compare(first, second):
    a, b = read_unit(first), read_unit(second)

    def equal(x, y):
        return x.shape == y.shape and np.allclose(x, y, atol=1e-6, rtol=0)

    if a.task != b.task or a.fps != b.fps or not equal(a.timestamps, b.timestamps):
        raise ValueError("重复来源的任务或时轴冲突")
    for name in [STATE, ACTION, GRIP, TARGET, "valid.frame", "valid.state", "valid.action"]:
        x, y = a.signals[name], b.signals[name]
        if name in (STATE, ACTION):
            # q and -q represent identical physical rotations.
            x = x.reshape(-1, 7).copy()
            y = y.reshape(-1, 7)
            x[(x[:, 3:] * y[:, 3:]).sum(axis=1) < 0, 3:] *= -1
        if not equal(x, y):
            raise ValueError(f"同一来源的转换结果不一致 {name}")


def merge(root):
    root = Path(root).resolve()
    inputs = []
    audits = {}
    reports = {}
    for folder in [root / "hifi-part", root]:
        token = json.loads((folder / "current.json").read_bytes())["token"]
        if not re.fullmatch(r"\d{8}-\d{6}-[0-9a-f]{6}", token):
            raise ValueError("批次号无效")
        directory = folder / "runs" / token
        if not directory.resolve().is_relative_to(root):
            raise ValueError("无效的批次目录")
        info = json.loads((directory / "audit.json").read_bytes())
        if info["errors"]:
            raise ValueError("存在导入错误，请先检查该批次")
        audits[directory] = info
        reports[directory] = {x["id"]: x for x in info["rows"]}
        inputs.append(directory)
    target = root / "merged" / (inputs[1].name + "_" + inputs[0].name)
    unique = {}
    display = []
    duplicates = []
    for directory in inputs:
        for line in (directory / "manifest.jsonl").read_bytes().splitlines():
            row = json.loads(line)
            src = directory / row["path"]
            item = reports[directory][row["id"]]
            if row["status"] != item["status"] or row["path"] != "units/" + row["id"]:
                raise ValueError("清单与质检记录不匹配")
            if not src.resolve().is_relative_to(directory.resolve()):
                raise ValueError("无效路径")
            meta = json.loads((src / "meta/source.json").read_bytes())["metadata"]
            key = identity(row, meta)
            if key in unique:
                kept = unique[key]
                if kept["status"] != row["status"]:
                    raise ValueError("重复来源的质检结论冲突")
                compare(root / kept["batch"] / "units" / kept["id"], src)
                duplicates.append(
                    {
                        "source_episode": key,
                        "kept": kept["id"],
                        "other": row["id"],
                        "other_batch": str(directory.relative_to(root)),
                    }
                )
                continue
            row.update(batch=str(directory.relative_to(root)), source_id=key)
            for k in ("quality", "data", "path"):
                path = directory / row[k]
                if not path.exists() or not path.resolve().is_relative_to(src.resolve()):
                    raise ValueError(f"清单路径无效 {path}")
                row[k] = os.path.relpath(path, target)
            unique[key] = row
            display.append({**item, "path": row["path"]})
    rows = list(unique.values())
    stats = {
        "total": len(rows),
        "frames": sum(r["n"] for r in rows),
        "datasets": dict(Counter(r["dataset"] for r in rows)),
        "statuses": dict(Counter(r["status"] for r in rows)),
        "duplicates": duplicates,
    }
    target.mkdir(parents=True, exist_ok=True)
    for name, group in [
        ("manifest", rows),
        ("accepted", [x for x in rows if x["status"] == "pass"]),
        ("quarantine", [x for x in rows if x["status"] != "pass"]),
    ]:
        (target / (name + ".jsonl")).write_text(
            "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in group)
        )
    save(target / "summary.json", stats)
    display.sort(key=lambda r: (ORDER.index(r["kind"]), r["dataset"], r["key"]))
    merged = dict(
        token=target.name,
        rows=display,
        errors=[],
        time=datetime.now().astimezone().isoformat(timespec="seconds"),
        version="0.1.0",
        contract=all(a["contract"] for a in audits.values()),
        related="../../index.html",
        snapshot=True,
        merged=True,
    )
    save(target / "audit.json", merged)
    render(merged, target)
    render(audits[inputs[1]], root)
    return target, stats

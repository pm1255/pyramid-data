"""Batch conversion, disk round-trip QA, publication of a versioned selection."""

from __future__ import annotations

import importlib
import json
import shutil
import subprocess
import sys
import uuid
from datetime import datetime
from pathlib import Path

import numpy as np

from .checks import check
from .frames import canonical
from .storage import DATA, save, slug, write_unit

PROJECT = Path(__file__).resolve().parents[1]
TYPES = ("robot", "umi", "hifi", "sim", "ego")
ORDER = ["robot", "umi", "sim", "ego"]
DEFAULT_OUTPUT = PROJECT / "workspace"


def examples():
    # A public installation may have only one of the optional sample sets.
    samples = PROJECT / "sources"
    return [(name, samples / name) for name in TYPES if (samples / name).is_dir()]


def queue():
    jobs = examples()
    for name in ("ego", "umi"):
        inbox = PROJECT / "inbox" / name
        for f in sorted(inbox.glob("*.mp4" if name == "ego" else "*.json")):
            if not f.is_symlink():
                jobs.append((name, f))
    return jobs


def details(root, ep, report, prefix):
    n = len(ep.timestamps)
    reference = ep.meta.get("frame", {})
    row = dict(
        id=slug(ep),
        key=ep.key,
        kind=ep.kind,
        dataset=ep.dataset,
        task=ep.task,
        has_video=bool(ep.videos),
        has_action=any(k.startswith("action.") for k in ep.signals),
        action_space=ep.meta.get("action_space"),
        action_semantics=ep.meta.get("action_semantics"),
        n=n,
        fps=ep.fps,
        seconds=float(ep.timestamps[-1]) + 1 / ep.fps,
        aligned=reference.get("scope") == "episode_right_anchor",
        path=prefix + "/" + slug(ep),
        status=report["status"],
        checks=report["checks"],
        video=[],
        meta=ep.meta,
        features=list(ep.signals),
    )
    ids = np.unique(np.linspace(0, n - 1, min(n, 400), dtype=int))
    if ep.kind != "ego":
        tr = {"frames": ids.tolist()}
        for name, key in [("pose", "eef_pose"), ("grip", "gripper"), ("joint", "joint_position")]:
            v = ep.signals.get("observation.state." + key)
            tr[name] = np.round(v[ids].astype(float), 6).tolist() if v is not None else None
        if ep.kind == "umi":
            from .umi import ACTION, STATE, _mask

            valid = _mask(ep.signals, STATE)
            row["valid_state_frames"] = int(valid.sum())
            row["valid_action_frames"] = (
                int(_mask(ep.signals, ACTION).sum()) if ACTION in ep.signals else 0
            )
            for invalid in np.flatnonzero(~valid[ids]):
                tr["pose"][invalid] = None
                if tr["grip"] is not None:
                    tr["grip"][invalid] = None
        row["trace"] = tr
    for video in ep.videos.values():
        # Separate browser proxy. It never replaces the original QA target.
        rel = video.relative_to(root)
        if shutil.which("ffmpeg"):
            preview = root / f"preview-{len(row['video'])}.mp4"
            p = subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-nostdin",
                    "-i",
                    str(video),
                    "-an",
                    "-vf",
                    "scale=trunc(min(720\\,iw)/2)*2:-2",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    "-preset",
                    "veryfast",
                    "-crf",
                    "23",
                    "-movflags",
                    "+faststart",
                    str(preview),
                ],
                capture_output=True,
            )
            if not p.returncode:
                rel = preview.relative_to(root)
        row["video"].append(rel.as_posix())
    return row


def run(jobs, output=DEFAULT_OUTPUT, qa_dir=None):
    when = datetime.now().astimezone()
    token = when.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
    prefix = "runs/" + token + "/units"
    directory = Path(output) / "runs" / token
    directory.mkdir(parents=True, exist_ok=False)
    errors = []
    rows = []
    seen = set()

    def reject(job, exc):
        print(f"导入隔离 {job} {type(exc).__name__}: {exc}", file=sys.stderr)
        errors.append(dict(input=job, error=f"{type(exc).__name__}: {str(exc)[:500]}"))

    for name, path in jobs:
        if name not in TYPES:
            raise ValueError("未知适配器")
        try:
            adapter = importlib.import_module("." + name, "pyramid")
            for raw in adapter.load(Path(path)):
                try:
                    ident = slug(raw)
                    if ident in seen:
                        raise ValueError("本批次片段 ID 重复，跳过后来的条目")
                    ep = canonical(raw)
                    root = directory / ".work" / uuid.uuid4().hex
                    write_unit(ep, root)
                    disk, report = check(root, qa_dir)
                    entry = details(root, disk, report, prefix)
                    if len(rows) >= 32 and "trace" in entry:
                        # Only numeric arrays. Load large batches on demand, even on file://.
                        trace = json.dumps(
                            entry.pop("trace"), allow_nan=False, separators=(",", ":")
                        )
                        (root / "trace.js").write_text(
                            "document.currentScript.trace=" + trace + ";"
                        )
                        entry["lazy_trace"] = True
                    dest = directory / "units" / ident
                    dest.parent.mkdir(exist_ok=True, parents=True)
                    root.rename(dest)
                    seen.add(ident)
                    rows.append(entry)
                    print(ident, report["status"], flush=True)
                except Exception as e:
                    reject(f"{name}/{raw.key}", e)
        except Exception as e:
            reject(name + "/" + Path(path).name, e)
    rows.sort(key=lambda r: (ORDER.index(r["kind"]), r["dataset"], r["key"]))
    batch = dict(
        token=token,
        time=when.isoformat(timespec="seconds"),
        rows=rows,
        errors=errors,
        contract=bool(qa_dir),
        version="0.1.0",
    )
    save(directory / "audit.json", batch)
    for file, allowed in [
        ("manifest", {"pass", "review", "fail"}),
        ("accepted", {"pass"}),
        ("quarantine", {"fail", "review"}),
    ]:
        with (directory / (file + ".jsonl")).open("w", encoding="utf-8") as f:
            for row in rows:
                if row["status"] in allowed:
                    r = {
                        k: v
                        for k, v in row.items()
                        if k not in ("checks", "trace", "video", "meta")
                    }
                    r["path"] = "units/" + r["id"]
                    r.update(
                        license=row["meta"].get("license"),
                        url=row["meta"].get("url"),
                        quality=r["path"] + "/quality.json",
                        data=r["path"] + "/" + DATA,
                        hand_origin=row["meta"].get("frame", {}).get("origin"),
                        issues=[
                            v["code"] for v in row["checks"] if v["status"] in ("fail", "review")
                        ],
                    )
                    f.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n")
    if rows:
        render(batch, output)
    return batch


def render(batch, output):
    src = PROJECT / "frontend"
    output = Path(output)
    if output.name == "hifi-part" and (output.parent / "current.json").exists():
        batch = {**batch, "related": "../index.html", "snapshot": True}
    elif (output / "hifi-part/index.html").exists():
        batch = {**batch, "related": "hifi-part/index.html"}
        native = output / "hifi-part/current.json"
        if native.exists():
            token = json.loads(native.read_bytes())["token"]
            link = f"merged/{batch['token']}_{token}/index.html"
            if (output / link).is_file():
                batch = {**batch, "combined": link}
    blob = json.dumps(batch, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    out = Path(output)
    if (src / "index.html").exists():
        html = (
            (src / "index.html")
            .read_text()
            .replace("/*__STYLE__*/", (src / "style.css").read_text())
        )
        for part in ["trace", "app"]:
            html = html.replace("/*__" + part.upper() + "__*/", (src / (part + ".js")).read_text())
        html = html.replace("/*__DATA__*/", blob)
        temp = out / ("index-" + batch["token"] + ".tmp")
        temp.write_text(html, encoding="utf-8")
        temp.replace(out / "index.html")
    tmp = out / ("current-" + batch["token"] + ".tmp")
    save(tmp, {"token": batch["token"]})
    tmp.replace(out / "current.json")

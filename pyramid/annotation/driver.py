"""Immutable annotation batches against a specific conversion or deduplicated manifest."""

from __future__ import annotations

import json
import math
import re
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import av
import numpy as np

from ..storage import DATA, digest, read_unit, save, slug
from . import domains, geometry, jobs, language, motion, quality
from .config import Settings


def videos_for(ep, cfg, extra=None):
    total = 0
    videos = {}
    for name, path in {**ep.videos, **(extra or {})}.items():
        frames = []
        ts = []
        with av.open(str(path)) as c:
            for f in c.decode(video=0):
                total += f.width * f.height
                if total > cfg.max_pixels:
                    raise ValueError("视频超出单条解码像素预算，请调整 max_pixels")
                if f.time is None:
                    raise ValueError("视频缺失时间戳")
                frames.append(f.to_ndarray(format="rgb24"))
                ts.append(float(f.time))
        if (
            len(frames) != len(ep.timestamps)
            or np.any(np.diff(ts) <= 0)
            or np.max(abs((np.array(ts) - ts[0]) - ep.timestamps)) > 0.5 / ep.fps + 1e-5
        ):
            raise ValueError("视频与轨迹未同步")
        videos[name] = frames
    return videos


def extra_cameras(ep, cfg, e):
    if not e.get("cameras"):
        return {}
    root = Path(cfg.evidence).resolve()
    result = {}
    for k, value in e["cameras"].items():
        p = (root / value["file"]).resolve()
        if (
            not re.fullmatch(r"[\w][\w.-]{0,95}", k)
            or k in ep.videos
            or not p.is_relative_to(root)
            or p.suffix.lower() != ".mp4"
        ):
            raise ValueError("外部相机名称或视频路径无效")
        if digest(p) != value["sha256"]:
            raise ValueError("外部相机视频校验失败")
        result[k] = p
    return result


def windows(ep, bounds, cfg):
    t = ep.timestamps
    spans = []
    for i, (a, b) in enumerate(zip(bounds, bounds[1:])):
        count = max(1, min(b - a, math.ceil((t[b] - t[a]) / cfg.window_seconds - 1e-5)))
        ids = [a]
        for x in np.linspace(t[a], t[b], count + 1)[1:-1]:
            j = int(np.searchsorted(t, x))
            k = min(j - 1, j, key=lambda k: abs(t[k] - x))
            if ids[-1] < k < b:
                ids.append(k)
        ids.append(b)
        for start, end in zip(ids, ids[1:]):
            spans.append(
                dict(
                    id=f"m{len(spans) + 1:05}",
                    start=start,
                    end=end,
                    start_s=float(t[start]),
                    end_s=float(t[end]),
                    event=i,
                    measurement=motion.describe(ep, start, end),
                )
            )
    return spans


def process(unit, folder, row, cfg, engines):
    ep = read_unit(unit)
    if len(ep.timestamps) < 2 or not (np.diff(ep.timestamps) > 0).all():
        raise ValueError("源时间轴不可用")
    report = json.loads((unit / "quality.json").read_bytes())
    if (
        ep.kind != row["kind"]
        or slug(ep) != row["id"]
        or report["id"] != row["id"]
        or report["status"] != row["status"]
        or len(ep.timestamps) != row["n"]
    ):
        raise ValueError("原始批次与源质检记录不一致")
    h = digest(unit / DATA)
    e = geometry.load_evidence(ep, cfg, h)
    if e:
        save(folder / "evidence.json", {k: v for k, v in e.items() if k != "digest"})
    ep = replace(ep, videos={**ep.videos, **extra_cameras(ep, cfg, e)})
    events = motion.events(ep)
    videos = videos_for(ep, cfg)
    # Simulator events are read from state arrays. They become temporal
    # evidence without invoking a visual tracker or a language model.
    direct_sim = ep.kind == "sim"
    if direct_sim:
        for key, values in ep.signals.items():
            if not key.startswith("simulator.") or not any(token in key for token in ("contact", "collision", "success", "done")):
                continue
            active = np.asarray(values).reshape(len(ep.timestamps), -1).any(axis=1)
            starts = np.flatnonzero(active & np.r_[True, ~active[:-1]])
            for frame in starts.tolist():
                events.append(dict(frame=int(frame), source="simulator_state", score=1.0, reason=key))
    from . import vision

    tracks = {}
    hints = []
    issues = []
    # Simulator state is authoritative. Keep the synchronized video for audit,
    # but never replace simulator fields with RGB tracker proposals.
    for name, frames in videos.items():
        if direct_sim:
            tracks[name] = {
                "status": "direct_read",
                "backend": "simulator",
                "tracks": [],
                "issues": [],
                "frames": len(frames),
                "resolution": [int(frames[0].shape[1]), int(frames[0].shape[0])] if frames else [0, 0],
            }
            continue
        events += vision.visual_events(frames, ep.timestamps, camera=name)
        from .tracking import track

        result = track(
            frames,
            folder / "objects" / name,
            backend=cfg.tracker,
            model_dir=cfg.models,
            query=e.get("query", cfg.query),
            seeds=e.get("detections", {}).get(name),
        )
        tracks[name] = result
        hints.extend([f"{name} {o['label']}" for o in result["tracks"]])
        issues.extend(result["issues"])
    if videos and not direct_sim and cfg.abd_cache:
        events += vision.abd_cached(ep, cfg.abd_cache)
    elif videos and not direct_sim and cfg.abd:
        events += vision.abd_events(ep, Path(cfg.abd))
    for item in e.get("contacts", []):
        events.append(dict(frame=item["frame"], source="contact", score=1.0, reason=item["side"]))
    contacts = geometry.spatial(ep, tracks, folder / "objects", e)
    bounds = vision.fuse(ep.timestamps, events)
    spans = windows(ep, bounds, cfg)
    if direct_sim:
        tasks, log = [], [{"stage": "domain", "source": "simulator_state", "result": "direct_read"}]
    else:
        tasks, log = language.label(ep, videos, spans, cfg, engines, track_hints=hints)
    goals = vision.goal_images(videos, tasks, folder)
    if not videos:
        issues.append("缺少同步视频，仅提取可测运动")
    elif not engines[0] and not direct_sim:
        issues.append("视觉语言模型未启用，未生成语义")
    if any(s.get("rejection") for s in spans) or any(t["status"] == "rejected" for t in tasks):
        issues.append("部分语义未通过核验，相关字段已隔离")
    if row["status"] != "pass":
        issues.append("源数据未通过，所有标注仅供诊断")
    result = dict(
        version="1",
        episode_id=slug(ep),
        source_id=row.get("source_id", row["id"]),
        source_status=row["status"],
        source_checksums=digest(unit / "checksums.json"),
        data_sha256=h,
        quality_sha256=digest(unit / "quality.json"),
        sidecar_sha256=e.get("digest"),
        source_issues=row.get("issues", []),
        task=ep.task,
        fps=ep.fps,
        frames=len(ep.timestamps),
        cameras=list(videos),
        kind=ep.kind,
        license=ep.meta.get("license"),
        url=ep.meta.get("url"),
        events=events,
        boundaries=bounds,
        subtasks=tasks,
        motions=spans,
        contacts=contacts,
        tracking=tracks,
        goals=goals,
        inference=log,
        issues=issues,
    )
    result["domain_annotation"] = domains.annotate(ep, result)
    return store_record(ep, folder, result)


def store_record(ep, folder, result):
    quality.reconcile(result)
    quality.audit(ep, result)
    save(folder / "record.json", result)
    save(
        folder / "checksums.json",
        {str(p.relative_to(folder)): digest(p) for p in sorted(folder.rglob("*")) if p.is_file()},
    )
    return result


def source_dir(root, source):
    def current(base):
        token = json.loads((base / "current.json").read_bytes())["token"]
        if not re.fullmatch(r"\d{8}-\d{6}-[0-9a-f]{6}", token):
            raise ValueError("批次号非法")
        return token

    if source == "merged":
        return root / "merged" / (current(root) + "_" + current(root / "hifi-part"))
    if source not in ("current", "hifi-part"):
        raise ValueError("未知输入批次")
    d = root if source == "current" else root / source
    return d / "runs" / current(d)


def allowed_unit(root, base, row):
    p = (base / row["path"]).resolve()
    if (
        not p.is_relative_to(root)
        or not re.fullmatch(r"(robot|umi|sim|ego)/[\w][\w.-]*/[\w][\w.-]*", row["id"])
        or not p.as_posix().endswith("/units/" + row["id"])
    ):
        raise ValueError("片段路径无效")
    return p


def emit_records(rows):
    for row in rows:
        yield json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"


def _video_indices(root, base, rows, cfg):
    """Schedule native and sidecar cameras without loading trajectories or decoding frames."""
    if cfg.video_workers == 1:
        return
    for i, row in enumerate(rows):
        try:
            unit = allowed_unit(root, base, row)
            if (unit / "videos").is_dir():
                yield i
            elif cfg.evidence:
                evidence = Path(cfg.evidence).resolve()
                path = (evidence / (row["id"] + ".json")).resolve()
                if path.is_relative_to(evidence) and path.is_file():
                    if json.loads(path.read_bytes()).get("cameras"):
                        yield i
        except (AttributeError, KeyError, OSError, RuntimeError, TypeError, ValueError):
            # This is only a scheduling hint. Normal processing must report any input error.
            continue


def annotate(
    root,
    cfg=None,
    source="current",
    *,
    only=None,
    limit=None,
    progress=None,
    engines=None,
    before_commit=None,
):
    with jobs.progress(root, source, progress) as update:
        return _annotate(
            root, cfg or Settings(), source, only, limit, update, engines, before_commit
        )


def _annotate(root, cfg, source, only, limit, progress, engines, before_commit=None):
    root = Path(root).resolve()
    base = source_dir(root, source)
    if not base.resolve().is_relative_to(root):
        raise ValueError("批次路径非法")
    manifest = base / "manifest.jsonl"
    rows = [json.loads(line) for line in manifest.read_bytes().splitlines()]
    if len(rows) != len(set(r["id"] for r in rows)):
        raise ValueError("清单包含重复片段")
    if only:
        rows = [r for r in rows if r["id"] in only]
        if len(rows) != len(set(only)):
            raise ValueError("找不到指定片段或 ID 重复")
    if limit is not None:
        if limit < 1:
            raise ValueError("limit 必须大于零")
        rows = rows[:limit]
    if not rows:
        raise ValueError("输入清单为空")
    if engines is None:
        engines = language.clients(cfg)
    directory = root / "annotations"
    now = datetime.now().astimezone()
    token = now.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:7]
    temp = directory / ".work" / token
    temp.mkdir(parents=True)
    dest = directory / "runs" / token
    result = dict(
        token=token,
        time=now.isoformat(timespec="seconds"),
        source=source,
        batch=base.name,
        manifest=str(manifest.relative_to(root)),
        code_sha256={p.name: digest(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
        model_digest=getattr(engines[0], "digest", None),
        judge_digest=getattr(engines[1], "digest", None),
        manifest_sha256=digest(manifest),
        config=cfg.public(),
        model=engines[0].model if engines[0] else None,
        judge=engines[1].model if engines[1] else None,
        prompt_version=language.PROMPT_VERSION,
        rows=[],
        errors=[],
        total=len(rows),
    )
    from .dashboard import write_detail

    def run_one(row):
        # Never retain raw frames, records or traceback objects on a queued future.
        warning = None
        try:
            unit = allowed_unit(root, base, row)
            folder = temp / "units" / row["id"]
            folder.mkdir(parents=True)
            r = process(unit, folder, row, cfg, engines)
            if (
                cfg.mode == "required"
                and row["status"] == "pass"
                and r["cameras"]
                and not any(t["status"] == "verified" for t in r["subtasks"])
            ):
                warning = row["id"] + " 未产生通过核验的子任务"
            summary = dict(
                id=row["id"],
                kind=row["kind"],
                annotation_mode=r["domain_annotation"]["mode"],
                annotation_status=r["domain_annotation"]["status"],
                annotation_missing=r["domain_annotation"]["missing_fields"],
                grade=r["grade"],
                task=r["task"],
                source_status=r["source_status"],
                path="units/" + row["id"],
                issues=r["issues"],
                counts=r["counts"],
                unit=str(unit.relative_to(root)),
                checksums=digest(folder / "checksums.json"),
            )
            write_detail(folder, r, unit=summary["unit"])
            return summary, warning, None
        except Exception as exc:
            error = dict(id=row["id"], error=f"{type(exc).__name__} {str(exc)[:350]}")
            return None, warning, error

    start = time.monotonic()
    indices = _video_indices(root, base, rows, cfg)
    pending = {}
    # Queue at most one extra wave of lightweight row references. Only the calling thread
    # updates the batch, so out-of-order workers cannot reorder exports or progress.
    with ThreadPoolExecutor(max_workers=cfg.video_workers) as pool:
        for i, row in enumerate(rows):
            if progress:
                progress(i, len(rows), row["id"])
            while len(pending) < 2 * cfg.video_workers:
                index = next(indices, None)
                if index is None:
                    break
                pending[index] = pool.submit(run_one, rows[index])
            summary, warning, error = pending.pop(i).result() if i in pending else run_one(row)
            if warning:
                result.setdefault("warnings", []).append(warning)
            if error:
                result["errors"].append(error)
            else:
                result["rows"].append(summary)
    result["elapsed_s"] = round(time.monotonic() - start, 2)
    if before_commit is not None:
        before_commit(result)
    commit(directory, temp, dest, result)
    if progress:
        progress(len(rows), len(rows), "")
    return result


def commit(directory, temp, dest, result):
    from .dashboard import write_overview

    token = result["token"]
    publish(temp, result)
    save(temp / "summary.json", result)
    write_overview(temp, result)
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp.rename(dest)
    if result["rows"]:
        pointer = directory / (token + ".tmp")
        save(
            pointer,
            {
                "token": token,
                "source": result["source"],
                "batch": result["batch"],
                "summary_sha256": digest(dest / "summary.json"),
            },
        )
        pointer.replace(directory / "current.json")
        write_overview(directory, result, latest=True)


def publish(folder, summary):
    from contextlib import ExitStack

    with ExitStack() as files:
        handles = {
            name: files.enter_context((folder / (name + ".jsonl")).open("w", encoding="utf-8"))
            for name in (
                "all",
                "accepted",
                "measurements",
                "subtasks",
                "motion_cot",
                "goals",
                "contacts",
                "spatial_candidates",
                "domain_annotations",
                "quarantine",
            )
        }
        totals = {k: 0 for k in handles}

        def write(k, value):
            handles[k].writelines(emit_records([value]))
            totals[k] += 1

        for row in summary["rows"]:
            write("all", row)
            r = json.loads((folder / row["path"] / "record.json").read_bytes())
            write(
                "domain_annotations",
                {
                    "episode_id": row["id"],
                    "path": row["path"],
                    "kind": row["kind"],
                    "source_status": r["source_status"],
                    **r["domain_annotation"],
                },
            )
            for camera, tracks in r["tracking"].items():
                if tracks["tracks"]:
                    write(
                        "spatial_candidates",
                        dict(
                            episode_id=row["id"],
                            publish=False,
                            path=row["path"],
                            source_status=r["source_status"],
                            camera=camera,
                            tracking=tracks,
                        ),
                    )
            for c in r["contacts"]:
                if c["evidence"] != "sensor" or c.get("grasp_pose"):
                    write(
                        "spatial_candidates",
                        dict(
                            episode_id=row["id"],
                            publish=False,
                            path=row["path"],
                            source_status=r["source_status"],
                            event=c,
                        ),
                    )
            if row["grade"] in ("D", "E"):
                write("quarantine", row)
                continue
            write("accepted", row)
            meta = dict(
                episode_id=row["id"],
                path=row["path"],
                source_id=r["source_id"],
                data_sha256=r["data_sha256"],
            )
            for task in r["subtasks"]:
                if task["publish"]:
                    write("subtasks", dict(**meta, **task))
            for m in r["motions"]:
                if m["publish_measurement"]:
                    write(
                        "measurements",
                        {**meta, **{k: m[k] for k in ("id", "start", "end", "measurement")}},
                    )
                if m["publish_semantic"]:
                    write(
                        "motion_cot",
                        {
                            **meta,
                            **{k: m[k] for k in ("id", "start", "end", "subtask_id", "semantic")},
                        },
                    )
            for contact in r["contacts"]:
                if contact["publish"]:
                    write(
                        "contacts",
                        dict(
                            **meta,
                            **{
                                k: contact[k]
                                for k in (
                                    "frame",
                                    "side",
                                    "source",
                                    "object_id",
                                    "point_m",
                                    "point_frame",
                                    "pose_at_event",
                                )
                                if k in contact
                            },
                        ),
                    )
            for g in r["goals"]:
                if g["publish"]:
                    write("goals", dict(**meta, **g))
        for problem in summary["errors"]:
            write("quarantine", problem)
        summary["totals"] = totals
    summary["files"] = {f.name: digest(f) for f in sorted(folder.glob("*.jsonl"))}


def verify(root, *, render=False, marker=None):
    root = Path(root).resolve()
    if render:
        from .dashboard import write_detail, write_overview
    folder = root / "annotations"
    if marker is None:
        marker = json.loads((folder / "current.json").read_bytes())
    if not re.fullmatch(r"\d{8}-\d{6}-[a-f0-9]{7}", marker["token"]):
        raise ValueError("标注批次号异常")
    batch = (folder / "runs" / marker["token"]).resolve()
    if (
        not batch.is_relative_to(folder)
        or digest(batch / "summary.json") != marker["summary_sha256"]
    ):
        raise ValueError("标注汇总已改变")
    summary = json.loads((batch / "summary.json").read_bytes())
    manifest = (root / summary["manifest"]).resolve()
    if not manifest.is_relative_to(root) or digest(manifest) != summary["manifest_sha256"]:
        raise ValueError("源清单已改变")
    for name, h in summary["files"].items():
        if not re.fullmatch(r"[a-z_]+\.jsonl", name) or digest(batch / name) != h:
            raise ValueError("清单已改变 " + name)
    for row in summary["rows"]:
        d = batch / row["path"]
        unit = allowed_unit(root, root, dict(id=row["id"], path=row["unit"]))
        if not d.resolve().is_relative_to(batch) or row["path"] != "units/" + row["id"]:
            raise ValueError("标注片段路径异常")
        if digest(d / "checksums.json") != row["checksums"]:
            raise ValueError("标注校验表已改变")
        r = quality.integrity(d)
        ep = read_unit(unit)
        if slug(ep) != r["episode_id"] or digest(unit / DATA) != r["data_sha256"]:
            raise ValueError("片段身份或轨迹已改变")
        if (
            digest(unit / "checksums.json") != r["source_checksums"]
            or digest(unit / "quality.json") != r["quality_sha256"]
        ):
            raise ValueError("源数据或质检已改变")
        if set(ep.videos) != set(r["cameras"]):
            ep = replace(ep, videos=dict.fromkeys(r["cameras"]))
        old = json.dumps(r, sort_keys=True)
        quality.audit(ep, r)
        if (
            json.dumps(r, sort_keys=True) != old
            or r["counts"] != row["counts"]
            or r["grade"] != row["grade"]
        ):
            raise ValueError("质检结果不一致")
        if render:
            write_detail(d, r, unit=row["unit"])
    if render:
        write_overview(batch, summary)
        if json.loads((folder / "current.json").read_bytes()) == marker:
            write_overview(folder, summary, latest=True)
    return len(summary["rows"])


def recheck(root, *, review=None, from_parent=False):
    """Re-run publication rules from intact assets. Never rewrite a source batch."""
    import shutil
    from .dashboard import write_detail

    root = Path(root).resolve()
    directory = root / "annotations"
    marker = json.loads((directory / "current.json").read_bytes())
    with jobs.progress(root, marker["source"], None) as update:
        start = time.monotonic()
        if marker != json.loads((directory / "current.json").read_bytes()):
            raise ValueError("标注批次已切换")
        verify(root)
        if from_parent:
            current = directory / "runs" / marker["token"] / "summary.json"
            marker = json.loads(current.read_bytes())["parent"]
            verify(root, marker=marker)
        original = directory / "runs" / marker["token"]
        report = json.loads((original / "summary.json").read_bytes())
        now = datetime.now().astimezone()
        token = now.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:7]
        temp = directory / ".work" / token
        temp.mkdir(parents=True)
        report.update(
            parent=marker,
            token=token,
            time=now.isoformat(timespec="seconds"),
            recheck_sha256={p.name: digest(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
        )
        for i, row in enumerate(report["rows"]):
            update(i, len(report["rows"]), row["id"])
            folder = temp / row["path"]
            src = original / row["path"]
            r = quality.integrity(src)
            ep = read_unit(root / row["unit"])
            if review is not None and r["cameras"]:
                review(ep, r)
            ep = replace(ep, videos=dict.fromkeys(r["cameras"]))
            folder.mkdir(parents=True)
            for name in json.loads((src / "checksums.json").read_bytes()):
                if name == "record.json":
                    continue
                dest = folder / name
                if not dest.resolve().is_relative_to(folder.resolve()):
                    raise ValueError("标注文件路径无效")
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src / name, dest)
            store_record(ep, folder, r)
            row.update(
                grade=r["grade"],
                counts=r["counts"],
                issues=r["issues"],
                checksums=digest(folder / "checksums.json"),
            )
            write_detail(folder, r, unit=row["unit"])
        report["recheck_s"] = round(time.monotonic() - start, 2)
        commit(directory, temp, directory / "runs" / token, report)
        return report

"""Build an immutable local replay from a committed batch and Qwen Ego2Robot.

Only sealed, explicitly named output files are available to the HTTP server.
Neither input directories nor subprocess arguments come from the browser.
"""

from __future__ import annotations

import argparse
from itertools import chain
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory, NamedTemporaryFile
from urllib.parse import unquote
import uuid

import av
import cv2
import numpy as np

from scripts import gpu_report as report
from . import storage

PROJECT = Path(__file__).resolve().parents[1]
UPSTREAM = PROJECT / "third_party/ego2robot_blog"
REVISION = "244a4ee02f02b2e93e94a81f27963597e0815ce6"
RUN = r"[a-f0-9]{16}"
FILE = r"(?:panda\.bin|(?:0|[1-9][0-9]{0,4})\.(?:mp4|jpg|json|zip))"
TITLES = {
    "Take the disposable food container out of the microwave.": "从微波炉取出餐盒",
    "Replace and open the tissue box.": "更换并打开纸巾盒",
    "Roll up the towel.": "卷起毛巾",
    "Pick up the disposable food container from the table.": "拿起桌上的餐盒",
    "Push the detergent drawer closed.": "推回洗涤剂抽屉",
    "Home/put misc items into cabinet": "将物品放入柜子",
    "Home/use microwave": "使用微波炉",
    "Pick up the cube with the right arm and transfer it to the left arm.": "双臂传递方块",
}


def _dir(root):
    return report.inside(root, ".work/ego2robot")


def _json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")))


def _lists(d):
    return {k: (a.round(7) if a.dtype.kind == "f" else a).tolist() for k, a in d.items()}


def _movie(movie, folder, i, frames, fps):
    with av.open(str(movie)) as src:
        s = src.streams.video[0]
        if (
            not s.average_rate
            or abs(float(s.average_rate) - fps) > 0.01
            or (s.frames and s.frames != frames)
        ):
            raise ValueError("视频与信号帧数或帧率不一致")
        first = next(src.decode(s)).to_ndarray(format="bgr24")
        small = cv2.resize(
            first, (192, round(first.shape[0] * 192 / first.shape[1])), interpolation=cv2.INTER_AREA
        )
        if not cv2.imwrite(str(folder / f"{i}.jpg"), small):
            raise OSError("封面帧写入失败")
        native = s.codec_context.name == "h264"
    output = folder / f"{i}.mp4"
    if native:
        shutil.copyfile(movie, output)
    else:
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-nostdin",
                "-i",
                str(movie),
                "-an",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(output),
            ],
            check=True,
            timeout=120,
        )
        with av.open(str(output)) as src:
            stream = src.streams.video[0]
            if stream.frames != frames or abs(float(stream.average_rate) - fps) > 0.01:
                raise ValueError("浏览器预览转码不匹配")


def _samples(root):
    hands = root.parent / "evidence/hands"
    if (hands / "demo.json").exists():
        from scripts.fetch_e2r_hands import verify

        info = verify(hands)
        clip = dict(
            id="ego/Humanola/ep000004",
            kind="ego",
            dataset="Humanola",
            title=info["title"],
            frames=info["frames"],
            fps=info["fps"],
            mode="hands",
            instruction=info["task"],
            source="reference",
            tasks=[],
            motions=[],
            provenance=info,
            grip_unit="m",
        )
        with np.load(hands / "demo.npz", allow_pickle=False) as x:
            yield (
                clip,
                hands / "demo.mp4",
                dict(hands=x["hands"]),
                dict(points=x["keypoints_2d"].round(2).tolist()),
            )
    if not (root / "annotations/current.json").exists():
        return
    run = report.collect(root)
    batch = report.inside(root, "annotations/runs/" + run["token"])
    rows = {r["id"]: r for r in json.loads((batch / "summary.json").read_bytes())["rows"]}
    for c in sorted(run["clips"], key=lambda x: x["kind"] == "sim"):
        eid = c["id"]
        row = rows[eid]
        unit = report.inside(root, row["unit"])
        record = report.inside(batch, row["path"])
        rec = report.read(
            record / "record.json",
            report.read(record / "checksums.json", row["checksums"])["record.json"],
        )
        movie = (root / "gpu" / run["token"] / unquote(next(iter(c["videos"].values())))).resolve()
        if not (
            movie.is_relative_to(unit) or movie.is_relative_to((root.parent / "evidence").resolve())
        ):
            raise ValueError("视频来源不在受信目录中")
        ep = storage.read_unit(unit)
        if storage.slug(ep) != eid or len(ep.timestamps) != c["frames"] or ep.fps != c["fps"]:
            raise ValueError("片段身份或时间轴不一致")
        labels = [
            {k: v for k, v in t.items() if k != "images"} for t in c["tasks"] if t.get("goal")
        ]
        clip = dict(
            id=eid,
            kind=c["kind"],
            dataset=ep.dataset,
            title=TITLES.get(c["instruction"], c["instruction"] or ep.key),
            instruction=c["instruction"],
            frames=c["frames"],
            fps=c["fps"],
            grade=c["grade"],
            source=c["source"],
            mode="isolated" if c["isolated"] else "video",
            tasks=labels,
            motions=[m for m in c["motions"] if m.get("measure") or m.get("action")],
            provenance=dict(
                batch=run["token"],
                data_sha256=rec["data_sha256"],
                url=rec.get("url"),
                license=rec.get("license"),
                model=run["model"],
            ),
        )
        extra, work = {}, {}
        sig = ep.signals
        if ep.kind == "umi" and ep.dataset == "HiFi-UMI-2K" and not c["isolated"]:
            frame = ep.meta["frame"]
            if (
                frame["status"] != "verified"
                or frame["scope"] != "episode_right_anchor"
                or frame["quaternion_order"] != "xyzw"
                or frame["position_unit"] != "m"
                or ep.meta["gripper"]["unit"] != "rad"
                or not all(np.all(sig[k]) for k in ("valid.frame", "valid.state"))
                or not np.allclose(ep.timestamps, np.arange(len(ep.timestamps)) / ep.fps, atol=1e-4)
            ):
                raise ValueError("不满足连续双手位姿回放要求 " + eid)
            work = dict(
                pose=sig["observation.state.eef_pose"], grip=sig["observation.state.gripper"]
            )
            extra["timestamps"] = ep.timestamps.tolist()
            clip.update(mode="umi", grip_unit="rad", reference=frame["scope"])
        elif ep.kind == "ego" and labels and not c["isolated"]:
            extra["bundle_clip"] = c
        yield clip, movie, work, extra


def _rgb_source(video, overlay_sha, warnings):
    """Keep only two digests. Never follow a path supplied in an import sidecar."""
    path = video.with_name("rgb_source.json")
    if not path.exists() and not path.is_symlink():
        return None
    try:
        if path.is_symlink() or not path.is_file():
            raise ValueError
        with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as f:
            raw = f.read(65537)
        if len(raw) > 65536:
            raise ValueError
        meta = json.loads(raw)
        if not isinstance(meta, dict):
            raise ValueError
        rgb, overlay = meta.get("rgb_sha256"), meta.get("overlay_sha256")
        if not (
            isinstance(rgb, str)
            and re.fullmatch(r"[0-9a-fA-F]{64}", rgb)
            and isinstance(overlay, str)
            and overlay.lower() == overlay_sha
        ):
            raise ValueError
        return {"rgb_sha256": rgb.lower(), "overlay_sha256": overlay_sha}
    except (OSError, ValueError, RecursionError):
        warnings.append(f"{video.name} 的 RGB 来源记录无效或摘要不匹配，仅展示合成片")
        return None


def _imports(root, warnings):
    from .e2r_hands import load as load_hands

    # Order must be explicit. Nearly identical NPZ headers hide different fingers.
    for layout in ("vitra", "egodex"):
        staged = root.parent / "inbox" / ("ego2robot-" + layout)
        if not staged.is_dir() or staged.is_symlink():
            continue
        for demo in sorted(staged.iterdir()):
            if not demo.is_dir() or demo.name.startswith("."):
                continue
            try:
                if demo.is_symlink():
                    raise ValueError("不允许符号链接")
                yield load_hands(demo, layout)
            except (OSError, ValueError, KeyError, RuntimeError) as exc:
                warnings.append(f"{layout}/{demo.name} 未收录，{str(exc)[:160]}")
    box = root.parent / "inbox/ego2robot"
    if not box.is_dir():
        return
    from .e2r_import import load

    for src in sorted(box.glob("*/training_data_*.npz")):
        try:
            if box.is_symlink() or src.parent.is_symlink() or not src.resolve().is_relative_to(box):
                raise ValueError("不允许符号链接")
            video = src.with_name(
                "video_overlay_" + src.stem.removeprefix("training_data_") + ".mp4"
            )
            ep = load(src, video)
            pair = _rgb_source(video, ep.meta["source_files"][video.name], warnings)
            if pair:
                ep.meta["rgb_source"] = pair
            sig = ep.signals
            clip = dict(
                id=storage.slug(ep),
                title=src.parent.name + " · " + ep.meta["robot_type"],
                kind="sim",
                dataset="Ego2Robot",
                frames=len(ep.timestamps),
                fps=ep.fps,
                source="review",
                mode="overlay",
                provenance=ep.meta,
                tasks=[],
                motions=[],
            )
            yield clip, video, {}, dict(signals=_lists(sig), timestamps=ep.timestamps.tolist())
        except (OSError, ValueError, KeyError, RuntimeError) as exc:
            warnings.append(f"{src.name} 未收录，{str(exc)[:160]}")


def _solve(tmp):
    exe = PROJECT / ".venv-e2r/bin/python"
    if not exe.is_file() or not (UPSTREAM / "ego2robot").is_dir():
        raise ValueError("请按接入文档安装独立的 Ego2Robot 环境")
    rev = subprocess.check_output(
        ["git", "-C", str(UPSTREAM), "rev-parse", "HEAD"], text=True
    ).strip()
    if rev != REVISION or subprocess.check_output(
        ["git", "-C", str(UPSTREAM), "status", "--porcelain", "--untracked-files=no"]
    ):
        raise ValueError("Ego2Robot 上游版本或受版本控制的代码有变更")
    env = {
        **os.environ,
        "PYTHONPATH": str(UPSTREAM),
        "MPLCONFIGDIR": str(tmp.parent / "mpl"),
        "EGO2ROBOT_ALLOW_REMOTE_VLM": "0",
    }
    env.pop("DASHSCOPE_API_KEY", None)
    subprocess.run(
        [str(exe), "-B", "-m", "pyramid.e2r_worker", str(tmp)],
        env=env,
        cwd=PROJECT,
        check=True,
        timeout=1200,
    )


def diagnostics(result, frames):
    e = result["errors"]
    counts = result["contacts"]
    if (
        frames < 1
        or e.shape != (frames, 2, 2)
        or counts.shape != (frames,)
        or not np.isfinite(counts).all()
        or np.any(counts < 0)
        or np.any(counts != np.floor(counts))
        or not np.isfinite(e).all()
        or np.any(e < 0)
        or not np.isfinite(result["body"]).all()
        or result["body"].shape != (frames, 22, 7)
    ):
        raise ValueError("运动学结果缺帧或异常")
    contacts = counts > 0
    err = e.max(axis=1)
    out = (err[:, 0] > 10) | (err[:, 1] > 10)
    return dict(
        p95_mm=round(float(np.percentile(err[:, 0], 95)), 3),
        max_mm=round(float(err[:, 0].max()), 3),
        cross=int(contacts.sum()),
        off=int(out.sum()),
        flags=np.flatnonzero(out | contacts).tolist(),
        limits=dict(position_mm=10, orientation_deg=10),
    )


def build(root, progress=lambda phase: None):
    root = Path(root).resolve()
    dest = _dir(root)
    dest.mkdir(parents=True, exist_ok=True)
    token = uuid.uuid4().hex[:16]
    clips, warnings = [], []
    inputs = []
    progress("核对原片、位姿和已发布标注")
    marker = root / "annotations/current.json"
    snap = marker.read_bytes() if marker.exists() else None
    with TemporaryDirectory(dir=dest) as staging:
        temp = Path(staging)
        public = temp / "files"
        public.mkdir()
        for i, (clip, movie, work, extra) in enumerate(
            chain(_samples(root), _imports(root, warnings))
        ):
            _movie(movie, public, i, clip["frames"], clip["fps"])
            clip.update(index=i, video_sha256=storage.digest(movie), trainable=False)
            if (
                clip.get("mode") == "overlay"
                and clip["video_sha256"] != clip["provenance"]["source_files"][movie.name]
            ):
                raise ValueError("导入时合成视频发生变化")
            if work:
                np.savez(temp / f"{i}.input.npz", **work)
                extra.setdefault("timestamps", (np.arange(clip["frames"]) / clip["fps"]).tolist())
                extra["schema"] = dict(
                    hand_order=["left", "right"],
                    position_unit="m",
                    quaternion="xyzw",
                    joint_unit="rad",
                    errors=["position_mm", "orientation_deg"],
                    target="preview_world",
                    actual="preview_world",
                    contacts="cross_arm_geom_pairs",
                    preview_only=True,
                    grip_policy="fixed_40mm" if clip["mode"] == "umi" else "clamp_0_80mm",
                )
            if "bundle_clip" in extra:
                from .e2r_bundle import bundle

                pack = temp / f"pack{i}"
                bundle(movie, extra.pop("bundle_clip"), pack, root=root)
                shutil.make_archive(str(public / str(i)), "zip", pack)
                clip["bundle"] = True
            inputs.append((clip, bool(work), extra))
        if not inputs:
            raise ValueError("未发现可回放的标注片段或 Ego2Robot 输出")
        if any(work for _, work, _ in inputs):
            progress("计算双臂轨迹与逐帧逆运动学")
            _solve(temp)
            (temp / "panda.bin").replace(public / "panda.bin")
        progress("检查跟踪误差、碰撞与回放文件")
        for clip, work, extra in inputs:
            i = clip["index"]
            if work:
                with np.load(temp / f"{i}.input.result.npz", allow_pickle=False) as src:
                    result = dict(src)
                clip.update(robot="Franka Panda × 2", qa=diagnostics(result, clip["frames"]))
                extra.update(_lists(result))
            _json(public / f"{i}.json", dict(clip=clip, revision=REVISION, **extra))
            clips.append(
                {k: v for k, v in clip.items() if k not in ("motions", "tasks", "provenance")}
            )
        if (marker.read_bytes() if marker.exists() else None) != snap:
            raise ValueError("构建期间标注批次变化，请重新同步")
        meta = dict(
            token=token,
            revision=REVISION,
            batch=json.loads(snap)["token"] if snap else None,
            clips=clips,
            warnings=warnings,
            sha256={p.name: storage.digest(p) for p in public.iterdir()},
        )
        _json(public / "manifest.json", meta)
        public.replace(dest / token)
        with NamedTemporaryFile(dir=dest, delete=False) as ptr:
            ptr.write(
                json.dumps(
                    dict(token=token, sha256=storage.digest(dest / token / "manifest.json"))
                ).encode()
            )
        Path(ptr.name).replace(dest / "current.json")
    return meta


def current(root):
    base = _dir(root)
    if not (base / "current.json").is_file():
        return None
    ptr = json.loads((base / "current.json").read_bytes())
    if not re.fullmatch(RUN, ptr["token"]):
        raise ValueError("回放批次 ID 错误")
    return report.read(report.inside(base, ptr["token"] + "/manifest.json"), ptr["sha256"])


def file_for(root, token, name):
    if not re.fullmatch(RUN, token) or not re.fullmatch(FILE, name):
        raise ValueError("回放路径无效")
    meta = current(root)
    if not meta or token != meta["token"] or name not in meta["sha256"]:
        raise ValueError("回放已更新")
    p = report.inside(_dir(root), token + "/" + name)
    return report.check(p, meta["sha256"][name])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="从已发布标注构建 Ego2Robot 本地回放")
    parser.add_argument("--output", type=Path, default=PROJECT / "workspace")
    x = build(parser.parse_args().output, print)
    print(x["token"], len(x["clips"]), x["warnings"])

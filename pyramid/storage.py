"""One immutable v3-style unit per source episode. No invented actions or labels."""

import hashlib
import json
import math
import re
import shutil
from pathlib import Path

import av
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .model import Episode

META = "meta/info.json"
DATA = "data/chunk-000/file-000.parquet"
INDEX = "meta/episodes/chunk-000/file-000.parquet"
TASKS = "meta/tasks.parquet"
VIDEO = "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
FIXED = ["timestamp", "frame_index", "episode_index", "task_index", "index"]


def save(path, obj):
    path.write_text(
        json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def slug(ep):
    for val in (ep.dataset, ep.key, *ep.videos.keys()):
        if not re.fullmatch("[a-zA-Z0-9_][a-zA-Z0-9_.-]{0,119}", val):
            raise ValueError(f"非法数据集、片段或相机名 {val!r}")
    if ep.kind not in {"umi", "ego", "sim", "robot"}:
        raise ValueError("未知类型")
    return f"{ep.kind}/{ep.dataset}/{ep.key}"


def names(k, d):
    leaf = k.split(".")[-1]
    if leaf == "gripper":
        if d not in (1, 2):
            raise ValueError("夹爪维度错误")
        return ["gripper"] if d == 1 else ["left_gripper", "right_gripper"]
    if leaf == "eef_pose":
        if d not in (7, 14):
            raise ValueError("末端位姿维度错误")
        return [
            side + x
            for side in ([""] if d == 7 else ["left_", "right_"])
            for x in "x y z qx qy qz qw".split()
        ]
    if leaf == "joint_position":
        return [f"joint_{i}" for i in range(d)]
    return None


def stats(v):
    quant = np.quantile(v, [0.01, 0.1, 0.5, 0.9, 0.99], axis=0)
    return {
        **{
            f: fn(v, axis=0).tolist()
            for f, fn in [("mean", np.mean), ("std", np.std), ("min", np.min), ("max", np.max)]
        },
        **{f"q{q:02}": x.tolist() for q, x in zip([1, 10, 50, 90, 99], quant)},
        "count": len(v),
    }


def validate(ep):
    slug(ep)
    n = len(ep.timestamps)
    if (
        not n
        or np.shape(ep.timestamps) != (n,)
        or not np.isfinite(ep.timestamps).all()
        or not math.isfinite(ep.fps)
        or ep.fps <= 0
    ):
        raise ValueError("时间轴为空或数值无效")
    if ep.kind == "ego" and not ep.videos:
        raise ValueError("Ego 需要视频")
    if ep.kind in ("robot", "sim") and not all(
        k in ep.signals for k in ("observation.state.joint_position", "action.joint_position")
    ):
        raise ValueError("未找到真实关节状态和控制量")
    if ep.kind == "umi" and "observation.state.eef_pose" not in ep.signals:
        raise ValueError("UMI 缺少位姿")
    for k, v in ep.signals.items():
        if (
            k in FIXED
            or k.startswith("observation.images.")
            or v.ndim not in [1, 2]
            or len(v) != n
            or v.dtype.kind not in "buif"
        ):
            raise ValueError(f"信号长度或类型与时间轴不一致 {k}")
        if not np.isfinite(v).all() or np.any(np.abs(v) > np.finfo(np.float32).max):
            raise ValueError(f"存在 NaN、Inf 或不可表示的数值 {k}")
        if k.startswith(("observation.state.", "action.")):
            if v.ndim != 2 or not v.shape[1]:
                raise ValueError(f"非法信号维度 {k}")
            names(k, v.shape[1])


def write_unit(ep: Episode, root: Path):
    validate(ep)
    n = len(ep.timestamps)
    fps = int(ep.fps) if float(ep.fps).is_integer() else float(ep.fps)
    for f in [DATA, INDEX, TASKS]:
        (root / f).parent.mkdir(parents=True, exist_ok=True)
    zero = np.zeros(n, dtype=np.int64)
    ar = np.arange(n, dtype=np.int64)
    cols = {
        "timestamp": np.asarray(ep.timestamps, dtype="float32"),
        "frame_index": ar,
        "episode_index": zero,
        "index": ar,
        "task_index": zero,
    }
    feats = {k: {"dtype": str(v.dtype), "shape": [1], "names": None} for k, v in cols.items()}
    distribution = {}
    for k, raw in ep.signals.items():
        typ = "int64" if raw.dtype.kind == "b" else "float32"
        v = raw.astype(typ)
        d = 1 if v.ndim == 1 else v.shape[1]
        feats[k] = {"dtype": typ, "shape": [d], "names": names(k, d)}
        cols[k] = (
            v if v.ndim == 1 else pa.array(v.tolist(), type=pa.list_(pa.from_numpy_dtype(v.dtype)))
        )
        if k.startswith(("observation.state.", "action.")):
            distribution[k] = stats(v.astype(float))
    pq.write_table(pa.table(cols), root / DATA, compression="zstd")
    pd.DataFrame({"task_index": [0]}, index=pd.Index([ep.task], name="task")).to_parquet(
        root / TASKS
    )
    record = {
        "episode_index": 0,
        "length": n,
        "tasks": [ep.task],
        "data/chunk_index": 0,
        "data/file_index": 0,
        "meta/episodes/chunk_index": 0,
        "meta/episodes/file_index": 0,
        "dataset_from_index": 0,
        "dataset_to_index": n,
    }
    for cam, source in ep.videos.items():
        key = "observation.images." + cam
        out = root / VIDEO.format(video_key=key, chunk_index=0, file_index=0)
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, out)
        with av.open(str(out)) as c:
            s = c.streams.video[0]
            h, w = s.codec_context.height, s.codec_context.width
            info = {
                "video.height": h,
                "video.width": w,
                "video.channels": 3,
                "video.fps": fps,
                "video.codec": {"libdav1d": "av1", "libaom-av1": "av1"}.get(
                    s.codec_context.name, s.codec_context.name
                ),
                "video.pix_fmt": s.codec_context.pix_fmt,
                "is_depth_map": False,
                "has_audio": bool(c.streams.audio),
            }
        feats[key] = {
            "dtype": "video",
            "shape": [3, h, w],
            "names": ["channel", "height", "width"],
            "info": info,
        }
        for k, val in {
            "chunk_index": 0,
            "file_index": 0,
            "from_timestamp": 0.0,
            "to_timestamp": float(ep.timestamps[-1]) + 1 / fps,
        }.items():
            record["videos/" + key + "/" + k] = val
    pq.write_table(pa.Table.from_pylist([record]), root / INDEX)
    custom = {
        "action_space": ep.meta.get("action_space"),
        "source": ep.meta.get("source"),
        "profile": ep.kind,
        "has_action": any(k.startswith("action.") for k in ep.signals),
    }
    for k in [
        "frame",
        "gripper",
        "joint_unit",
        "unit_verified",
        "unit_assumption",
        "source_joint_unit",
        "action_semantics",
        "joint_names",
        "gripper_action_semantics",
    ]:
        if k in ep.meta:
            custom[k] = ep.meta[k]
    info = {
        "codebase_version": "v3.0",
        "robot_type": ep.meta.get("robot_type", "umi_handheld"),
        "fps": fps,
        "total_frames": n,
        "total_episodes": 1,
        "total_tasks": 1,
        "total_videos": len(ep.videos),
        "total_chunks": 1,
        "chunks_size": 1000,
        "data_files_size_in_mb": 100,
        "video_files_size_in_mb": 500,
        "splits": {"train": "0:1"},
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": VIDEO if ep.videos else None,
        "custom": custom,
        "features": feats,
    }
    save(root / META, info)
    save(root / "meta/stats.json", distribution)
    save(
        root / "meta/source.json",
        {"dataset": ep.dataset, "key": ep.key, "kind": ep.kind, "metadata": ep.meta},
    )
    save(
        root / "checksums.json",
        {p.relative_to(root).as_posix(): digest(p) for p in sorted(root.rglob("*")) if p.is_file()},
    )


def verify_checksums(root):
    root = Path(root)
    checksums = json.loads((root / "checksums.json").read_text())
    if not isinstance(checksums, dict) or not {
        META,
        DATA,
        INDEX,
        TASKS,
        "meta/source.json",
        "meta/stats.json",
    }.issubset(checksums):
        raise ValueError("校验表不完整")
    for file, sha in checksums.items():
        if not (root / file).resolve().is_relative_to(root.resolve()) or digest(root / file) != sha:
            raise ValueError(f"磁盘文件校验失败 {file}")
    return checksums


def read_unit(root):
    root = Path(root)
    checksums = verify_checksums(root)
    info = json.loads((root / META).read_text())
    source = json.loads((root / "meta/source.json").read_text())
    t = pq.ParquetFile(root / DATA).read()
    idx = pq.ParquetFile(root / INDEX).read().to_pylist()[0]
    task = pd.read_parquet(root / TASKS).index[0]
    if (
        len(t) != info["total_frames"]
        or idx["length"] != len(t)
        or idx["dataset_from_index"] != 0
        or idx["dataset_to_index"] != len(t)
        or task != idx["tasks"][0]
        or not np.array_equal(t["frame_index"].to_numpy(), np.arange(len(t)))
    ):
        raise ValueError("元数据和帧表不一致")
    ts = t["timestamp"].to_numpy().astype(float)
    sig = {}
    vids = {}
    for k, v in info["features"].items():
        if v["dtype"] == "video":
            path = VIDEO.format(video_key=k, chunk_index=0, file_index=0)
            if path not in checksums:
                raise ValueError("视频未进入校验表")
            vids[k.removeprefix("observation.images.")] = root / path
        elif k not in FIXED:
            arr = np.stack(t[k].to_numpy())
            if list(arr.shape[1:] or (1,)) != v["shape"]:
                raise ValueError(f"维度与声明不一致 {k}")
            sig[k] = (
                arr.astype(bool)
                if k.startswith("valid.") or k in ("action_is_pad", "in_valid_range", "frame_valid")
                else arr
            )
    ep = Episode(
        source["kind"],
        source["dataset"],
        source["key"],
        float(info["fps"]),
        ts,
        str(task),
        sig,
        vids,
        source["metadata"],
    )
    validate(ep)
    return ep

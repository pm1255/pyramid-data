"""Native HiFi-UMI 20D right/left (two rotation rows) -> left/right xyzw."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation

from .model import Episode

URL = "https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K"


def unpack(values, valid):
    if values.ndim != 2 or values.shape[1] != 20 or valid.shape != values.shape:
        raise ValueError("HiFi 输入必须是 20 维双手数据与逐维有效标记")
    poses, grips = [], []
    worst = 0.0
    for off in (10, 0):
        x = values[:, off : off + 10].astype(float)
        good = valid[:, off : off + 9].all(axis=1)
        a, b = x[:, 3:6], x[:, 6:9]
        # Reconstruct from rows, never columns. Reject untrustworthy rotations.
        M = np.stack([a, b, np.cross(a, b)], axis=1)
        err = np.max(abs(M @ M.transpose(0, 2, 1) - np.eye(3)), axis=(1, 2))
        if np.any(good & ((err > 1e-3) | ~np.isfinite(err))):
            raise ValueError("HiFi 有效帧的 rot6d 不是正交旋转")
        q = np.zeros((len(x), 4))
        usable = (err <= 1e-3) & np.isfinite(err)
        if usable.any():
            q[usable] = Rotation.from_matrix(M[usable]).as_quat()
            worst = max(
                worst,
                float(abs(Rotation.from_quat(q[usable]).as_matrix()[:, :2] - M[usable, :2]).max()),
            )
        poses.append(np.column_stack([x[:, :3], q]))
        grips.append(x[:, 9])
    return np.column_stack(poses), np.column_stack(grips), worst


REPO = "simple-world-lab/HiFi-UMI-2K"
COLUMNS = [
    "observation.state",
    "observation.state_valid",
    "action",
    "action_valid",
    "timestamp",
    "frame_index",
    "episode_index",
    "task_index",
    "valid.frame",
]


def _sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _validate_layout(meta):
    if meta.get("repo") != REPO or meta.get("robot_type") != "simpleai_umi_4.0":
        raise ValueError("HiFi 未知数据来源或设备")
    for name in ["state_layout", "action_layout"]:
        spec = meta.get(name, {})
        last = "gripper_angle_rad" if name == "state_layout" else "target_gripper_angle_rad"
        if spec.get("per_side") != ["x", "y", "z", *[f"rot6d_{i}" for i in range(6)], last]:
            raise ValueError("HiFi 特征顺序错误")
        if (
            spec.get("order") != ["right", "left"]
            or spec.get("rotation_6d_layout") != "first_two_rows"
            or spec.get("gripper_unit") != "rad"
        ):
            raise ValueError("HiFi 布局不一致")
    if meta["action_layout"].get("type") != "absolute_next_state_target":
        raise ValueError("HiFi 动作定义不一致")

    if not np.isfinite(meta["fps"]) or meta["fps"] <= 0:
        raise ValueError("HiFi 帧率无效")
    if (
        meta["state_layout"].get("feature") != "observation.state"
        or meta["action_layout"].get("feature") != "action"
    ):
        raise ValueError("HiFi 状态或动作字段不一致")


def _episode(t, i, meta, prefix):
    if not len(t) or not np.array_equal(t["frame_index"].to_numpy(), np.arange(len(t))):
        raise ValueError("HiFi 片段缺帧")
    if any(t[k].null_count for k in COLUMNS):
        raise ValueError("HiFi 片段包含空值")
    if not pa.types.is_boolean(t["valid.frame"].type):
        raise ValueError("HiFi 帧标记必须是布尔值")
    signals = {"valid.frame": t["valid.frame"].to_numpy().astype(bool)}
    maxerr = 0.0
    for k, mask, name in [
        ("observation.state", "observation.state_valid", "state"),
        ("action", "action_valid", "action"),
    ]:
        valid = np.stack(t[mask].to_numpy())
        if valid.dtype.kind != "b":
            raise ValueError("HiFi 有效标记必须是布尔值")
        p, g, err = unpack(np.stack(t[k].to_numpy()), valid)
        maxerr = max(maxerr, err)
        signals[k + ".eef_pose"] = p
        signals[k + ".gripper"] = g
        signals["valid." + name] = valid.all(axis=1)
        signals["valid.source_" + name + "_right_left"] = valid
    g = signals["observation.state.gripper"]
    task_ids = np.unique(t["task_index"].to_numpy())
    if len(task_ids) != 1:
        raise ValueError("HiFi 任务编号冲突")
    if str(task_ids[0]) not in meta["tasks"]:
        raise ValueError("HiFi 片段关联了未知任务")
    return Episode(
        "umi",
        "HiFi-UMI-2K",
        f"native-{prefix}-{i:06}",
        float(meta["fps"]),
        t["timestamp"].to_numpy().astype(float),
        meta["tasks"][str(task_ids[0])],
        signals,
        {},
        {
            "source": meta["repo"] + "/" + meta["source_part"],
            "url": URL,
            "license": "CC-BY-4.0",
            "author": "Simple AI",
            "source_episode": i,
            "source_sha256": meta["source_sha256"],
            "input_layout": "rot6d 右左 → xyzw 左右",
            "action_space": "eef_pose_absolute",
            "action_semantics": "absolute_next_pose",
            "gripper": {
                "unit": "rad",
                "range": [float(g.min()), float(g.max())],
                "range_kind": "observed",
                "open_direction": "positive",
            },
            "frame": {
                "status": "verified",
                "scope": "tool_axes_only",
                "axes": "+X 指尖方向，+Y 设备左侧，+Z 上方",
                "origin": "指尖",
                "reference": "该次录制的共享世界系，原点任意",
                "C": np.eye(3).tolist(),
                "evidence": URL + "#coordinate-frames",
                "quaternion_order": "xyzw",
                "position_unit": "m",
                "rot6d_roundtrip_max": maxerr,
                "note": "官方原始 20 维，旋转取矩阵前两行。未下载视频。",
            },
        },
    )


def _metadata(part):
    info = part / "meta/info.json"
    tasks = part / "meta/tasks.parquet"
    meta = json.loads(info.read_bytes())
    if meta.get("codebase_version") != "v3.0" or meta.get("repo", REPO) != REPO:
        raise ValueError("仅支持 HiFi-UMI-2K 的原生 v3.0 分片")
    meta["repo"] = REPO
    _validate_layout(meta)
    for key in COLUMNS:
        expected = [20] if key in COLUMNS[:4] else [1]
        dtype = "bool" if "valid" in key else "int64" if key.endswith("_index") else "float32"
        feature = meta.get("features", {}).get(key, {})
        if feature.get("shape") != expected or feature.get("dtype") != dtype:
            raise ValueError(f"HiFi 字段定义有误 {key}")
    meta["tasks"] = {}
    for row in pq.ParquetFile(tasks).read(columns=["task_index", "task"]).to_pylist():
        key = str(row["task_index"])
        if key in meta["tasks"] or not isinstance(row["task"], str):
            raise ValueError("HiFi 任务表异常")
        meta["tasks"][key] = row["task"]
    meta["source_part"] = f"{part.parent.name}/{part.name}"
    meta["source_sha256"] = {"meta/info.json": _sha(info), "meta/tasks.parquet": _sha(tasks)}
    return meta


def _groups(files, selected):
    """One streaming pass. Carry unfinished episodes over batch and shard boundaries."""
    current = None
    last_needed = max(selected) if selected else None
    pieces = []
    paths = set()
    for path in files:
        with pq.ParquetFile(path) as reader:
            if not set(COLUMNS).issubset(reader.schema_arrow.names):
                raise ValueError(f"HiFi 分片缺列 {path.name}")
            for batch in reader.iter_batches(batch_size=32768, columns=COLUMNS):
                values = batch.column("episode_index").to_numpy()
                if values.dtype.kind not in "iu" or np.any(values < 0):
                    raise ValueError("HiFi 片段索引无效")
                breaks = np.r_[0, np.flatnonzero(values[1:] != values[:-1]) + 1, len(values)]
                for start, stop in zip(breaks[:-1], breaks[1:]):
                    idx = int(values[start])
                    if idx != current:
                        if current is not None and idx < current:
                            raise ValueError("HiFi 片段索引乱序或重复")
                        if pieces:
                            yield current, pa.Table.from_batches(pieces), paths
                            pieces, paths = [], set()
                        if last_needed is not None and idx > last_needed:
                            return
                        current = idx
                    if selected is None or idx in selected:
                        pieces.append(batch.slice(int(start), int(stop - start)))
                        paths.add(path)
    if pieces:
        yield current, pa.Table.from_batches(pieces), paths


def _parts(path):
    if (path / "meta/info.json").is_file():
        parts = [path]
    else:
        pattern = "part-*" if path.name.startswith("chunk-") else "chunk-*/part-*"
        parts = sorted(p for p in path.glob(pattern) if p.is_dir())
    if not parts:
        raise ValueError("找不到 HiFi 原生分片或离线样本")
    for part in parts:
        match = re.fullmatch(r"chunk-(\d+)/part-(\d+)", f"{part.parent.name}/{part.name}")
        if not match:
            raise ValueError("请保留 HiFi 的 chunk-*/part-* 路径以区分来源")
        chunk, number = match.groups()
        # Keep IDs compatible with the existing chunk-0000/part-0000 sample.
        prefix = chunk if int(number) == 0 else f"{chunk}-{number}"
        yield part, prefix


def load(path: Path, ids=None):
    """Load the small pinned sample or a release root, chunk or part.

    Native IDs are part-local, emitted in storage order. Only numeric signals
    are read. The existing sample retains its configured order and exclusions.
    """
    path = Path(path)
    if ids is not None:
        ids = list(ids)
        if not all(isinstance(i, (int, np.integer)) and i >= 0 for i in ids):
            raise ValueError("HiFi 片段编号应为非负整数")
    if (path / "sample.parquet").is_file():
        meta = json.loads((path / "source.json").read_bytes())
        raw = path / "sample.parquet"
        if _sha(raw) != meta["sample_sha256"]:
            raise ValueError("HiFi 文件校验失败")
        _validate_layout(meta)
        wanted = list(meta["conversion_ids"] if ids is None else ids)
        groups = {idx: table for idx, table, _ in _groups([raw], set(wanted))}
        for idx in wanted:
            if idx not in groups:
                raise ValueError(f"HiFi 样本缺少片段 {idx}")
            yield _episode(groups[idx], idx, meta, "0000")
        return

    selected = None if ids is None else set(ids)
    if selected is not None and not selected:
        return
    found = set()
    for part, prefix in _parts(path):
        meta = _metadata(part)
        files = sorted(part.glob("data/chunk-*/file-*.parquet"))
        if not files:
            raise ValueError(f"HiFi 分片无数据 {part.name}")
        if selected is None and "total_frames" in meta:
            if sum(pq.read_metadata(file).num_rows for file in files) != meta["total_frames"]:
                raise ValueError(f"HiFi 数据与声明的帧数不一致 {part.name}")
        hashes = {}
        rows = count = 0
        for idx, table, used in _groups(files, selected):
            if selected is not None:
                found.add(idx)
            sources = dict(meta["source_sha256"])
            for file in sorted(used):
                if file not in hashes:
                    hashes[file] = _sha(file)
                sources[file.relative_to(part).as_posix()] = hashes[file]
            rows += len(table)
            count += 1
            yield _episode(table, idx, dict(meta, source_sha256=sources), prefix)
        if selected is None and (
            not rows
            or rows != meta.get("total_frames", rows)
            or count != meta.get("total_episodes", count)
        ):
            raise ValueError(f"HiFi 数据与声明的帧数或片段数不一致 {part.name}")
    if selected and selected - found:
        raise ValueError(f"HiFi 缺少指定片段 {sorted(selected - found)}")

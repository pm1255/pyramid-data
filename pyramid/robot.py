"""Trajectory-only reader for real_so101_record_v1, recorded in LeRobot v3."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pyarrow.parquet as pq

from .model import Episode

DATASET = "real_so101_record_v1"
REPO = f"yangxinye/{DATASET}"
REVISION = "849b10956137a72fa86f2accbb85ec0f4d585d51"
JOINTS = [
    "shoulder_pan.pos",
    "shoulder_lift.pos",
    "elbow_flex.pos",
    "wrist_flex.pos",
    "wrist_roll.pos",
]
GRIPPER = "gripper.pos"
NATIVE_UNIT_NOTE = "采集配置未公开，保留原单位。"
DEGREE_NOTE = (
    "采集配置未公开。依据 SO follower 驱动约定和每个关节 360/4095 的量化步长，"
    "暂按度转弧度。实际训练前请确认 use_degrees 与设备标定。"
)


def _index(files, column: str) -> dict:
    rows = {}
    for file in files:
        for row in pq.ParquetFile(file).read().to_pylist():
            key = row[column]
            if key in rows:
                raise ValueError(f"{file}: duplicate {column}={key}")
            rows[key] = row
    return rows


def _signals(table, features: dict, convert_degrees: bool) -> dict[str, np.ndarray]:
    signals = {}
    for key in ("observation.state", "action"):
        spec = features[key]
        names = spec["names"]
        if spec["shape"] != [6] or sorted(names) != sorted([*JOINTS, GRIPPER]):
            raise ValueError(f"SO follower: invalid motor names or shape for {key}")
        values = np.stack(table[key].to_numpy()).astype(np.float32, copy=False)
        if values.shape != (len(table), 6) or not np.isfinite(values).all():
            raise ValueError(f"SO follower: invalid values for {key}")
        joints = values[:, [names.index(k) for k in JOINTS]]
        if convert_degrees:
            # Different joints have different calibration offsets. Test displacements.
            ticks = (joints.astype(float) - joints[0]) * (4095.0 / 360.0)
            if np.max(np.abs(ticks - np.round(ticks))) > 0.001:
                raise ValueError("unit assumption failed, load with convert_degrees=False")
            joints = np.deg2rad(joints)
        signals[key + ".joint_position"] = joints
        signals[key + ".gripper"] = values[:, [names.index(GRIPPER)]]
    return signals


def load(
    path: Path, ids: Iterable[int] = (0, 1), *, convert_degrees: bool = True
) -> Iterable[Episode]:
    """Load selected complete episodes. Original camera files are not in this sample."""
    path = Path(path)
    info = json.loads((path / "meta/info.json").read_text(encoding="utf-8"))
    if info["codebase_version"] != "v3.0" or info["robot_type"] != "so_follower":
        raise ValueError("expected a LeRobot v3 SO follower dataset")
    fps = float(info["fps"])
    if not 0 < fps < float("inf"):
        raise ValueError("invalid fps")
    tasks = _index([path / "meta/tasks.parquet"], "task_index")
    index = _index(sorted((path / "meta/episodes").glob("chunk-*/file-*.parquet")), "episode_index")
    selected = list(ids)
    if not selected or len(selected) != len(set(selected)):
        raise ValueError("expected one or more unique episode IDs")
    missing = set(selected) - set(index)
    if missing:
        raise ValueError(f"episodes missing from local index: {sorted(missing)}")
    digests = {}
    for i in selected:
        row = index[i]
        chunk = int(row["data/chunk_index"])
        file = int(row["data/file_index"])
        source = path / f"data/chunk-{chunk:03d}/file-{file:03d}.parquet"
        if source not in digests:
            with source.open("rb") as stream:
                digests[source] = hashlib.file_digest(stream, "sha256").hexdigest()
        table = pq.read_table(source, filters=[("episode_index", "=", i)])
        lo, hi = row["dataset_from_index"], row["dataset_to_index"]
        n = len(table)
        if (
            not n
            or n != row["length"]
            or n != hi - lo
            or not np.array_equal(table["index"].to_numpy(), np.arange(lo, hi))
            or not np.array_equal(table["frame_index"].to_numpy(), np.arange(n))
        ):
            raise ValueError(f"episode {i}: frame index or length mismatch")
        task_ids = np.unique(table["task_index"].to_numpy())
        if len(task_ids) != 1 or task_ids[0] not in tasks:
            raise ValueError(f"episode {i}: invalid task_index")
        task = tasks[int(task_ids[0])]["task"]
        if task not in row["tasks"]:
            raise ValueError(f"episode {i}: task label mismatch")
        yield Episode(
            kind="robot",
            dataset=DATASET,
            key=f"ep{i:06d}",
            fps=fps,
            timestamps=table["timestamp"].to_numpy().astype(np.float64),
            task=task,
            signals=_signals(table, info["features"], convert_degrees),
            videos={},
            meta={
                "source": REPO,
                "url": f"https://huggingface.co/datasets/{REPO}/tree/{REVISION}",
                "license": "Apache-2.0",
                "revision": REVISION,
                "source_parquet": source.relative_to(path).as_posix(),
                "source_sha256": digests[source],
                "source_episode": int(i),
                "source_index_range": [lo, hi],
                "robot_type": info["robot_type"],
                "action_space": "joint_position_absolute",
                "action_semantics": "从原始 action 列读取五个关节与夹爪的位置目标。",
                "joint_names": JOINTS.copy(),
                "joint_unit": "rad" if convert_degrees else "source_native",
                "source_joint_unit": "degree" if convert_degrees else "source_native",
                "unit_verified": False,
                "unit_assumption": DEGREE_NOTE if convert_degrees else NATIVE_UNIT_NOTE,
                "gripper": {
                    "unit": "normalized",
                    "range": [0.0, 100.0],
                    "range_kind": "driver_nominal",
                    "open_direction": "unknown",
                },
                "video_status": "not_downloaded",
                "source_cameras": [k for k, v in info["features"].items() if v["dtype"] == "video"],
            },
        )

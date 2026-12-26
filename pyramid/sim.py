"""Read ALOHA Sim Transfer Cube Human (LeRobot v2.1) with original action labels."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pyarrow.parquet as pq

from .model import Episode

DATASET = "aloha_sim_transfer_cube_human"
REVISION = "8f81f044cbc65d9c1efbe5a302e8f9f4c16a86ed"
CAMERA = "observation.images.top"
JOINTS = [
    f"{side}_{joint}"
    for side in ("left", "right")
    for joint in ("waist", "shoulder", "elbow", "forearm_roll", "wrist_angle", "wrist_rotate")
]
GRIPPERS = ["left_gripper", "right_gripper"]


def _index(path: Path, key: str) -> dict[int, dict]:
    rows = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            i = int(row[key])
            if i in rows:
                raise ValueError(f"{path}: duplicate {key}={i}")
            rows[i] = row
    return rows


def _split(table, features: dict) -> dict[str, np.ndarray]:
    signals = {}
    for key in ("observation.state", "action"):
        spec = features[key]
        names = spec["names"]["motors"]
        if spec["shape"] != [14] or sorted(names) != sorted(JOINTS + GRIPPERS):
            raise ValueError(f"ALOHA: unexpected motor names or shape for {key}")
        data = np.stack(table[key].to_numpy()).astype(np.float32, copy=False)
        if data.shape != (len(table), 14):
            raise ValueError(f"ALOHA: expected 14 columns for {key}, got {data.shape}")
        # Do not clip grippers: real values sometimes exceed the nominal range.
        signals[f"{key}.joint_position"] = data[:, [names.index(n) for n in JOINTS]]
        signals[f"{key}.gripper"] = data[:, [names.index(n) for n in GRIPPERS]]

    # Preserve numeric simulator-side fields when a snapshot exports them.
    # These fields are the authoritative fourth-layer source. Video inference
    # must not be used as a substitute when a field is absent.
    fixed = {"episode_index", "frame_index", "timestamp", "index", "task_index"}
    for key, spec in features.items():
        if key in fixed or key in ("observation.state", "action") or key.startswith("observation.images."):
            continue
        if key not in table.column_names or spec.get("dtype") == "video":
            continue
        try:
            values = table[key].to_numpy()
            data = np.asarray(values) if np.asarray(values).dtype.kind != "O" else np.stack(values)
        except (TypeError, ValueError):
            continue
        if len(data) != len(table) or data.ndim not in (1, 2) or data.dtype.kind not in "buif":
            continue
        if not np.isfinite(data).all():
            continue
        lower = key.lower()
        if key == "next.done":
            name = "simulator.done"
        elif "object" in lower and "pose" in lower:
            name = "simulator.object_pose"
        elif "contact" in lower:
            name = "simulator.contact"
        elif "collision" in lower:
            name = "simulator.collision"
        elif "success" in lower:
            name = "simulator.success"
        elif "reward" in lower:
            name = "simulator.reward"
        else:
            name = "simulator." + key.replace(".", "_")
        signals[name] = data.astype(np.float32 if data.dtype.kind != "b" else bool, copy=False)
    return signals


def load(path: Path) -> Iterable[Episode]:
    """Read the episodes physically present in a partial or complete v2.1 snapshot."""
    path = Path(path)
    info = json.loads((path / "meta/info.json").read_text(encoding="utf-8"))
    if info["codebase_version"] != "v2.1" or info["robot_type"] != "aloha":
        raise ValueError("expected ALOHA Sim Transfer Cube Human in LeRobot v2.1")
    features = info["features"]
    fps = float(info["fps"])
    if not 0 < fps < float("inf") or features[CAMERA]["dtype"] != "video":
        raise ValueError("ALOHA: invalid frame rate or camera declaration")
    tasks = _index(path / "meta/tasks.jsonl", "task_index")
    index = _index(path / "meta/episodes.jsonl", "episode_index")
    files = sorted((path / "data").glob("chunk-*/episode_*.parquet"))
    if not files:
        raise FileNotFoundError(f"no ALOHA episode parquet found in {path / 'data'}")
    seen = set()
    for source in files:
        i = int(source.stem.removeprefix("episode_"))
        if i not in index or i in seen:
            raise ValueError(f"{source}: unknown or repeated episode {i}")
        seen.add(i)
        table = pq.ParquetFile(source).read()
        n = len(table)
        if n == 0 or n != index[i]["length"] or not np.all(table["episode_index"].to_numpy() == i):
            raise ValueError(f"{source}: episode ID or length mismatch")
        if not np.array_equal(table["frame_index"].to_numpy(), np.arange(n)):
            raise ValueError(f"{source}: discontinuous frame_index")
        task_ids = np.unique(table["task_index"].to_numpy())
        if len(task_ids) != 1 or task_ids[0] not in tasks:
            raise ValueError(f"{source}: invalid task_index")
        task = tasks[int(task_ids[0])]["task"]
        if task not in index[i]["tasks"]:
            raise ValueError(f"{source}: task label mismatch")
        video = path / "videos" / source.parent.name / CAMERA / f"{source.stem}.mp4"
        if not video.is_file():
            raise FileNotFoundError(video)
        yield Episode(
            kind="sim",
            dataset=DATASET,
            key=f"ep{i:06d}",
            fps=fps,
            timestamps=table["timestamp"].to_numpy().astype(np.float64),
            task=task,
            signals=_split(table, features),
            videos={"cam_ext_0": video},
            meta={
                "source": f"lerobot/{DATASET}",
                "license": "MIT",
                "url": f"https://huggingface.co/datasets/lerobot/{DATASET}/tree/{REVISION}",
                "revision": REVISION,
                "source_episode": i,
                "source_parquet": source.relative_to(path).as_posix(),
                "source_video": video.relative_to(path).as_posix(),
                "robot_type": "aloha_sim",
                "camera_map": {"cam_ext_0": CAMERA},
                "action_space": "joint_position_absolute",
                "action_semantics": "原始仿真控制指令，双臂绝对关节位置与归一化夹爪目标。",
                "joint_names": JOINTS.copy(),
                "gripper_names": GRIPPERS.copy(),
                "joint_unit": "rad",
                "gripper_unit": "normalized",
                "gripper": {
                    "range": [0.0, 1.0],
                    "unit": "normalized",
                    "open_direction": "positive",
                },
            },
        )

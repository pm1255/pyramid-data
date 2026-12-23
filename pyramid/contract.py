"""Independent checks for Pyramid's single-episode, v3-style motion units.

Inspect serialized artifacts, including tables whose checksums may have been
regenerated. Do not import adapters, execute external code or follow metadata
paths. Video decoding and kinematic checks live in checks.py.
"""

from __future__ import annotations

import json
import math
from functools import cached_property
from pathlib import Path
from xml.etree import ElementTree

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .storage import DATA, FIXED, INDEX, META, TASKS, VIDEO, names, verify_checksums

GROUPS = (
    "structure",
    "info_json",
    "data_parquet",
    "stats_json",
    "tasks_parquet",
    "episodes_parquet",
    "task_refs",
    "cameras",
    "urdf",
    "videos",
    "coverage",
)
STATS = "meta/stats.json"
SOURCE = "meta/source.json"
IMAGE = "observation.images."
JOINT = "observation.state.joint_position"
PATH_PATTERN = "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"


class Violation(ValueError):
    """A reproducible group-level diagnostic."""


def require(ok, message):
    if not ok:
        raise Violation(message)


class Unit:
    def __init__(self, root):
        self.root = Path(root).resolve()

    def file(self, name):
        path = self.root / name
        require(
            path.resolve() == path and path.is_file(),
            f"Missing or indirect file: {name}",
        )
        return path

    @cached_property
    def info(self):
        return json.loads(self.file(META).read_bytes())

    @cached_property
    def features(self):
        return self.info["features"]

    @cached_property
    def frames(self):
        return pq.ParquetFile(self.file(DATA)).read()

    @cached_property
    def index(self):
        return pq.ParquetFile(self.file(INDEX)).read().to_pylist()

    @cached_property
    def tasks(self):
        return pq.ParquetFile(self.file(TASKS)).read().to_pylist()

    @cached_property
    def views(self):
        return {k: v for k, v in self.features.items() if v["dtype"] == "video"}

    def structure(self):
        for name in (META, DATA, INDEX, TASKS, STATS, SOURCE, "checksums.json"):
            require(self.file(name).stat().st_size, f"Empty file: {name}")
        verify_checksums(self.root)
        for folder, name in (("data", DATA), ("meta/episodes", INDEX)):
            require(
                list((self.root / folder).rglob("*.parquet")) == [self.root / name],
                f"Expected a single shard in {folder}",
            )

    def info_json(self):
        info = self.info
        require(
            info["codebase_version"] == "v3.0" and info["robot_type"].strip(),
            "Version or robot type",
        )
        require(
            info["data_path"] == PATH_PATTERN
            and info["video_path"] == (VIDEO if self.views else None),
            "Unexpected shard templates",
        )
        require(
            all(
                type(info[k]) is int and info[k] == 1
                for k in ("total_tasks", "total_chunks", "total_episodes")
            ),
            "Expected one task, chunk and episode",
        )
        require(
            type(info["total_frames"]) is int and info["total_frames"] > 0,
            "Invalid frame count",
        )
        require(
            type(info["fps"]) in (int, float)
            and math.isfinite(info["fps"])
            and info["fps"] > 0,
            "Invalid fps",
        )
        custom = info["custom"]
        src = json.loads(self.file(SOURCE).read_bytes())
        require(
            custom["profile"] in ("umi", "robot", "sim")
            and custom["profile"] == src["kind"],
            "Motion profile mismatch",
        )
        require(
            custom["has_action"] is any(k.startswith("action.") for k in self.features),
            "Action availability mismatch",
        )
        state = "observation.state.eef_pose" if src["kind"] == "umi" else JOINT
        require(
            state in self.features and set(FIXED) <= self.features.keys(),
            "Missing profile columns",
        )
        split = (
            "quarantine"
            if custom.get("quarantined") or src["metadata"].get("quarantined")
            else "train"
        )
        require(info["splits"] == {split: "0:1"}, "Wrong split")
        if split == "quarantine":
            require(
                custom.get("trainable") is False, "Quarantine must disable training"
            )

    @cached_property
    def values(self):
        return {
            k: np.stack(self.frames[k].to_numpy()) for k in self.frames.column_names
        }

    def data_parquet(self):
        table = self.frames
        require(len(table) == self.info["total_frames"], "Frame count mismatch")
        require(
            set(table.column_names) == self.features.keys() - self.views.keys()
            and len(table.column_names) == len(set(table.column_names)),
            "Undeclared or duplicate columns",
        )
        for k in table.column_names:
            spec, col = self.features[k], table[k]
            dtype = col.type.value_type if pa.types.is_list(col.type) else col.type
            expected = {"float32": pa.float32(), "int64": pa.int64()}[spec["dtype"]]
            require(dtype == expected and col.null_count == 0, f"Type or nulls: {k}")
            value = self.values[k]
            require(
                value.ndim in (1, 2) and list(value.shape[1:] or (1,)) == spec["shape"],
                f"Shape: {k}",
            )
            require(np.isfinite(value).all(), f"Non-finite: {k}")
            if k in FIXED:
                require(
                    value.ndim == 1
                    and dtype == (pa.float32() if k == "timestamp" else pa.int64()),
                    f"Index type: {k}",
                )
            if k.startswith(("observation.state.", "action.")):
                require(
                    value.ndim == 2 and value.shape[1] > 0 and dtype == pa.float32(),
                    f"Vector: {k}",
                )
            if k.startswith("valid.") or k in (
                "action_is_pad",
                "frame_valid",
                "in_valid_range",
            ):
                require(
                    dtype == pa.int64() and np.all((value == 0) | (value == 1)),
                    f"Validity mask: {k}",
                )
            labels = spec.get("names")
            axes = names(k, spec["shape"][0])
            if axes:
                require(labels == axes, f"Coordinate order: {k}")
            if labels is not None:
                require(
                    isinstance(labels, list)
                    and len(labels) == len(set(labels)) == spec["shape"][0],
                    f"Labels: {k}",
                )
        for k in ("frame_index", "index"):
            require(
                np.array_equal(self.values[k], np.arange(len(table))),
                f"Non-contiguous {k}",
            )

    def stats_json(self):
        stats = json.loads(self.file(STATS).read_bytes())
        signals = {
            k for k in self.features if k.startswith(("observation.state.", "action."))
        }
        require(
            set(stats) == signals,
            "Statistics do not cover the state and action vectors",
        )
        for k in sorted(signals):
            v = self.values[k].astype(np.float64)
            item = stats[k]
            require(item["count"] == len(v), f"Count: {k}")
            expected = {
                "min": v.min(0),
                "max": v.max(0),
                "mean": v.mean(0),
                "std": v.std(0),
            }
            quantiles = (1, 10, 50, 90, 99)
            for q, arr in zip(quantiles, np.percentile(v, quantiles, axis=0)):
                expected[f"q{q:02}"] = arr
            for field, reference in expected.items():
                actual = np.asarray(item[field], dtype=float)
                require(
                    actual.shape == reference.shape
                    and np.allclose(actual, reference, rtol=1e-6, atol=1e-8),
                    f"Statistic {field}: {k}",
                )

    def tasks_parquet(self):
        require(len(self.tasks) == 1, "Expected exactly one task")
        row = self.tasks[0]
        require(
            isinstance(row["task"], str)
            and type(row["task_index"]) is int
            and row["task_index"] == 0,
            "Task text or index",
        )

    def episodes_parquet(self):
        require(len(self.index) == 1, "Expected one episode")
        row = self.index[0]
        for k in (
            "episode_index",
            "data/chunk_index",
            "data/file_index",
            "meta/episodes/chunk_index",
            "meta/episodes/file_index",
        ):
            require(type(row[k]) is int and row[k] == 0, f"Episode pointer: {k}")
        require(row["length"] == len(self.frames), "Episode length")

    def task_refs(self):
        require(
            self.index[0]["tasks"] == [self.tasks[0]["task"]],
            "Episode task text mismatch",
        )
        for field, number in (
            ("task_index", self.tasks[0]["task_index"]),
            ("episode_index", self.index[0]["episode_index"]),
        ):
            require(
                np.all(self.values[field] == number), f"Dangling reference: {field}"
            )

    def cameras(self):
        require(self.info["total_videos"] == len(self.views), "Camera count")
        require(
            {k for k in self.features if k.startswith(IMAGE)} == self.views.keys(),
            "Camera feature keys",
        )
        for key, spec in self.views.items():
            meta = spec["info"]
            require(
                key.removeprefix(IMAGE)
                and "/" not in key
                and spec["names"] == ["channel", "height", "width"],
                f"Camera axes: {key}",
            )
            require(
                spec["shape"] == [3, meta["video.height"], meta["video.width"]]
                and all(type(s) is int and s > 0 for s in spec["shape"])
                and meta["video.channels"] == 3
                and meta["video.fps"] == self.info["fps"],
                f"Camera shape or rate: {key}",
            )

    def urdf(self):
        # Optional local robot file. Never load referenced meshes or packages.
        name = "meta/robot.urdf"
        joints = self.info["custom"].get("joint_names")
        if JOINT in self.features:
            width = self.features[JOINT]["shape"]
            require(
                self.features["action.joint_position"]["shape"] == width,
                "Joint width mismatch",
            )
            if joints is not None:
                require(
                    isinstance(joints, list)
                    and len(set(joints)) == len(joints) == width[0]
                    and all(isinstance(j, str) and j.strip() for j in joints),
                    "Joint order or names",
                )
        if not (self.root / name).exists():
            return "absent"
        file = self.file(name)
        require(file.stat().st_size <= 4 * 1024**2, "URDF size")
        xml = file.read_text(encoding="utf-8")
        require("<!DOCTYPE" not in xml and "<!ENTITY" not in xml, "URDF declarations")
        robot = ElementTree.fromstring(xml)
        require(robot.tag == "robot" and robot.get("name"), "Missing robot")
        links = [link.attrib["name"] for link in robot.findall("link")]
        require(links and len(links) == len(set(links)), "Duplicate or missing links")
        movable = set()
        declared = set()
        for node in robot.findall("joint"):
            key = node.attrib["name"]
            require(key and key not in declared, "Duplicate URDF joint")
            declared.add(key)
            parent, child = (node.find(k).attrib["link"] for k in ("parent", "child"))
            require(
                parent in links and child in links and parent != child,
                f"URDF links: {key}",
            )
            if node.attrib["type"] != "fixed":
                movable.add(key)
        if JOINT in self.features:
            require(joints and set(joints) <= movable, "Missing actuated joint in URDF")
        return "present"

    def videos(self):
        paths = {
            v.relative_to(self.root).as_posix()
            for v in (self.root / "videos").rglob("*.mp4")
        }
        expected = {
            VIDEO.format(video_key=k, chunk_index=0, file_index=0): k
            for k in self.views
        }
        require(paths == expected.keys(), "Unexpected or missing video files")
        for name, key in expected.items():
            with av.open(str(self.file(name)), format="mp4") as container:
                require(len(container.streams.video) == 1, f"Video streams: {key}")
                stream = container.streams.video[0]
                meta = self.views[key]["info"]
                codec = stream.codec_context
                require(
                    [3, codec.height, codec.width] == self.views[key]["shape"],
                    f"Video dimensions: {key}",
                )
                fmt = {"libdav1d": "av1", "libaom-av1": "av1"}.get(
                    codec.name, codec.name
                )
                require(
                    fmt == meta["video.codec"]
                    and codec.pix_fmt == meta["video.pix_fmt"]
                    and bool(container.streams.audio) == meta["has_audio"],
                    f"Encoding: {key}",
                )
                require(
                    not stream.frames or stream.frames == len(self.frames),
                    f"Video length: {key}",
                )
                if stream.average_rate:
                    require(
                        math.isclose(
                            float(stream.average_rate), self.info["fps"], rel_tol=0.01
                        ),
                        f"Frame rate: {key}",
                    )

    def coverage(self):
        row = self.index[0]
        require(
            row["dataset_from_index"] == 0
            and row["dataset_to_index"] == len(self.frames),
            "Frame range",
        )
        columns = {k for k in row if k.startswith("videos/")}
        for key in self.views:
            prefix = f"videos/{key}/"
            for field in (
                "chunk_index",
                "file_index",
                "from_timestamp",
                "to_timestamp",
            ):
                columns.remove(prefix + field)
            end = float(self.values["timestamp"][-1]) + 1 / self.info["fps"]
            require(
                row[prefix + "chunk_index"] == row[prefix + "file_index"] == 0
                and row[prefix + "from_timestamp"] == 0
                and math.isclose(row[prefix + "to_timestamp"], end, abs_tol=1e-4),
                f"Video range: {key}",
            )
        require(not columns, "Unexpected camera pointers")


def inspect_contract(root):
    """Return one diagnostic per failing group, even for a partial unit."""
    unit = Unit(root)
    findings = []
    urdf = "unchecked"
    for group in GROUPS:
        try:
            result = getattr(unit, group)()
            if group == "urdf":
                urdf = result
        except (
            ValueError,
            TypeError,
            AttributeError,
            IndexError,
            KeyError,
            OverflowError,
            OSError,
            RuntimeError,
            ElementTree.ParseError,
            av.error.FFmpegError,
        ) as exc:
            findings.append(
                dict(
                    group=group,
                    code=group + ".invalid",
                    level="fail",
                    message=str(exc)
                    if isinstance(exc, Violation)
                    else type(exc).__name__,
                )
            )
    return dict(
        engine="pyramid-v3-unit/1",
        checked_groups=list(GROUPS),
        urdf=urdf,
        findings=findings,
        compliant=not findings,
        n_fail=len(findings),
        n_warn=0,
    )

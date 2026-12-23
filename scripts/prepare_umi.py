"""Prepare an offline HiFi / Hy / FastUMI catalog ZIP for the UMI adapter."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

import numpy as np

from pyramid import umi

PROFILES = {"hifi": umi.HIFI, "hy": umi.HY, "fastumi": umi.FAST}
MEMBER = re.compile(
    r"(?:[^/]+/)?catalog_samples/hh_(hifi|hy|fastumi)/([0-9a-f]{10})/"
    r"episode_([0-9]{6})/source\.json"
)
COLUMNS = {
    umi.STATE,
    umi.GRIP,
    umi.ACTION,
    umi.TARGET,
    "timestamp",
    "frame_index",
    "episode_index",
    "index",
    "task_index",
    "valid.frame",
    "valid.state",
    "valid.action",
    "action_is_pad",
    "frame_valid",
    "in_valid_range",
}
SOURCE_KEYS = {
    "dataset",
    "robot_type",
    "state_layout",
    "action_layout",
    "table",
    "task_dir",
    "subset",
    "converter",
    "codebase_version",
}
EEF_KEYS = {
    "base_transform_A",
    "cross_episode_note",
    "cross_episode_pose_not_comparable",
    "data_quality_note",
    "euler_convention_is_inference",
    "euler_convention_note",
    "euler_convention_used",
    "frame_kind",
    "frame_note",
    "gram_schmidt_applied",
    "gram_schmidt_note",
    "median_quaternion_norm",
    "position_unit",
    "quat_order",
    "quat_order_source",
    "quat_sign_convention",
    "quat_sign_flips_applied",
    "rot6d_orthonormality_max_dev",
    "rot6d_roundtrip_max_err",
    "rotation_representation_source",
    "rows_vs_cols_note",
    "tcp_offset_B",
    "unverified_reason",
    "verdict",
    "world_axes_note",
    "world_up_axis",
    "yaw_is_episode_initial_heading",
    "yaw_note",
}
LAYOUT_KEYS = {
    "feature",
    "order",
    "per_side",
    "rotation_6d_layout",
    "gripper_unit",
    "invalid_policy",
    "type",
    "shift_policy",
}
MIB = 1024**2


def subset(obj, keys):
    return {k: v for k, v in obj.items() if k in keys}


def check_metadata(value):
    """Fail closed on obvious paths and credential markers. Free text still needs review."""
    if isinstance(value, dict):
        for key, item in value.items():
            if re.search(r"password|credential|token|secret|api[_-]?key", key, re.I):
                raise ValueError("Sensitive metadata key")
            check_metadata(item)
    elif isinstance(value, list):
        for item in value:
            check_metadata(item)
    elif isinstance(value, str) and re.search(
        r"://|\\|(?:^|\s)(?:/\w|~/)|(?:^|/)\.\.(?:/|$)|"
        r"\b(?:password|token|api[_-]?key|secret)\s*[:=]|\bbearer\s+",
        value,
        re.I,
    ):
        raise ValueError("Possible private location or credential in metadata")


def project(item, profile, index, member, digest):
    info, ep = item["info"], item["episode"]
    custom = info["custom"]
    source = custom["source"]
    if "standardization" in item or "coordinate_conversion" in info:
        raise ValueError("Refusing an already transformed export")
    if source.get("synthetic") or umi.PROFILES.get(info["robot_type"]) != profile:
        raise ValueError("Source does not match the catalog family")
    if "dataset" in source and source["dataset"].split(" ")[0] != profile.repo:
        raise ValueError("Unexpected dataset identifier")
    if ep["episode_index"] != index or not isinstance(ep["tasks"], list):
        raise ValueError("Unexpected episode index or tasks")
    n = ep["length"]
    if type(n) is not int or n <= 0 or not all(isinstance(t, str) for t in ep["tasks"]):
        raise ValueError("Invalid episode length or task labels")
    if not math.isfinite(info["fps"]) or info["fps"] <= 0:
        raise ValueError("Invalid frame rate")
    data = subset(item["data"], COLUMNS)
    if "timestamp" not in data or umi.STATE not in data:
        raise ValueError("Missing timestamps or state")
    for key, values in data.items():
        column = np.asarray(values)
        if (
            column.ndim not in (1, 2)
            or len(column) != n
            or column.dtype.kind not in "biuf"
            or not np.isfinite(column).all()
        ):
            raise ValueError(f"Invalid numeric column: {key}")
    source = subset(source, SOURCE_KEYS)
    for layout in ("state_layout", "action_layout"):
        if layout in source:
            source[layout] = subset(source[layout], LAYOUT_KEYS)
    selected = {
        "unit": item["unit"].rsplit("/umi/", 1)[-1],
        "episode": {k: ep[k] for k in ("length", "tasks", "episode_index")},
        "info": {
            **{k: info[k] for k in ("codebase_version", "fps", "robot_type")},
            "features": {k: subset(info["features"][k], {"dtype", "shape", "names"}) for k in data},
            "custom": {
                "action_space": custom["action_space"],
                "gripper": subset(custom["gripper"], {"range", "open_direction", "unit"}),
                "eef": subset(custom["eef"], EEF_KEYS),
                "source": source,
            },
        },
    }
    if not selected["unit"]:
        raise ValueError("Missing source unit")
    check_metadata(selected)
    check_metadata(member)
    selected["data"] = data
    selected["provenance"] = {"member": member, "member_sha256": digest}
    return selected


def process(archive, directory, check, max_mib):
    def output(name, data):
        path = directory / name
        if check:
            if (
                path.is_symlink()
                or not path.is_file()
                or path.stat().st_size != len(data)
                or path.read_bytes() != data
            ):
                raise ValueError(f"Missing or changed output: {name}")
        else:
            path.write_bytes(data)

    rows, seen = [], set()
    total = 0
    check_metadata(archive.name)
    with archive.open("rb") as stream, ZipFile(stream) as z:
        for entry in sorted(z.infolist(), key=lambda e: e.filename):
            match = MEMBER.fullmatch(entry.filename)
            if not match:
                continue
            family, unit_id, ep = match.groups()
            profile = PROFILES[family]
            name = f"{family}-{unit_id}-{ep}.json"
            if name in seen:
                raise ValueError(f"Duplicate sample: {name}")
            seen.add(name)
            total += entry.file_size
            if entry.file_size > 32 * MIB or total > max_mib * MIB:
                raise ValueError("UMI member or combined uncompressed size exceeds limit")
            raw = z.read(entry)
            item = project(
                json.loads(raw), profile, int(ep), entry.filename, hashlib.sha256(raw).hexdigest()
            )
            data = (
                json.dumps(item, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"
            ).encode()
            output(name, data)
            rows.append(
                {
                    "file": name,
                    "sha256": hashlib.sha256(data).hexdigest(),
                    **item["provenance"],
                    "url": umi.HF + profile.repo,
                    "upstream_license": profile.license,
                    "frames": item["episode"]["length"],
                }
            )
        if not rows:
            raise ValueError("No matching UMI exports")
        stream.seek(0)
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    manifest = {"archive": archive.name, "archive_sha256": digest, "samples": rows}
    output("manifest.json", (json.dumps(manifest, indent=2) + "\n").encode())
    # Check the actual adapter, including source, poses, masks and duplicate episode keys.
    for _ in umi.load(directory):
        pass
    return manifest


def prepare(archive, dest, *, check=False, max_mib=512):
    archive, dest = Path(archive), Path(dest)
    if dest.is_symlink():
        raise ValueError("Refusing a symlink destination")
    if check:
        return process(archive, dest, True, max_mib)
    if dest.exists():
        raise FileExistsError("Use a fresh destination or --check")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as temp:
        directory = Path(temp) / "samples"
        directory.mkdir(mode=0o700)
        report = process(archive, directory, False, max_mib)
        directory.rename(dest)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--dest", type=Path, default=Path("sources/umi"))
    parser.add_argument("--check", action="store_true", help="Verify existing outputs read-only")
    parser.add_argument("--max-mib", type=int, default=512, help="Total selected uncompressed MiB")
    args = parser.parse_args()
    try:
        samples = prepare(args.archive, args.dest, check=args.check, max_mib=args.max_mib)[
            "samples"
        ]
    except (BadZipFile, OSError, KeyError, ValueError, TypeError, RuntimeError) as exc:
        parser.error(str(exc))
    print(
        f"{'Verified' if args.check else 'Prepared'} {len(samples)} episodes, "
        f"{sum(row['frames'] for row in samples)} frames"
    )

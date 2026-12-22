"""UMI adapters for episode JSON exports. No external poses are inferred.

The only verified mapping is the direction of the tool's LOCAL axes.
Positions, origins, world frames, gripper values and validity masks stay native.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
from zipfile import ZipFile

import numpy as np
from scipy.spatial.transform import Rotation

from .model import Episode

STATE, ACTION = "observation.state.eef_pose", "action.eef_pose"
GRIP, TARGET = "observation.state.gripper", "action.gripper"
XYZQ = ("x", "y", "z", "qx", "qy", "qz", "qw")
HF = "https://huggingface.co/datasets/"
GEN_DOC = "https://docs.genrobot.ai/zh/products/das-finger"
HY_DOC = "https://github.com/Tencent-Hunyuan/Hy-Embodied-0.5-VLA#-coordinate-system"
UNIFIED_AXES = "+X 指尖方向，+Y 设备左侧，+Z 上方"
HY_C = ((0, 1, 0), (0, 0, 1), (1, 0, 0))
IDENTITY = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
SYNTHETIC_HY = "Synthetic-UMI"


@dataclass(frozen=True)
class Profile:
    name: str
    repo: str
    license: str
    matrix: tuple | None
    origin: str
    reference: str
    note: str
    evidence: str = ""


HIFI = Profile(
    "HiFi-UMI-2K",
    "simple-world-lab/HiFi-UMI-2K",
    "CC-BY-4.0",
    IDENTITY,
    "指尖",
    "该次录制的共享世界系，原点任意",
    "依据发布方左右手局部定义，保留导出时的四元数。未复核上游 6D 旋转解码与实物标定。",
)
HY = Profile(
    "Hy-UMI",
    "tencent/Hy-Embodied-0.5-VLA-Data",
    "CC-BY-4.0",
    HY_C,
    "原记录点，与指尖的偏移未知",
    "该采集站的动捕世界系",
    "原 +Z、+X、+Y 分别对应指尖、左侧、上方。仅换局部轴，保留各站世界系。",
    HY_DOC,
)
FAST = Profile(
    "FastUMI-100K",
    "IPEC-COMMUNITY/FastUMI_100k_lerobot",
    "Apache-2.0",
    None,
    "原记录点，物理位置未核实",
    "每只手相对各自首帧，双手无已知公共原点",
    "上游欧拉角顺序为推断。单个右手样例的投影估计不能验证双手局部轴，保留原值。",
)
GEN = Profile(
    "GenRobot-500h",
    "",
    "unknown",
    None,
    "设备手册描述相机光心，当前话题对应关系未核实",
    "导出记录的共享世界系",
    "记录话题与设备说明的对应关系待核对。保留原轴和世界增量，不据此推断指尖位置。",
    GEN_DOC,
)
PROFILES = {
    "simpleai_umi4": HIFI,
    "umi_handheld_bimanual": HY,
    "fastumi_single": FAST,
    "fastumi_dual": FAST,
    "das_finger_bimanual": GEN,
}


def _validate_source(info, unit):
    custom = info.get("custom", {})
    source = custom.get("source", {})
    profile = PROFILES.get(info.get("robot_type"))
    if profile is None:
        raise ValueError(
            "Unknown UMI robot_type. Cannot establish pose layout or axes."
        )
    if profile is GEN:
        details = info.get("finger_export", {})
        if (
            details.get("action_frame") != "shared_world"
            or details.get("state_frame") != "shared_world"
        ):
            raise ValueError(
                "GenRobot state and delta must use the same shared world frame"
            )
        return profile
    eef = custom.get("eef", {})
    if eef.get("quat_order") != "xyzw" or eef.get("position_unit", "m") != "m":
        raise ValueError("Expected UMI XYZ in metres and quaternion xyzw")
    if custom.get("action_space") != "eef_pose_absolute":
        raise ValueError("Expected absolute UMI EEF action")
    if profile is HIFI:
        if (
            "hifi_umi_2k" not in Path(unit).parts
            or source.get("robot_type") != "simpleai_umi_4.0"
            or source.get("state_layout", {}).get("rotation_6d_layout")
            != "first_two_rows"
        ):
            raise ValueError("HiFi source or rotation layout is not established")
    elif source.get("dataset", "").split(" ")[0] != profile.repo:
        raise ValueError("UMI source does not match the dataset profile")
    return profile


def _columns(info, data, n, profile):
    """Only act on an explicit named layout, never on dimensionality alone."""

    def take(key, names):
        spec = info["features"].get(key, {})
        x = np.asarray(data.get(key), dtype=float)
        if (
            spec.get("names") != names
            or spec.get("shape") != [len(names)]
            or x.shape != (n, len(names))
        ):
            raise ValueError(f"{key}: unexpected layout, order or length")
        return x

    hands = [""] if info["robot_type"] == "fastumi_single" else ["left_", "right_"]
    names = [side + dim for side in hands for dim in XYZQ]
    grippers = [side + "gripper" for side in hands]
    out = {}
    if profile is GEN:
        layout = ["vio_" + dim for dim in XYZQ]
        layout += [side + dim for side in hands for dim in (*XYZQ, "gripper_m")]
        state = take("observation.state", layout)
        out["observation.state.head_pose"] = state[:, :7]
        out[STATE], out[GRIP] = (
            np.c_[state[:, 7:14], state[:, 15:22]],
            state[:, [14, 22]],
        )
        if "action" in data:
            delta = take(
                "action",
                [side + "d" + dim for side in hands for dim in (*XYZQ, "gripper_m")],
            )
            out[ACTION], out[TARGET] = (
                np.c_[delta[:, :7], delta[:, 8:15]],
                delta[:, [7, 15]],
            )
    else:
        out[STATE] = take(STATE, names)
        for k in (ACTION, GRIP, TARGET):
            if k in data:
                out[k] = take(k, names if k == ACTION else grippers)

    for key in (
        "valid.frame",
        "valid.state",
        "valid.action",
        "action_is_pad",
        "frame_valid",
        "in_valid_range",
    ):
        if key in data:
            raw = np.asarray(data[key])
            if raw.shape != (n,) or not np.isin(raw, [0, 1]).all():
                raise ValueError(f"Malformed mask: {key}")
            out[key] = raw.astype(bool)
    active = np.ones(n, dtype=bool)
    for key in ("frame_valid", "in_valid_range"):
        if key in out:
            active &= out[key]
    out.setdefault("valid.frame", active)
    out.setdefault("valid.state", out["valid.frame"].copy())
    if ACTION in out:
        out.setdefault(
            "valid.action",
            ~out["action_is_pad"]
            if "action_is_pad" in out
            else out["valid.frame"].copy(),
        )
    return out


def _mask(signals, field):
    enabled = (
        signals["valid.frame"]
        & signals["valid.state" if field == STATE else "valid.action"]
    )
    if field == ACTION and "action_is_pad" in signals:
        enabled &= ~signals["action_is_pad"]
    return enabled


def rotate_pose(poses, C, enabled):
    """Apply R_new = R_old @ C to each valid xyzw quaternion.

    Keep quaternion signs and magnitudes, including the identity mapping.
    Measure inverse error from the actual output, over both hands.
    """
    c = np.asarray(C, dtype=float)
    if (
        c.shape != (3, 3)
        or not np.allclose(c.T @ c, np.eye(3), rtol=0, atol=1e-9)
        or np.linalg.det(c) <= 0
    ):
        raise ValueError("Tool axis mapping must be a proper rotation")
    out = np.array(poses, dtype=float, copy=True, order="C")
    if out.ndim != 2 or out.shape[1] not in (7, 14):
        raise ValueError("Expected (T,7) or (T,14) poses")
    valid = np.asarray(enabled, dtype=bool)
    if valid.shape != (len(out),):
        raise ValueError("One validity bit is required per frame")
    if not valid.any():
        return out, None
    hands = out.reshape(len(out), -1, 7)
    q = hands[valid, :, 3:].reshape(-1, 4)
    if not np.isfinite(q).all() or np.any(
        np.abs(np.linalg.norm(q, axis=1) - 1.0) > 1e-3
    ):
        raise ValueError("Invalid quaternion in an enabled frame")
    # Hamilton product q_xyzw * q_C. No implicit normalization of source records.
    v, w = q[:, :3], q[:, 3:4]
    # Canonicalize only the fixed map, so C.T uses its conjugate for
    # the 120-degree cyclic permutation. The source series keeps its signs.
    qc = Rotation.from_matrix(c).as_quat(canonical=True)
    rotated = np.c_[
        qc[3] * v + w * qc[:3] + np.cross(v, qc[:3]),
        w * qc[3] - np.sum(v * qc[:3], axis=1, keepdims=True),
    ]
    hands[valid, :, 3:] = rotated.reshape(valid.sum(), -1, 4)
    restored = Rotation.from_quat(
        hands[valid, :, 3:].reshape(-1, 4)
    ) * Rotation.from_matrix(c.T)
    err = (restored * Rotation.from_quat(q).inv()).magnitude()
    return out, float(np.rad2deg(err.max()))


def audit_actions(signals, semantics):
    """Compare EEF only. The independent Hy gripper command is *not* a shifted state."""
    empty = {
        "status": "not_tested",
        "pairs": 0,
        "position_max_m": None,
        "rotation_max_deg": None,
    }
    if ACTION not in signals:
        return empty
    valid = _mask(signals, STATE)
    pairs = valid[:-1] & valid[1:] & _mask(signals, ACTION)[:-1]
    if not pairs.any():
        return empty
    s, a = signals[STATE], signals[ACTION]
    before, after, target = [v[pairs].reshape(-1, 7) for v in (s[:-1], s[1:], a[:-1])]
    if not all(
        np.isfinite(v).all() and (np.linalg.norm(v[:, 3:], axis=1) > 0).all()
        for v in (before, after, target)
    ):
        return dict(empty, status="failed", pairs=int(pairs.sum()))
    p, r = after[:, :3].copy(), Rotation.from_quat(after[:, 3:])
    if semantics == "world_delta":
        p -= before[:, :3]
        r = r * Rotation.from_quat(before[:, 3:]).inv()
    elif semantics != "absolute_next_pose":
        raise ValueError("Unknown action space")
    delta = Rotation.from_quat(target[:, 3:]).inv() * r
    dist = float(np.linalg.norm(p - target[:, :3], axis=1).max())
    angle = float(np.rad2deg(delta.magnitude().max()))
    return {
        "status": "passed" if dist < 0.001 and angle < 0.1 else "failed",
        "pairs": int(pairs.sum()),
        "position_max_m": dist,
        "rotation_max_deg": angle,
    }


def _episode(item, name, checksum):
    if "standardization" in item or "coordinate_conversion" in item["info"]:
        raise ValueError("Refusing a second coordinate conversion")
    info, data, episode = item["info"], item["data"], item["episode"]
    unit = item["unit"].split("/umi/")[-1]
    profile = _validate_source(info, unit)
    synthetic = info.get("custom", {}).get("source", {}).get("synthetic", False)
    if not isinstance(synthetic, bool) or (synthetic and profile is not HY):
        raise ValueError(
            "The synthetic fixture requires a Hy-compatible layout and boolean flag"
        )
    n, idx = int(episode["length"]), int(episode["episode_index"])
    if n <= 0 or idx < 0 or not np.array_equal(data["episode_index"], np.full(n, idx)):
        raise ValueError("Expected exactly one nonempty source episode")
    if not np.array_equal(data["frame_index"], np.arange(n)):
        raise ValueError("Frame indices must be consecutive from zero")
    times = np.asarray(data["timestamp"], dtype=float)
    if times.shape != (n,):
        raise ValueError("Timestamp length mismatch")
    signals = _columns(info, data, n, profile)
    semantics = "world_delta" if profile is GEN else "absolute_next_pose"
    original_audit = audit_actions(signals, semantics)
    errors = []
    if profile.matrix is not None:
        for k in (STATE, ACTION):
            if k not in signals or (k == ACTION and semantics == "world_delta"):
                continue
            signals[k], error = rotate_pose(
                signals[k], profile.matrix, _mask(signals, k)
            )
            if error is not None:
                errors.append(error)
    converted_audit = audit_actions(signals, semantics)
    verified = (
        profile.matrix is not None and bool(errors) and _mask(signals, STATE).any()
    )
    url = HF + profile.repo if profile.repo else GEN_DOC
    frame = {
        "status": "verified" if verified else "unverified",
        "scope": "tool_axes_only",
        "axes": UNIFIED_AXES if verified else "原始轴未核实",
        "origin": profile.origin,
        "reference": profile.reference,
        "note": profile.note,
        "quaternion_order": "xyzw",
        "position_unit": "m",
        "C": np.asarray(profile.matrix).tolist()
        if profile.matrix is not None
        else None,
        "roundtrip_deg": max(errors, default=None),
        "evidence": profile.evidence or url,
        "world_aligned": False,
        "origin_shifted": False,
        "upstream_status": info.get("custom", {})
        .get("eef", {})
        .get("verdict", "unknown"),
    }
    action = ACTION in signals
    grip_semantics = {GEN: "world_gap_delta", HY: "source_command"}.get(
        profile, "next_state"
    )
    meta = {
        "source": name,
        "source_sha256": checksum,
        "source_episode_index": idx,
        "source_unit": unit,
        "url": url,
        "license": profile.license,
        "action_space": (
            "eef_pose_delta_world" if profile is GEN else "eef_pose_absolute"
        )
        if action
        else "none",
        "action_semantics": semantics if action else "none",
        "action_audit": converted_audit,
        "source_action_audit": original_audit,
        "gripper": info.get("custom", {}).get(
            "gripper", {"unit": "m", "open_direction": "positive"}
        ),
        "gripper_action_semantics": grip_semantics if TARGET in signals else "none",
        "source_masks": sorted(k for k in data if "valid" in k or k == "action_is_pad"),
        "frame": frame,
        "hands": ["single"] if signals[STATE].shape[1] == 7 else ["left", "right"],
        "source_provenance": item.get("provenance", {}),
    }
    unit_id = hashlib.sha256(unit.encode()).hexdigest()[:10]
    if synthetic:
        # Keep the tested tool basis and gripper semantics but separate generated
        # data from its schema reference and from the source data license.
        meta.update(
            synthetic=True, url="", license="synthetic", schema_profile=profile.name
        )
        frame.update(
            reference="合成双手共享坐标系",
            origin="合成工具记录点",
            note="程序生成的双手运动。仅使用 Hy-UMI 的坐标约定。",
        )
    tasks = [t for t in episode.get("tasks", []) if t and t != "__UNKNOWN__"]
    return Episode(
        kind="umi",
        dataset=SYNTHETIC_HY if synthetic else profile.name,
        key=f"{unit_id}-ep{idx:06d}",
        fps=float(info["fps"]),
        timestamps=times,
        task=" / ".join(tasks),
        signals=signals,
        videos={},
        meta=meta,
    )


def _sources(path):
    if path.is_file() and path.suffix.lower() == ".zip":
        with ZipFile(path) as archive:
            for entry in sorted(archive.infolist(), key=lambda e: e.filename):
                if re.fullmatch(
                    r"[^/]+/catalog_samples/hh_(fastumi|genrobot|hifi|hy)/[0-9a-f]{10}/episode_\d{6}/source.json",
                    entry.filename,
                ):
                    if entry.file_size > 32 * 1024**2:
                        raise ValueError("UMI sample exceeds 32 MiB")
                    yield entry.filename, archive.read(entry), None
    elif path.is_file():
        yield path.name, path.read_bytes(), None
    elif path.is_dir():
        manifest = path / "manifest.json"
        if manifest.exists() and "samples" in (
            index := json.loads(manifest.read_bytes())
        ):
            for row in index["samples"]:
                if Path(row["file"]).name != row["file"] or not row["file"].endswith(
                    ".json"
                ):
                    raise ValueError("Invalid sample filename in UMI manifest")
                yield row["file"], (path / row["file"]).read_bytes(), row["sha256"]
        else:
            files = sorted(path.rglob("source.json")) or sorted(path.glob("*.json"))
            for f in files:
                if f.name != "manifest.json":
                    yield str(f.relative_to(path)), f.read_bytes(), None
    else:
        raise FileNotFoundError(path)


def load(path: Path) -> Iterable[Episode]:
    """Read an export directory, a single source.json, or the original archive."""
    seen = set()
    for name, raw, expected in _sources(Path(path)):
        digest = hashlib.sha256(raw).hexdigest()
        if expected is not None and digest != expected:
            raise ValueError(f"SHA-256 mismatch: {name}")
        episode = _episode(json.loads(raw), name, digest)
        key = (episode.dataset, episode.key)
        if key in seen:
            raise ValueError(f"Duplicate episode: {key}")
        seen.add(key)
        yield episode
    if not seen:
        raise ValueError(f"No UMI episode JSON files found in {path}")

"""Import Ego2Robot renderer output as a quarantined simulation episode.

Only reads local numeric arrays and the paired overlay. Importing this module
does not import the upstream package, execute its scripts, or change any batch.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile
from zlib import error as ZlibError

import av
import numpy as np

from . import checks, storage
from .model import Episode

UPSTREAM = "https://github.com/www-Ye/ego2robot_blog"
REFERENCE = "244a4ee02f02b2e93e94a81f27963597e0815ce6"
SIDES = ("left", "right")
MAX_BYTES = 256 * 1024**2
# Arm DOF from processors/robot_inpaint/mujoco_twin_robot.py. Finger qpos
# widths vary across morphologies and are stored separately, without padding.
DOF = {
    **dict.fromkeys(("Panda", "Kinova3", "IIWA", "Sawyer", "FR3", "xArm7"), 7),
    **dict.fromkeys(
        (
            "Jaco",
            "UR5e",
            "UR10e",
            "ViperX",
            "WidowX",
            "ARXL5",
            "Piper",
            "YAM",
            "AlohaAgilex",
            "ACone",
        ),
        6,
    ),
    "SOArm100": 5,
}


def _checked(path: Path) -> Path:
    if path.is_symlink() or not path.is_file() or not path.stat().st_size:
        raise ValueError(f"需要非空的本地普通文件 {path.name}")
    return path.resolve(strict=True)


def _archive(path: Path) -> dict[str, np.ndarray]:
    """Check container and NPY payload sizes before NumPy allocates arrays."""
    if path.stat().st_size > MAX_BYTES:
        raise ValueError("NPZ 文件超过 256 MiB")
    result = {}
    try:
        with ZipFile(path) as z:
            members = z.infolist()
            if (
                not 0 < len(members) <= 128
                or sum(f.file_size for f in members) > MAX_BYTES
            ):
                raise ValueError("NPZ 数组数量或解压体积超限")
            for info in members:
                name = info.filename
                key = name.removesuffix(".npy")
                if (
                    not re.fullmatch(r"[a-zA-Z0-9_]+\.npy", name)
                    or key in result
                    or info.flag_bits & 1
                ):
                    raise ValueError(f"非法或重复的 NPZ 成员 {name!r}")
                with z.open(info) as stream:
                    fmt = np.lib.format
                    reader = {
                        (1, 0): fmt.read_array_header_1_0,
                        (2, 0): fmt.read_array_header_2_0,
                    }.get(fmt.read_magic(stream))
                    if reader is None:
                        raise ValueError(f"不支持的 NPY 头 {key}")
                    shape, _, dtype = reader(stream)
                    if dtype.kind not in "buif" or dtype.itemsize > 8:
                        raise ValueError(
                            f"仅允许数值和布尔数组，禁止 pickle 或对象字段 {key}"
                        )
                    if (
                        len(shape) > 3
                        or any(d < 0 or d > MAX_BYTES for d in shape)
                        or stream.tell() + math.prod(shape) * dtype.itemsize
                        != info.file_size
                    ):
                        raise ValueError(f"NPY 形状与字节数不符 {key}")
                    stream.seek(0)
                    result[key] = np.load(stream, allow_pickle=False)
    except (BadZipFile, EOFError, ZlibError) as exc:
        raise ValueError(f"损坏的 NPZ 文件 {path.name}") from exc
    return result


def _video(path: Path, n: int):
    # Restrict parsing to a local movie file. Stream decoding catches truncated
    # movies whose container still advertises the original number of frames.
    with path.open("rb") as file:
        if file.read(8)[4:] != b"ftyp":
            raise ValueError("缺少 MP4 文件头")
        file.seek(0)
        with av.open(file, format="mov", options={"enable_drefs": "0"}) as container:
            if len(container.streams.video) != 1:
                raise ValueError("叠加视频应只有一条视频流")
            stream = container.streams.video[0]
            fps = float(stream.average_rate or 0)
            if not math.isfinite(fps) or fps <= 0:
                raise ValueError("缺少有效的叠加视频帧率")
            w, h = stream.codec_context.width, stream.codec_context.height
            if not 0 < w * h <= 8192 * 8192:
                raise ValueError("叠加视频分辨率无效")
            times = []
            for f in container.decode(video=0):
                if (f.width, f.height) != (w, h) or f.time is None or f.is_corrupt:
                    raise ValueError("叠加视频帧损坏、尺寸变化或缺少时间戳")
                times.append(float(f.time))
                if len(times) > n:
                    raise ValueError("叠加视频帧数多于训练数据")
            if len(times) != n or stream.frames not in (0, n):
                raise ValueError(
                    f"视频帧数与训练数据不一致，解码 {len(times)} 帧，预期 {n} 帧"
                )
    t = np.asarray(times) - times[0]
    if not np.isfinite(t).all() or (np.diff(t.astype("float32")) <= 0).any():
        raise ValueError("叠加视频时间戳无效或未严格递增")
    return t, fps, [w, h]


def _index(x, n, key):
    if (
        x is None
        or x.dtype.kind not in "iu"
        or x.shape != (n,)
        or (x < 0).any()
        or (x[1:] <= x[:-1]).any()
    ):
        raise ValueError(f"{key} 必须为逐帧非负严格递增整数")
    # The platform serializes auxiliary numeric columns in float32.
    if np.max(x) > 2**24:
        raise ValueError(f"{key} 超过平台可精确保存的整数范围")
    return x.astype(np.int64)


def _sidecar(path, files):
    path = _checked(path)
    files[path.name] = storage.digest(path)
    return _archive(path)


def _source_indices(td, root, setup, n, files):
    if "source_frame_indices" in td:
        return _index(td["source_frame_indices"], n, "source_frame_indices")
    # Legacy renderer output omitted source_frame_indices. frame_indices is the
    # rendered sequence, never a substitute for the source video mapping.
    action_dir = root / "action_processor"
    if action_dir.is_symlink():
        raise ValueError("动作目录不能是符号链接")
    index = None
    for side in SIDES:
        path = action_dir / f"actions_{side}_{setup}.npz"
        if path.exists():
            raw = _sidecar(path, files)
            ids = _index(raw.get("union_indices"), n, "union_indices")
            if index is not None and not np.array_equal(ids, index):
                raise ValueError("左右手 union_indices 不一致")
            index = ids
    if index is None:
        raise ValueError(
            "缺少 source_frame_indices 和旧版动作 union_indices，不能推断原视频帧号"
        )
    return index


def _shift(x):
    return np.concatenate([x[1:], x[-1:]], axis=0)


def _camera(root, ids, signals, files):
    """Extrinsics follow source-video indices, not rendered row numbers."""
    ext = root / "cam_extrinsics.npz"
    intr = root / "cam_intrinsics.json"
    camera = {"extrinsics": False, "intrinsics": False}
    if ext.exists():
        data = _sidecar(ext, files)
        if not {"R_w2c", "t_w2c"} <= data.keys():
            raise ValueError("外参缺少 R_w2c 或 t_w2c")
        r, t = data["R_w2c"], data["t_w2c"]
        if r.shape == (3, 3):
            r = r[None]
        if t.shape == (3,):
            t = t[None]
        if (
            r.shape[1:] not in ((3, 3), (9,))
            or t.shape[1:] not in ((3,), (3, 1))
            or len(r) != len(t)
            or (len(r) != 1 and ids[-1] >= len(r))
        ):
            raise ValueError("外参与原始视频帧号不匹配")
        ix = np.zeros_like(ids) if len(r) == 1 else ids
        r = r[ix].astype(float).reshape(-1, 3, 3)
        if not (
            np.allclose(r.transpose(0, 2, 1) @ r, np.eye(3), atol=1e-3)
            and np.allclose(np.linalg.det(r), 1, atol=1e-3)
        ):
            raise ValueError("外参旋转矩阵不是合法旋转")
        for key, x in (("R_w2c", r.reshape(-1, 9)), ("t_w2c", t[ix].reshape(-1, 3))):
            signals["observation.cam_extrinsics." + key] = x
            signals["action.cam_extrinsics." + key] = _shift(x)
        camera["extrinsics"] = True
    if intr.exists():
        _checked(intr)
        if intr.stat().st_size > 1024**2:
            raise ValueError("相机内参文件过大")
        files[intr.name] = storage.digest(intr)
        raw = json.loads(intr.read_bytes())
        if not isinstance(raw, dict) or not isinstance(raw.get("left", raw), dict):
            raise ValueError("相机内参格式无效")
        params = raw.get("left", raw)
        if not {"fx", "fy", "cx", "cy"} <= params.keys():
            raise ValueError("相机内参缺少焦距或中心")
        try:
            fx, fy, cx, cy = (float(params[k]) for k in ("fx", "fy", "cx", "cy"))
            size = [
                int(params.get("new_" + k, params.get(full, 0)))
                for k, full in (("w", "width"), ("h", "height"))
            ]
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError("相机内参字段无效") from exc
        if min(size) < 0 or not np.isfinite([fx, fy, cx, cy]).all():
            raise ValueError("相机内参或对应尺寸无效")
        if min(fx, fy) <= 0:
            raise ValueError("相机焦距无效")
        signals["observation.cam_intrinsics"] = np.tile(
            [fx, 0, cx, 0, fy, cy, 0, 0, 1], (len(ids), 1)
        )
        camera["intrinsics"] = True
        camera["intrinsic_size"] = size
    return camera


def _read_signals(td, robot, setup, root, files):
    if "valid" not in td or td["valid"].ndim != 1 or len(td["valid"]) < 2:
        raise ValueError("缺少逐帧 valid 或少于两帧")
    n = len(td["valid"])
    if not np.array_equal(
        _index(td.get("frame_indices"), n, "frame_indices"), np.arange(n)
    ):
        raise ValueError("frame_indices 与渲染顺序不一致")
    ids = _source_indices(td, root, setup, n, files)

    def array(key, dim=1):
        if key not in td:
            raise ValueError(f"缺少必需字段 {key}")
        v = td[key]
        if v.ndim == 1:
            v = v[:, None]
        if (
            v.ndim != 2
            or len(v) != n
            or not 1 <= v.shape[1] <= 32
            or (dim is not None and v.shape[1] != dim)
            or not np.isfinite(v).all()
        ):
            raise ValueError(f"{key} 维度或有限性校验失败")
        return v

    def flag(key):
        v = array(key)[:, 0]
        if not np.isin(v, [0, 1]).all():
            raise ValueError(f"{key} 不是有效的布尔标志")
        return v.astype(bool)

    def pose(pos, quat, side):
        p = array(pos + "_" + side, 3)
        q = array(quat + "_" + side, 4)
        if np.any(abs(np.linalg.norm(q.astype(float), axis=1) - 1) > 1e-3):
            raise ValueError(f"{quat}_{side} 包含非单位四元数")
        return np.column_stack([p, q])

    sides = SIDES
    if setup == "single_arm":
        # Upstream encodes the inactive arm's actual quaternion with NaNs.
        sides = tuple(
            side
            for side in SIDES
            if "actual_orixyzw_" + side in td
            and not np.isnan(td["actual_orixyzw_" + side]).all()
        )
        if len(sides) != 1:
            raise ValueError("single_arm 必须有唯一的有效手臂")
    valid = flag("valid")
    signals = {"source_frame_index": ids, "valid.frame": valid}
    state = valid.copy()
    for side in SIDES:
        signals["valid." + side] = flag("valid_" + side)
        if side in sides:
            state &= signals["valid." + side]
    for name in (
        "hand_detected_left",
        "hand_detected_right",
        "both_hands_nd",
        "is_blend",
    ):
        if name in td:
            signals["valid." + name] = flag(name)
    for key in ("coverage", "overlap_ratio"):
        if key in td:
            v = array(key)[:, 0]
            if (v < 0).any() or (key == "coverage" and (v > 1).any()):
                raise ValueError(f"{key} 超出有效范围")
            signals["observation." + key] = v
    signals["valid.state"] = state
    adjacent = np.diff(ids) == 1
    signals["valid.action"] = np.r_[state[:-1] & state[1:] & adjacent, False]
    signals["action_is_pad"] = np.arange(n) == n - 1

    def concat(read):
        return np.concatenate([read(side) for side in sides], axis=1)

    grippers = [array("actual_gripper_" + side, None) for side in sides]
    gripper_width = concat(lambda s: array("gripper_width_" + s))
    for i, side in enumerate(sides):
        if (gripper_width[:, i] < 0).any():
            raise ValueError(f"gripper_width_{side} 夹爪目标宽度不能为负")
    signals.update(
        {
            "observation.state.eef_pose": concat(
                lambda s: pose("actual_pos", "actual_orixyzw", s)
            ),
            "observation.target.eef_pose": concat(
                lambda s: pose("action_pos", "action_orixyzw", s)
            ),
            "observation.state.joint_position": concat(
                lambda s: array("actual_joints_" + s, DOF[robot])
            ),
            "observation.state.gripper_qpos": np.concatenate(grippers, axis=1),
            "observation.gripper_width": gripper_width,
            "observation.gripper_command": concat(
                lambda s: array("action_gripper_" + s)
            ),
            "observation.tracking_error": concat(
                lambda s: array("tracking_error_" + s)
            ),
            "observation.base_pose": concat(lambda s: pose("base_pos", "base_ori", s)),
        }
    )
    if any("actual_gripper_align_qpos_" + s in td for s in sides):
        signals["observation.gripper_align_qpos"] = concat(
            lambda s: array("actual_gripper_align_qpos_" + s)
        )
    for key in (
        "state.eef_pose",
        "state.joint_position",
        "state.gripper_qpos",
        "target.eef_pose",
        "gripper_width",
        "gripper_command",
    ):
        signals["action." + key.removeprefix("state.")] = _shift(
            signals["observation." + key]
        )
    camera = _camera(root, ids, signals, files)
    validation = {
        "frames": n,
        "valid_frames": int(valid.sum()),
        "valid_states": int(state.sum()),
        "valid_actions": int(signals["valid.action"].sum()),
        "invalid_ratio": float((~valid).mean()),
        "source_gaps": int((~adjacent).sum()),
        "valid_left": int(signals["valid.left"].sum()),
        "valid_right": int(signals["valid.right"].sum()),
    }
    validation["passes_invalid_ratio_gate"] = validation["invalid_ratio"] < 0.6
    return signals, list(sides), [v.shape[1] for v in grippers], validation, camera


def load(npz: Path, video: Path, task: str = "") -> Episode:
    """Read one paired simulation result and validate its in-memory unit schema."""
    if not isinstance(task, str):
        raise TypeError("任务说明必须为字符串")
    npz, video = _checked(Path(npz)), _checked(Path(video))
    match = re.fullmatch(
        r"training_data_([a-zA-Z0-9]+)_([a-zA-Z0-9_]{1,64})\.npz", npz.name
    )
    if (
        not match
        or video.name
        != "video_overlay_" + npz.stem.removeprefix("training_data_") + ".mp4"
        or npz.parent != video.parent
    ):
        raise ValueError(
            "请在同一目录提供机器人、布局和配色后缀一致的 training_data 与 video_overlay 配对文件"
        )
    robot, suffix = match.groups()
    setup, _, color = suffix.partition("_color")
    if robot not in DOF or not setup:
        raise ValueError(f"未注册的 Ego2Robot 机器人或布局 {robot} {setup}")
    files = {p.name: storage.digest(p) for p in (npz, video)}
    td = _archive(npz)
    sig, sides, grip_dims, validation, camera = _read_signals(
        td, robot, setup, npz.parent, files
    )
    try:
        t, fps, size = _video(video, validation["frames"])
    except av.FFmpegError as exc:
        raise ValueError("无法完整解码叠加视频") from exc
    camera["overlay_size"] = size
    # Setup and file digests distinguish multiple renderings of the same demo.
    key = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()[:20]
    meta = {
        "source": "Ego2Robot",
        "synthetic": True,
        "quarantined": True,
        "trainable": False,
        "url": UPSTREAM,
        "schema_reference": REFERENCE,
        "license": "unknown",
        "source_files": files,
        "demo": npz.parent.name,
        "setup": setup,
        "color": color,
        "robot_type": robot,
        "hands": list(SIDES) if len(sides) == 2 else ["single"],
        "active_sides": sides,
        "joint_unit": "rad",
        "unit_verified": True,
        "joint_names": [f"{s}_joint_{i}" for s in sides for i in range(DOF[robot])],
        "joint_name_source": "positional_indices",
        "joint_dof_per_arm": DOF[robot],
        "frame": {
            "scope": "source_world",
            "status": "declared",
            "position_unit": "m",
            "quaternion_order": "xyzw",
            "world_aligned": False,
            "tool_axes": "data X = gripper Z, data Y = -gripper X, data Z = -gripper Y",
        },
        "gripper": {
            "unit": "source_native",
            "open_direction": "unknown",
            "range": None,
            "qpos_dims": grip_dims,
        },
        "gripper_target": {
            "width_unit": "m",
            "open_direction": "positive",
            "command_encoding": "ACone_leader_qpos"
            if robot == "ACone"
            else "normalized_minus1_to_1",
        },
        "action_space": "joint_position_absolute",
        "action_semantics": "下一渲染帧的仿真状态与独立目标，末行重复且无效，非真机控制命令。",
        "timestamp_source": "overlay_pts",
        "validation": validation,
        "camera": camera,
    }
    for key_name in ("base_search_err", "base_search_time"):
        if key_name in td:
            v = td[key_name]
            if v.size != 1 or not np.isfinite(v).all():
                raise ValueError(f"{key_name} 必须为有限标量")
            meta[key_name] = float(v.item())
    ep = Episode(
        "sim",
        "Ego2Robot",
        robot + "-" + key,
        fps,
        t,
        task,
        sig,
        {"ego_view": video},
        meta,
    )
    storage.validate(ep)
    return ep


def export_unit(ep: Episode, output: Path) -> dict:
    """Write one new isolated unit and verify the serialized data and video."""
    if (ep.kind, ep.dataset) != ("sim", "Ego2Robot") or not ep.meta.get("quarantined"):
        raise ValueError("仅支持隔离的 Ego2Robot 仿真片段")
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"输出目录已经存在 {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".e2r-", dir=output.parent) as temp:
        unit = Path(temp) / "unit"
        storage.write_unit(ep, unit)
        # storage.write_unit defaults to a train split for normal conversion jobs.
        # Publish this unit under a separate split even if a consumer reads info.json alone.
        info = json.loads((unit / storage.META).read_bytes())
        info["splits"] = {"quarantine": "0:1"}
        info["custom"].update(synthetic=True, quarantined=True, trainable=False)
        storage.save(unit / storage.META, info)
        hashes = json.loads((unit / "checksums.json").read_bytes())
        hashes[storage.META] = storage.digest(unit / storage.META)
        storage.save(unit / "checksums.json", hashes)
        stored, report = checks.check(unit, persist=False)
        video = ep.videos["ego_view"]
        if (
            storage.digest(stored.videos["ego_view"])
            != ep.meta["source_files"][video.name]
        ):
            raise ValueError("导入后叠加视频内容已改变")
        for key, value in ep.signals.items():
            if not np.array_equal(stored.signals[key], value.astype("float32")):
                raise ValueError(f"落盘信号与导入不符 {key}")
        v = ep.meta["validation"]
        blocked = not v["passes_invalid_ratio_gate"] or not v["valid_actions"]
        level = "fail" if blocked else "review"
        report["checks"].append(
            dict(
                code="ego2robot_synthetic",
                label="合成来源与有效帧",
                status=level,
                detail=(
                    f"仿真合成数据，独立隔离。无效帧 {v['invalid_ratio']:.1%}，"
                    f"连续有效动作 {v['valid_actions']}，原视频跳帧 {v['source_gaps']}。"
                ),
                metrics=v,
            )
        )
        report["status"] = "fail" if blocked or report["status"] == "fail" else "review"
        storage.save(unit / "quality.json", report)
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"输出目录已经存在 {output}")
        unit.rename(output)
    return report


def main(argv=None):
    p = argparse.ArgumentParser(
        description="在新目录生成独立的 Ego2Robot 合成片段和质检报告"
    )
    p.add_argument("npz", type=Path)
    p.add_argument("video", type=Path)
    p.add_argument("--task", default="")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    ep = load(args.npz, args.video, args.task)
    report = export_unit(ep, args.output)
    print(
        json.dumps(
            {
                "id": report["id"],
                "status": report["status"],
                "validation": ep.meta["validation"],
                "output": str(args.output),
            },
            ensure_ascii=False,
        )
    )
    return 1 if report["status"] == "fail" else 0


if __name__ == "__main__":
    raise SystemExit(main())

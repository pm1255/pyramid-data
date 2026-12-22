"""Build a synchronized 250-frame Humanola reference for Ego2Robot.

Run from the project root: .venv/bin/python scripts/fetch_e2r_hands.py
Use --verify-only for an offline check, or --local-dir for an upstream snapshot.
The source contains publisher-supplied tracking, not independent mocap truth.
"""

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import av
import numpy as np
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation

REPO = "humanola-inc/egocentric-sample"
REVISION = "3c6e782911b4e82a56b288f6830d3a43bdb85d49"
SOURCE = "https://huggingface.co/datasets/" + REPO
MOVIE = "videos/chunk-000/observation.images.main_stereo_left/episode_000004.mp4"
DATA = "data/chunk-000/episode_000004.parquet"
CAMERA = "meta/camera_intrinsics.json"
EPISODES = "meta/episodes.jsonl"
SHA = {
    MOVIE: "756f05a1b3c0da578a40aaa00d430ea04f2bbc09c15cfcf05b3def5121ada483",
    DATA: "e268e027ee8c7322377dbd91ffd284ef3ff80a5f53b6c31a53d2261f1e856ac5",
    CAMERA: "6c7d67b5bae49a869eec4650d9e1d793e0a0aa530ea41f8f8abe9f85d5cc5cba",
    EPISODES: "fcb13ac198c6f630fa663bea0c9e1ce40679640d8f60a4ecbf99ce0a05c83f18",
}
VIDEO_HASH = "5c7835bfde99d618f67e400576e782b09f0a8872fbb6c5b068218537704f81e4"
HANDS_HASH = "8d644854bae84931e1e3ee71461197f176cd997ff8bb9746a5d59203109e48ef"
FPS, FRAMES, SOURCE_LENGTH = 30, 250, 2904
FILES = ("demo.mp4", "demo.npz", "demo.json")
DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "evidence/hands"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inputs(tmp, host, local_dir):
    for key, expected in SHA.items():
        path = (local_dir or tmp) / key
        if local_dir is None:
            path.parent.mkdir(parents=True, exist_ok=True)
            url = f"https://{host}/datasets/{REPO}/resolve/{REVISION}/{key}"
            limit = {MOVIE: 144662439, DATA: 7071991}.get(key, 200000)
            subprocess.run(
                [
                    "curl",
                    "-q",
                    "-fsSL",
                    "--proto",
                    "=https",
                    "--max-time",
                    "360",
                    "--max-filesize",
                    str(limit),
                    "-o",
                    str(path),
                    url,
                ],
                check=True,
            )
        if sha(path) != expected:
            raise ValueError(f"原始文件摘要不一致 {key}")
    return local_dir or tmp


def extract(root):
    meta = json.loads((root / EPISODES).read_text().splitlines()[4])
    table = pq.read_table(root / DATA)
    if not (
        len(table) == meta["length"] == SOURCE_LENGTH
        and meta["episode_index"] == 4
        and meta["tasks"] == ["slicing carrots"]
    ):
        raise ValueError("原始片段编号、长度或任务错误")
    table = table.slice(0, FRAMES)

    def column(name):
        return np.stack(table[name].to_numpy())

    def pair(name):
        return np.stack(
            [column("observation." + name + "." + side) for side in ("left", "right")], axis=1
        )

    state = column("observation.state")
    hands = np.stack([state[:, :63], state[:, 94:157]], axis=1).reshape(FRAMES, 2, 21, 3)
    if not (
        np.all(column("episode_index") == 4)
        and np.all(column("task_index") == 4)
        and np.array_equal(column("frame_index"), np.arange(FRAMES))
        and np.array_equal(hands[:, :, 0], pair("wrist_pose")[:, :, :3])
    ):
        raise ValueError("轨迹身份、帧序号或手腕坐标不符")
    intr = json.loads((root / CAMERA).read_text())["episode_000004"]["main_stereo"]["left"]
    K = np.array([[intr["fx"], 0, intr["cx"]], [0, intr["fy"], intr["cy"]], [0, 0, 1]])
    return dict(
        hands=hands,
        timestamps=column("timestamp"),
        frame_index=column("frame_index"),
        hand_present=pair("hand_present").reshape(FRAMES, 2),
        tracking_quality=column("tracking_quality").reshape(FRAMES),
        head_pose=column("observation.head_pose"),
        K=K,
        joints_cam=pair("joints_cam").reshape(FRAMES, 2, 21, 3),
        keypoints_2d=pair("keypoints_2d").reshape(FRAMES, 2, 21, 2),
    )


def checks(arrays):
    h = arrays["hands"]
    if not (
        h.shape == (FRAMES, 2, 21, 3)
        and h.dtype == np.float32
        and hashlib.sha256(h.tobytes()).hexdigest() == HANDS_HASH
        and all(np.isfinite(x).all() for x in arrays.values())
        and np.all(arrays["tracking_quality"] == 0)
        and np.all(arrays["hand_present"] == 1)
        and np.array_equal(arrays["frame_index"], np.arange(FRAMES))
        and np.array_equal(arrays["timestamps"], np.arange(FRAMES) / FPS)
    ):
        raise ValueError("必须逐帧包含原始双手坐标和连续时间戳")
    pose = arrays["head_pose"]
    # The head pose is camera-to-world. Invert the rigid transform for row vectors.
    rotations = Rotation.from_quat(pose[:, 3:]).as_matrix()
    cam = np.einsum("tij,thki->thkj", rotations, h - pose[:, None, None, :3])
    error = np.linalg.norm(cam - arrays["joints_cam"], axis=-1).max()
    if error > 1e-5 or np.any(cam[..., 2] <= 0):
        raise ValueError("世界与相机坐标交叉验证失败")
    image = cam @ arrays["K"].T
    uv = image[..., :2] / image[..., 2:]
    residual = np.linalg.norm(uv - arrays["keypoints_2d"], axis=-1)
    return dict(
        world_to_camera_max_error_m=float(error),
        source_2d_residual_median_px=float(np.median(residual)),
        source_2d_residual_p95_px=float(np.percentile(residual, 95)),
    )


def remux(path, target):
    # End immediately before the next IDR. Keep B-frame DTS/PTS order unchanged.
    with av.open(str(path)) as src, av.open(str(target), "w") as out:
        stream = src.streams.video[0]
        if stream.frames != SOURCE_LENGTH:
            raise ValueError("原始视频与标注总帧数不一致")
        dest = out.add_stream_from_template(stream)
        for i, packet in enumerate(src.demux(stream)):
            if i == FRAMES:
                if not packet.is_keyframe or packet.pts * packet.time_base * FPS != FRAMES:
                    raise ValueError("结束位置不在预期关键帧边界")
                break
            packet.stream = dest
            out.mux(packet)


def verify(root):
    meta = json.loads((root / "demo.json").read_bytes())
    path, data = root / "demo.mp4", root / "demo.npz"
    if not (
        sha(path) == meta["sha256"]
        and sha(data) == meta["data_sha256"]
        and meta["frames"] == FRAMES
        and meta["fps"] == FPS
        and meta["source"] == SOURCE
        and meta["revision"] == REVISION
        and meta["source_sha256"] == SHA
    ):
        raise ValueError("样例文件或来源摘要不符")
    with np.load(data, allow_pickle=False) as arrays:
        checks(arrays)
        timestamps = arrays["timestamps"]
    payload = hashlib.sha256()
    decoded = 0
    with av.open(str(path)) as src:
        s = src.streams.video[0]
        codec = s.codec_context
        if (codec.name, codec.width, codec.height, s.average_rate, s.frames) != (
            "h264",
            1920,
            1200,
            FPS,
            FRAMES,
        ):
            raise ValueError("视频格式错误")
        for packet in src.demux(s):
            payload.update(bytes(packet))
            for frame in packet.decode():
                if frame.is_corrupt or frame.time != timestamps[decoded]:
                    raise ValueError("视频与轨迹时间戳不一致")
                decoded += 1
    if decoded != FRAMES or payload.hexdigest() != VIDEO_HASH:
        raise ValueError("视频缺帧或原始 H.264 数据变更")
    return meta


def build(dest, host, local_dir):
    dest.mkdir(parents=True, exist_ok=True)
    if any(os.path.lexists(dest / name) for name in FILES):
        raise FileExistsError("已有样例，请使用 --verify-only 或指定新的 --output 目录")
    with TemporaryDirectory(dir=dest) as folder:
        temp = Path(folder)
        source = inputs(temp, host, local_dir)
        arrays = extract(source)
        metrics = checks(arrays)
        video, data = temp / "demo.mp4", temp / "demo.npz"
        remux(source / MOVIE, video)
        np.savez_compressed(data, **arrays)
        meta = dict(
            title="切胡萝卜",
            task="slicing carrots",
            fps=FPS,
            frames=FRAMES,
            source=SOURCE,
            revision=REVISION,
            episode_index=4,
            frame_interval=[0, FRAMES],
            credit="Humanola, Egocentric Hand-Pose Dataset — Sample Delivery, CC BY 4.0",
            license="https://creativecommons.org/licenses/by/4.0/",
            changes="First 250 frames of head stereo left, H.264 stream copy. Unmodified world joints extracted from observation.state.",
            annotation="Publisher-provided 3D hand tracking. Independent motion-capture accuracy is undocumented.",
            coordinate_frame="Episode-fixed right-handed gravity-aligned world, -Y up, horizontal orientation arbitrary",
            units="m",
            hand_order=["left", "right"],
            joint_order="0 wrist, 1–4 thumb, 5–8 index, 9–12 middle, 13–16 ring, 17–20 pinky",
            head_pose="camera to world: tx, ty, tz (m), qx, qy, qz, qw",
            camera="observation.images.main_stereo_left",
            width=1920,
            height=1200,
            source_sha256=SHA,
            sha256=sha(video),
            data_sha256=sha(data),
            checks=metrics,
        )
        (temp / "demo.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
        verify(temp)
        for name in FILES:
            os.link(temp / name, dest / name)
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--host", choices=["huggingface.co", "hf-mirror.com"], default="huggingface.co"
    )
    parser.add_argument("--local-dir", type=Path, help="上游原始目录（保留 data/videos/meta 结构）")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    result = (
        verify(args.output) if args.verify_only else build(args.output, args.host, args.local_dir)
    )
    print(result["title"], result["frames"], "frames", result["fps"], "fps", args.output)

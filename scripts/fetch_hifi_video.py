"""Attach one CC BY 4.0 HiFi head_main clip to a verified native trajectory."""

import argparse
import hashlib
import itertools
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import av
import numpy as np
import pyarrow.parquet as pq

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pyramid.annotation import driver, geometry
from pyramid.annotation.config import Settings
from pyramid.storage import DATA, digest, read_unit, slug
from scripts.fetch_hifi import PART, REPO, SHA

ROOT = Path(__file__).resolve().parents[1]

# Pinned chunk-0000/part-0000: one contiguous H.264 mdat, then the moov index.
REVISION = "a53b7b5784afdd50b2fda9195c9f724ef75ffdaf"
INDEX = "meta/episodes/chunk-000/file-000.parquet"
INDEX_SHA = "8f34934dbba0d6f325e3ac7cedb711fa74a2a6fd5671345e9dc2c1be25c8c436"
CAMERA = "observation.images.head_main"
VIDEO = f"videos/{CAMERA}/chunk-000/file-000.mp4"
LFS = "17497b55e3f0f8974ef490852081d12b77662b5cae0aed94cbe1978f7a9d6868"
SIZE, MOOV, HEAD = 7195082257, 7192560740, 1048576
HEAD_SHA = "1605c22066929cf9d55ef2f95d6c78ee60a82cb6ca970da04c8a4e126acd8c35"
MOOV_SHA = "df7f93cdaca53a1935597b9217a72bdc23f5670478e0fe8e77732e909903852b"
FPS, WIDTH, HEIGHT = 25, 640, 512


def trajectory(workspace, number):
    root = workspace.resolve()
    base = driver.source_dir(root, "merged")
    source = f"HiFi-UMI-2K/{PART}/{number}"
    rows = (json.loads(line) for line in (base / "accepted.jsonl").read_bytes().splitlines())
    matches = [row for row in rows if row.get("source_id") == source]
    if len(matches) != 1:
        raise ValueError("合并库中没有唯一的已通过轨迹")
    row = matches[0]
    unit = driver.allowed_unit(root, base, row)
    ep = read_unit(unit)
    q = json.loads((unit / "quality.json").read_bytes())
    if not (
        row["id"] == q["id"] == slug(ep) == f"umi/HiFi-UMI-2K/native-0000-{number:06}"
        and row["status"] == q["status"] == "pass"
        and row["aligned"]
        and ep.meta["frame"]["status"] == "verified"
        and any(c["code"] == "basis" and c["status"] == "pass" for c in q["checks"])
        and ep.meta["source"] == f"{REPO}/{PART}"
        and ep.meta["source_episode"] == number
        and ep.meta["source_sha256"] == SHA
        and ep.task == row["task"]
        and row["fps"] == ep.fps == FPS
        and row["n"] == len(ep.timestamps)
        and np.allclose(ep.timestamps, np.arange(row["n"]) / FPS, atol=1e-5, rtol=0)
    ):
        raise ValueError("轨迹来源、时间或坐标系质检不匹配")
    if row["n"] * WIDTH * HEIGHT > Settings().max_pixels:
        raise ValueError("超过平台默认的单片段像素预算")
    return ep, digest(unit / DATA)


def span(row, ep):
    camera = f"videos/{CAMERA}/"
    first, stop = row["dataset_from_index"], row["dataset_to_index"]
    if not (
        row["episode_index"] == ep.meta["source_episode"]
        and row["tasks"] == [ep.task]
        and row["data/chunk_index"] == row["data/file_index"] == 0
        and row[camera + "chunk_index"] == row[camera + "file_index"] == 0
        and first >= 0
        and stop - first == row["length"] == len(ep.timestamps)
        and math.isclose(row[camera + "from_timestamp"], first / FPS, abs_tol=1e-6)
        and math.isclose(row[camera + "to_timestamp"], stop / FPS, abs_tol=1e-6)
    ):
        raise ValueError("上游片段索引与数值轨迹不匹配")
    return first, stop


def fetch(host, tmp, key, interval=None):
    url = f"https://{host}/datasets/{REPO}/resolve/{REVISION}/{PART}/{key}"
    dest, headers = tmp / "response", tmp / "headers"
    cmd = ["curl", "-q", "-fsSL", "--proto", "=https", "--max-time", "120"]
    limit = 3000000
    if interval:
        start, end = interval
        limit = end - start
        if not (0 <= start < end <= SIZE and limit <= 64 * 1024**2):
            raise ValueError("请求范围无效或超过 64 MiB")
        cmd.extend(["--range", f"{start}-{end - 1}"])
        url += f"?part={start}-{end - 1}"
    subprocess.run(
        [*cmd, "--max-filesize", str(limit), "-D", str(headers), "-o", str(dest), url], check=True
    )
    if interval:
        check_headers(headers.read_text(), start, end, dest.stat().st_size)
    elif digest(dest) != INDEX_SHA:
        raise ValueError("上游片段索引摘要不一致")
    return dest


def check_headers(raw, start, end, size):
    lines = raw.lower().splitlines()
    statuses = [i for i, line in enumerate(lines) if line.startswith("http/")]
    if not (
        statuses
        and lines[statuses[-1]].split()[1:2] == ["206"]
        and size == end - start
        and f"content-range: bytes {start}-{end - 1}/{SIZE}" in lines[statuses[-1] :]
        and f"x-repo-commit: {REVISION}" in lines
        and f'x-linked-etag: "{LFS}"' in lines
    ):
        raise ValueError("服务器未按指定版本和字节范围返回视频")


def packet_range(moov, first, stop):
    # The pinned stsz table lists each sample length. No other track is interleaved.
    i = moov.index(b"stsz")
    fixed = int.from_bytes(moov[i + 8 : i + 12], "big")
    count = int.from_bytes(moov[i + 12 : i + 16], "big")
    if fixed or not 0 <= first < stop <= count:
        raise ValueError("不支持的 MP4 样本索引")
    sizes = np.frombuffer(moov, dtype=">u4", offset=i + 16, count=count)
    offsets = np.r_[0, sizes.astype(np.int64).cumsum()] + 48
    if offsets[-1] != MOOV:
        raise ValueError("MP4 数据区不连续")
    return int(offsets[first]), int(offsets[stop])


def partial_video(tmp, host, first, stop):
    ranges = []
    source = tmp / "partial.mp4"
    with source.open("xb") as out:

        def get(start, end, expected=None):
            data = fetch(host, tmp, VIDEO, (start, end)).read_bytes()
            checksum = hashlib.sha256(data).hexdigest()
            if expected and checksum != expected:
                raise ValueError("MP4 文件头或索引校验失败")
            out.seek(start)
            out.write(data)
            ranges.append(dict(start=start, end=end - 1, sha256=checksum))
            return data

        get(0, HEAD, HEAD_SHA)
        tail = get(MOOV, SIZE, MOOV_SHA)
        start, end = packet_range(tail, first, stop)
        if end > HEAD:
            get(max(HEAD, start), end)
    return source, ranges


def stream_hashes(path, first, count, target=None):
    """Check every packet and decoded PTS. Optionally remux into a zero-based MP4."""
    payload, pixels = hashlib.sha256(), hashlib.sha256()
    with av.open(str(path)) as src:
        stream = src.streams.video[0]
        codec = stream.codec_context
        if (codec.width, codec.height, stream.average_rate, codec.name) != (
            WIDTH,
            HEIGHT,
            FPS,
            "h264",
        ):
            raise ValueError("相机分辨率或帧率不匹配")
        if first:
            src.seek(int(first / (FPS * stream.time_base)), stream=stream, any_frame=True)
        if target:
            output = target.add_stream_from_template(stream)
        elif stream.frames != count:
            raise ValueError("片段帧数错误")
        decoded = 0

        def frame_check(frame):
            nonlocal decoded
            if (
                frame.is_corrupt
                or frame.pts is None
                or frame.pts * stream.time_base * FPS != first + decoded
            ):
                raise ValueError("解码帧损坏或 PTS 错位")
            pixels.update(frame.to_ndarray(format="rgb24").tobytes())
            decoded += 1

        for i, packet in enumerate(itertools.islice(src.demux(stream), count)):
            if (
                packet.is_corrupt
                or packet.pts is None
                or (not i and not packet.is_keyframe)
                or packet.pts != packet.dts
                or packet.pts * packet.time_base * FPS != first + i
                or packet.duration * packet.time_base * FPS != 1
            ):
                raise ValueError("片段未从关键帧开始或视频包时间不连续")
            payload.update(bytes(packet))
            for frame in packet.decode():
                frame_check(frame)
            if target:
                packet.pts = packet.dts = i * packet.duration
                packet.stream = output
                target.mux(packet)
        for frame in codec.decode(None):
            frame_check(frame)
        if decoded != count:
            raise ValueError("解码帧数错误")
    return payload.hexdigest(), pixels.hexdigest()


def verify(root, ep, source_sha, expected=None):
    cfg = Settings(mode="off", evidence=str(root))
    e = geometry.load_evidence(ep, cfg, source_sha)
    if not e:
        raise FileNotFoundError("未找到对应的 evidence JSON")
    cameras = driver.extra_cameras(ep, cfg, e)
    p, n = e["provenance"], len(ep.timestamps)
    if not (
        p["revision"] == REVISION
        and p["part"] == PART
        and p["video_file"] == f"{PART}/{VIDEO}"
        and p["episode_index_sha256"] == INDEX_SHA
        and p["upstream_lfs_oid_sha256"] == LFS
        and p["episode_index"] == ep.meta["source_episode"]
        and p["source_data_sha256"] == SHA[DATA]
        and p["task"] == ep.task
        and p["source_camera"] == CAMERA
        and p["frames"] == n
        and (p["width"], p["height"], p["fps"]) == (WIDTH, HEIGHT, FPS)
        and p["upstream_lfs_size_bytes"] == SIZE
        and p["episode_index_file"] == INDEX
        and p["from_timestamp"] >= 0
        and math.isclose(p["to_timestamp_exclusive"] - p["from_timestamp"], n / FPS, abs_tol=1e-6)
    ):
        raise ValueError("已有视频的来源信息与轨迹不一致")
    actual = stream_hashes(cameras["main"], 0, n)
    if p["h264_payload_sha256"] != actual[0] or (expected and actual != expected):
        raise ValueError("转封装前后视频内容不一致")
    driver.videos_for(ep, cfg, cameras)


def run(workspace, evidence, number, host, verify_only):
    ep, source_sha = trajectory(workspace, number)
    side = Path(slug(ep) + ".json")
    video = Path(f"video/hifi-0000-0000-ep{number:06}-head_main.mp4")
    root = evidence.resolve()
    if verify_only:
        verify(root, ep, source_sha)
        return root / side
    for rel in (side, video):
        path = root / rel
        if not path.resolve().is_relative_to(root) or path.exists() or path.is_symlink():
            raise FileExistsError(f"拒绝覆盖或越界写入 {path}")
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root) as temp:
        tmp = Path(temp)
        index = fetch(host, tmp, INDEX)
        rows = pq.read_table(index, filters=[("episode_index", "=", number)]).to_pylist()
        if len(rows) != 1:
            raise ValueError("上游未找到唯一的片段")
        first, stop = span(rows[0], ep)
        source, ranges = partial_video(tmp, host, first, stop)
        for rel in (side, video):
            (tmp / rel).parent.mkdir(parents=True, exist_ok=True)
        with av.open(str(tmp / video), "w") as target:
            hashes = stream_hashes(source, first, stop - first, target)
        provenance = dict(
            dataset=f"https://huggingface.co/datasets/{REPO}",
            attribution="Simple World Lab / Simple AI",
            license="https://creativecommons.org/licenses/by/4.0/",
            revision=REVISION,
            part=PART,
            episode_index=number,
            task=ep.task,
            source_data_sha256=SHA[DATA],
            episode_index_file=INDEX,
            episode_index_sha256=INDEX_SHA,
            video_file=f"{PART}/{VIDEO}",
            upstream_lfs_oid_sha256=LFS,
            upstream_lfs_size_bytes=SIZE,
            inclusive_ranges=ranges,
            retrieval="Partial byte ranges only. LFS hash from metadata. MP4 remux without re-encoding.",
            h264_payload_sha256=hashes[0],
            source_camera=CAMERA,
            width=WIDTH,
            height=HEIGHT,
            fps=FPS,
            frames=stop - first,
            from_timestamp=first / FPS,
            to_timestamp_exclusive=stop / FPS,
        )
        record = dict(
            episode_id=slug(ep),
            data_sha256=source_sha,
            provenance=provenance,
            cameras={"main": {"file": str(video), "sha256": digest(tmp / video)}},
        )
        (tmp / side).write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
        verify(tmp, ep, source_sha, hashes)
        # Create-only publication on the same filesystem, even under concurrent runs.
        for rel in (video, side):
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
        os.link(tmp / video, root / video)
        try:
            os.link(tmp / side, root / side)
        except OSError:
            if (root / video).samefile(tmp / video):
                (root / video).unlink()
            raise
    return root / side


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode", type=int, required=True, help="原生分片内的 episode_index")
    parser.add_argument(
        "--host", choices=["huggingface.co", "hf-mirror.com"], default="huggingface.co"
    )
    parser.add_argument("--workspace", type=Path, default=ROOT / "workspace")
    parser.add_argument("--evidence", type=Path, default=ROOT / "evidence")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    print(run(args.workspace, args.evidence, args.episode, args.host, args.verify_only))

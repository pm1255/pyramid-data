"""Exercise the real MP4 remux, range guards and evidence reader without a network."""

import hashlib
import json
from pathlib import Path

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from pyramid.model import Episode
from scripts import fetch_hifi_video as video


def index_row():
    key = f"videos/{video.CAMERA}/"
    return {
        "episode_index": 1,
        "tasks": ["move"],
        "length": 4,
        "dataset_from_index": 4,
        "dataset_to_index": 8,
        "data/chunk_index": 0,
        "data/file_index": 0,
        key + "chunk_index": 0,
        key + "file_index": 0,
        key + "from_timestamp": 4 / 25,
        key + "to_timestamp": 8 / 25,
    }


def episode():
    return Episode(
        "umi",
        "HiFi-UMI-2K",
        "native-0000-000001",
        25,
        np.arange(4) / 25,
        "move",
        meta={"source_episode": 1},
    )


def headers(start, end):
    return (
        f'HTTP/2 302\nx-repo-commit: {video.REVISION}\nx-linked-etag: "{video.LFS}"\n'
        f"HTTP/2 206\nContent-Range: bytes {start}-{end - 1}/{video.SIZE}\n"
    )


@pytest.mark.parametrize(
    "field",
    [
        "episode_index",
        "dataset_from_index",
        "length",
        "tasks",
        f"videos/{video.CAMERA}/from_timestamp",
        f"videos/{video.CAMERA}/file_index",
    ],
)
def test_wrong_trajectory_or_camera(field):
    with pytest.raises(ValueError):
        video.span({**index_row(), field: 12}, episode())


@pytest.mark.parametrize("bad", ["200", "offset", "commit", "lfs", "truncated"])
def test_range_validation(bad):
    h = headers(10, 20)
    h = {
        "200": h.replace("206", "200"),
        "offset": h.replace("10-19", "11-20"),
        "commit": h.replace(video.REVISION, "other"),
        "lfs": h.replace(video.LFS, "0"),
        "truncated": h,
    }[bad]
    with pytest.raises(ValueError):
        video.check_headers(h, 10, 20, 9 if bad == "truncated" else 10)


def test_nonzero_episode_end_to_end(tmp_path, monkeypatch):
    # Three four-frame episodes in a single MP4. Only the middle one belongs to our unit.
    source = tmp_path / "source.mp4"
    with av.open(str(source), "w") as out:
        stream = out.add_stream("libx264", rate=25)
        codec = stream.codec_context
        codec.width, codec.height, codec.pix_fmt = 64, 48, "yuv420p"
        codec.options = {"g": "2", "bf": "0", "sc_threshold": "0"}
        for i in range(12):
            rgb = np.random.default_rng(i).integers(0, 256, (48, 64, 3), dtype="uint8")
            for packet in stream.encode(av.VideoFrame.from_ndarray(rgb, format="rgb24")):
                out.mux(packet)
        for packet in stream.encode(None):
            out.mux(packet)
    raw = source.read_bytes()
    tail = raw.index(b"moov") - 4
    with av.open(str(source)) as src:
        offsets = [packet.pos for packet in src.demux(video=0)]
    head = offsets[2]
    index = tmp_path / "index.parquet"
    pq.write_table(pa.Table.from_pylist([index_row()]), index)
    for name, value in {
        "WIDTH": 64,
        "HEIGHT": 48,
        "HEAD": head,
        "MOOV": tail,
        "SIZE": len(raw),
        "INDEX_SHA": video.digest(index),
        "HEAD_SHA": hashlib.sha256(raw[:head]).hexdigest(),
        "MOOV_SHA": hashlib.sha256(raw[tail:]).hexdigest(),
    }.items():
        monkeypatch.setattr(video, name, value)
    monkeypatch.setattr(video, "trajectory", lambda *_: (episode(), "a" * 64))
    calls = []

    def local_curl(args, check):
        assert check and video.REVISION in args[-1]
        target = Path(args[args.index("-o") + 1])
        if args[-1].endswith(video.INDEX):
            target.write_bytes(index.read_bytes())
            return
        start, last = map(int, args[args.index("--range") + 1].split("-"))
        calls.append((start, last + 1))
        assert int(args[args.index("--max-filesize") + 1]) == last + 1 - start
        target.write_bytes(raw[start : last + 1])
        Path(args[args.index("-D") + 1]).write_text(headers(start, last + 1))

    monkeypatch.setattr(video.subprocess, "run", local_curl)
    root = tmp_path / "evidence"
    args = (tmp_path, root, 1, "huggingface.co")
    side = video.run(*args, False)
    assert calls == [(0, head), (tail, len(raw)), (offsets[4], offsets[8])]
    doc = json.loads(side.read_text())
    path = root / doc["cameras"]["main"]["file"]
    with av.open(str(source)) as original_src, av.open(str(path)) as clip:
        frames = [f.to_ndarray(format="rgb24") for f in original_src.decode(video=0)]
        result = [f.to_ndarray(format="rgb24") for f in clip.decode(video=0)]
    np.testing.assert_array_equal(frames[4:8], result)
    monkeypatch.setattr(video, "fetch", lambda *_: pytest.fail("unexpected download"))
    assert video.run(*args, True) == side
    original = side.read_bytes(), path.read_bytes()
    with pytest.raises(FileExistsError):
        video.run(*args, False)
    assert original == (side.read_bytes(), path.read_bytes())
    side.unlink()
    with pytest.raises(FileExistsError):
        video.run(*args, False)
    side.write_bytes(original[0])
    path.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="校验失败"):
        video.run(*args, True)

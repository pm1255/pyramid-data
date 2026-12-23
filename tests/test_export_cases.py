"""Verify the short excerpts and their mapping to source episode frames offline."""

import json

import av
import pytest

from scripts.export_cases import EXCERPTS, MEDIA, digest


@pytest.mark.parametrize(
    "name,frames,windows,rejected",
    [
        ("towel", 437, 27, 4),
        ("box", 273, 18, 3),
        ("drawer", 464, 33, 5),
        ("microwave", 328, 0, 3),
    ],
)
def test_case(name, frames, windows, rejected):
    case = json.loads((MEDIA / "cases.json").read_bytes())[name]
    episode, start, stop, poster = EXCERPTS[name]
    assert (case["episode"], case["frames"]) == (episode, frames)
    assert (case["start"], case["stop"], case["poster"]) == (start, stop, poster)
    assert 0 <= start <= poster < stop <= frames
    assert case["measurements"] == windows
    assert case["candidates"] == len(case["rejected"]) == rejected
    assert case["semantic"] == case["subtasks"] == 0
    assert (case["pair_ppm"] is None) == (windows == 0)
    fps, height = (25, 512) if windows else (30, 480)
    movie = MEDIA / f"{name}.mp4"
    assert case["video_sha256"] == digest(movie)
    assert case["poster_sha256"] == digest(movie.with_suffix(".jpg"))
    with av.open(str(movie)) as clip:
        assert len(clip.streams) == len(clip.streams.video) == 1
        assert clip.streams.video[0].average_rate == case["fps"] == fps
        for source, frame in zip(range(start, stop), clip.decode(video=0), strict=True):
            assert not frame.is_corrupt and (frame.width, frame.height) == (640, height)
            assert start + frame.pts * frame.time_base * fps == source

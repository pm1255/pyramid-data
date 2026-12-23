"""The four browser previews must stay aligned with the study timelines."""

from pathlib import Path

import av
import pytest

from scripts.run_rgb_robot import checksum

SAMPLES = Path(__file__).resolve().parents[1] / "docs/media/samples"


@pytest.mark.parametrize(
    "name,count,fps,height",
    [
        ("hifi", 453, 25, 512),
        ("ego", 353, 30, 480),
        ("aloha", 400, 50, 480),
        ("so101", 597, 15, 480),
    ],
)
def test_sample_film(name, count, fps, height):
    lines = (SAMPLES / "SHA256SUMS").read_text().splitlines()
    hashes = {file: digest for digest, file in map(str.split, lines)}
    movie = SAMPLES / f"{name}.mp4"
    for path in (movie, movie.with_suffix(".jpg")):
        assert checksum(path) == hashes[path.name]

    with av.open(str(movie)) as clip:
        assert len(clip.streams) == len(clip.streams.video) == 1
        stream = clip.streams.video[0]
        assert (stream.frames, stream.average_rate) == (count, fps)
        for i, frame in zip(range(count), clip.decode(video=0), strict=True):
            assert not frame.is_corrupt
            assert (frame.width, frame.height) == (640, height)
            assert frame.pts * frame.time_base * fps == i

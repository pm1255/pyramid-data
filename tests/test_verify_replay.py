"""Verify the release file and exercise negative cases without source footage."""

from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.verify_replay import (
    COUNT,
    FPS,
    SHA256,
    WIDTH,
    decoded,
    frame_errors,
    verify,
)


def test_released_video():
    assert verify() == dict(
        frames=250, fps=30, size=[1536, 480], audio=False, sha256=SHA256
    )


def test_rejects_wrong_bytes_and_missing_reference(tmp_path):
    wrong = tmp_path / "wrong.mp4"
    wrong.write_bytes(b"placeholder")
    with pytest.raises(ValueError, match="SHA-256"):
        verify(wrong)
    with pytest.raises(ValueError, match="both"):
        verify(ego=wrong)


def test_independent_sides_and_unsigned_pixel_difference():
    left = np.zeros((2, WIDTH, 3), dtype=np.uint8)
    right = np.full_like(left, 255)
    both = np.concatenate((left + 3, right - 2), axis=1)
    assert frame_errors(both, left, right, 0) == [3.0, 2.0]
    with pytest.raises(ValueError, match="left frame 5"):
        frame_errors(both, right, left, 5)
    with pytest.raises(ValueError, match="right frame 9"):
        frame_errors(both, left, left, 9)


def test_detects_timestamp_drift_and_early_end():
    dimensions = dict(width=20, height=10)
    stream = SimpleNamespace(
        codec_context=SimpleNamespace(**dimensions),
        average_rate=FPS,
        duration=COUNT,
        time_base=Fraction(1, FPS),
    )

    class Streams(list):
        video = [stream]

    frames = [
        SimpleNamespace(pts=i, time_base=stream.time_base, **dimensions) for i in [0, 2]
    ]
    movie = SimpleNamespace(streams=Streams([stream]), decode=lambda _: frames)
    with pytest.raises(ValueError, match="timestamp"):
        list(decoded(movie, (20, 10)))
    frames.pop()
    with pytest.raises(ValueError, match="decoded 1"):
        list(decoded(movie, (20, 10)))
    movie.streams.append("audio")
    with pytest.raises(ValueError, match="no audio"):
        list(decoded(movie, (20, 10)))

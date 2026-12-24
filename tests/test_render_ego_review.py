"""Audit the shipped clip against its source and labels without a font dependency."""

import hashlib
from fractions import Fraction

import av
import numpy as np

from scripts import render_ego_review as film


def test_review_publication_windows():
    data = film.load_record(film.MEDIA / "ego-905")
    ontology = data["_ontology"]
    tasks = data["subtasks"]
    motions = data["motions"]
    for n in range(353):
        task = tasks[film.active(tasks, n)]
        motion = motions[film.active(motions, n)]
        assert task["id"] == motion["subtask_id"]
        assert task["publish"] == (121 <= n < 236)
        assert motion["publish_semantic"] == (133 <= n < 174)
        assert not ontology["subtasks"][film.active(tasks, n)]["release"]
        assert not ontology["motion_cot"][film.active(motions, n)]["release"]
    assert motions[film.active(motions, 152)]["id"] == "m00010"
    assert ontology["motion_cot"][11]["surface_form_zh"] == "关闭柜门"


def test_review_source_poster_and_playhead():
    assert hashlib.sha256(film.ORIGINAL.read_bytes()).hexdigest() == film.SOURCE_SHA
    with av.open(str(film.TARGET.with_suffix(".jpg"))) as image:
        poster = next(image.decode(video=0)).to_ndarray(format="rgb24")
    with av.open(str(film.TARGET)) as clip, av.open(str(film.ORIGINAL)) as source:
        (stream,) = clip.streams.video
        assert stream.frames == 353 and stream.average_rate == 30
        assert "TouchAnything" in clip.metadata["comment"]
        assert not clip.streams.audio
        for n, frame, raw in zip(
            range(353), clip.decode(video=0), source.decode(video=0), strict=True
        ):
            assert frame.pts * frame.time_base == Fraction(n, 30)
            assert (frame.width, frame.height) == (1280, 720)
            # Strided luma comparison covers every source frame, allowing the
            # actual mask overlay, scaling kernel and a second H.264 encode.
            y = frame.to_ndarray(format="yuv420p")
            raw_y = raw.to_ndarray(format="yuv420p")
            delta = y[:540:9, :720:9].astype("i2") - raw_y[:480:8, :640:8]
            assert np.abs(delta).mean() < 10
            cursor = 202 + round(1046 * (n + 0.5) / 353)
            assert y[630, cursor] > 200
            if n == 144:
                still = frame.to_ndarray(format="rgb24")
                assert np.abs(still.astype("i2") - poster).mean() < 4
                # Canonical actions are withheld, with a yellow, unverified mask track.
                assert still[604, 820, 1] < 160
                assert still[646, 685, 1] < 160
                assert still[688, 330, 0] > 220
                assert still[604, 300, 1] < 130

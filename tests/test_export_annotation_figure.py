"""Check the cropped display against the source mask geometry and video clocks."""

import json

import av
import cv2
import numpy as np
import pytest

from scripts.export_annotation_figure import CASES, DOCS, MEDIA


@pytest.mark.parametrize("index", range(len(CASES)))
def test_annotation_strip(index):
    code = (DOCS / "annotation-figure.js").read_text()
    data = json.loads(code.split("const records = ", 1)[1].split(";", 1)[0])[index]
    js = (DOCS / "evidence-data.js").read_text()
    example = json.loads(js.split(" = ", 1)[1].split(";", 1)[0])[index]
    name, first, review, end, frame = CASES[index]
    assert data["name"] == name and data["frame"] == frame
    assert example["goal"][:2] == [first, end]
    assert review == data["review"] and review in data["queries"][2]
    assert all(set(q) <= set(example["goal"][2]) for q in data["queries"])
    for key, spans in (("tasks", [example["goal"]]), ("motion", example["motions"])):
        edges = [0] + data[key]
        assert edges[-1] == example["frames"] - 1
        assert edges == sorted(set(edges))
        assert all((a, b) in zip(edges, edges[1:]) for a, b, _ in spans)

    mask = cv2.imread(str(MEDIA / f"{name}-mask.png"), cv2.IMREAD_GRAYSCALE)
    assert cv2.countNonZero(mask) == data["area"]
    x, y, w, h = cv2.boundingRect(mask)
    assert data["box"] == [x, y, x + w, y + h]
    picks = {first: first, review: review, end: "goal"}
    if frame != end:
        picks[frame] = frame
    with av.open(str(MEDIA.parent / f"samples/{name}.mp4")) as clip:
        for i, video_frame in enumerate(clip.decode(video=0)):
            if i in picks:
                path = MEDIA / f"{name}-{picks.pop(i)}.jpg"
                image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
                assert image.shape == mask.shape
                reference = video_frame.to_ndarray(format="gray")
                assert np.mean(cv2.absdiff(reference, image)) < 6
    assert not picks

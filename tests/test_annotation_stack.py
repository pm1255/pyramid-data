"""Optional integration test. Uses locally provisioned checkpoints and loopback only."""

import os
from dataclasses import replace
from itertools import islice
from pathlib import Path

import av
import pytest

from pyramid import sim
from pyramid.annotation import driver, language
from pyramid.annotation.config import Settings
from pyramid.checks import check
from pyramid.storage import slug, write_unit

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(os.getenv("TEST_ANNOTATION_STACK") != "1", reason="Local CPU/GPU vision models")
def test_real_model_stack(tmp_path):
    raw = next(iter(sim.load(ROOT / "sources/sim")))
    name, video = next(iter(raw.videos.items()))
    clip = tmp_path / "clip.mp4"
    n = 10
    with av.open(str(video)) as source, av.open(str(clip), "w") as dest:
        stream = dest.add_stream("mpeg4", rate=int(raw.fps))
        for i, f in enumerate(islice(source.decode(video=0), n)):
            if i == 0:
                stream.codec_context.width, stream.codec_context.height = f.width, f.height
                stream.codec_context.pix_fmt = "yuv420p"
            rgb = av.VideoFrame.from_ndarray(f.to_ndarray(format="rgb24"), format="rgb24")
            for packet in stream.encode(rgb):
                dest.mux(packet)
        for packet in stream.encode():
            dest.mux(packet)
    ep = replace(
        raw,
        key="integration_slice",
        signals={k: v[:n] for k, v in raw.signals.items()},
        timestamps=raw.timestamps[:n],
        videos={name: clip},
    )
    unit, output = tmp_path / "unit", tmp_path / "labels"
    write_unit(ep, unit)
    _, q = check(unit)
    output.mkdir()
    cfg = replace(
        Settings.load(ROOT / "configs/full.json"),
        query="a red cube.",
        models=str(ROOT / ".models"),
        abd=str(ROOT / ".models/VAGA-ABD"),
        retries=0,
        evidence="",
    )
    record = driver.process(
        unit,
        output,
        dict(id=slug(ep), kind=ep.kind, n=n, status=q["status"]),
        cfg,
        language.clients(cfg),
    )
    tracks = record["tracking"][name]["tracks"]
    assert tracks and tracks[0]["seed"]["origin"] == "grounding_dino"
    assert tracks[0]["observations"] and record["goals"]
    assert any(a["stage"] == "verify" and a.get("result") for a in record["inference"]), record[
        "inference"
    ]
    assert record["source_status"] == q["status"]
    assert driver.quality.integrity(output) == record

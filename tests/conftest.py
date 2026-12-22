"""Small generated inputs for offline tests. No network, weights or bundled recordings."""

from types import SimpleNamespace

import av
import numpy as np
import pytest

from pyramid import umi
from pyramid.storage import save
from scripts.demo_release import episode


def _export(root, index, profile):
    """Exercise the input contracts using generated signals in a temporary directory."""
    row = episode(index)
    info, data = row["info"], row["data"]
    info["robot_type"] = profile
    source = info["custom"]["source"] = {"dataset": umi.PROFILES[profile].repo}
    if profile == "simpleai_umi4":
        row["unit"] = "hifi_umi_2k/" + row["unit"]
        source.update(
            robot_type="simpleai_umi_4.0",
            state_layout={"rotation_6d_layout": "first_two_rows"},
        )
    if profile == "fastumi_single":
        for field, size in [(umi.STATE, 7), (umi.ACTION, 7), (umi.GRIP, 1)]:
            spec = info["features"][field]
            spec["names"] = [x.removeprefix("left_") for x in spec["names"][:size]]
            spec["shape"] = [size]
            data[field] = [x[:size] for x in data[field]]
    # This export includes an explicit independent gripper command and validity masks.
    info["features"][umi.TARGET] = info["features"][umi.GRIP]
    data[umi.TARGET] = data[umi.GRIP]
    data.pop("action_is_pad")
    for key in ("valid.frame", "valid.state", "valid.action"):
        data[key] = [True] * row["episode"]["length"]
    path = root / f"{profile}.json"
    save(path, row)
    return path


def _video(root):
    path = root / "synthetic.mp4"
    with av.open(str(path), "w") as out:
        stream = out.add_stream("mpeg4", rate=30)
        stream.codec_context.width, stream.codec_context.height = 96, 64
        stream.codec_context.pix_fmt = "yuv420p"
        for i in range(353):
            image = np.full((64, 96, 3), 90 + i % 40, dtype=np.uint8)
            x = i % 74
            image[20:40, x : x + 20, 0] = 245
            for packet in stream.encode(
                av.VideoFrame.from_ndarray(image, format="rgb24")
            ):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)
    save(
        path.with_suffix(".json"),
        {"task": "[Synthetic] Move a block", "camera_mount": "chest"},
    )
    return path


@pytest.fixture(scope="session")
def samples(tmp_path_factory):
    root = tmp_path_factory.mktemp("generated")
    return SimpleNamespace(
        hi=_export(root, 0, "simpleai_umi4"),
        hy=_export(root, 1, "umi_handheld_bimanual"),
        fast=_export(root, 2, "fastumi_dual"),
        single=_export(root, 3, "fastumi_single"),
        ego=_video(root),
    )

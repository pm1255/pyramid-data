"""RGB sidecars and mapped-frame player checks, no browser or full cache build."""

import json
from pathlib import Path
import shutil
import subprocess

import pytest

from pyramid import ego2robot, storage


def test_rgb_source_only_allows_bound_digests(tmp_path):
    video = tmp_path / "video_overlay_Panda_shoulders.mp4"
    video.write_bytes(b"rendered")
    sha = storage.digest(video)
    sidecar = tmp_path / "rgb_source.json"
    warnings = []
    assert ego2robot._rgb_source(video, sha, warnings) is None and not warnings
    good = {"rgb_sha256": "a" * 64, "overlay_sha256": sha}
    sidecar.write_text(json.dumps({**good, "path": "../../file.mp4", "title": "<script>"}))
    assert ego2robot._rgb_source(video, sha, warnings) == good
    assert not warnings
    for data in [
        {**good, "rgb_sha256": "../bad.mp4"},
        {**good, "overlay_sha256": "0" * 64},
        {**good, "rgb_sha256": ["a" * 64]},
        {**good, "html": "z" * 70000},
        {"__proto__": good},
        None,
    ]:
        sidecar.write_text(json.dumps(data))
        assert ego2robot._rgb_source(video, sha, warnings) is None
    sidecar.write_text("{")
    assert ego2robot._rgb_source(video, sha, warnings) is None
    target = tmp_path / "hidden.json"
    target.write_text(json.dumps(good))
    sidecar.unlink()
    sidecar.symlink_to(target)
    assert ego2robot._rgb_source(video, sha, warnings) is None
    assert len(warnings) == 8


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js unavailable")
def test_rgb_link_and_transport():
    js = (Path(__file__).resolve().parents[1] / "frontend/e2r.js").read_text()
    player = js[js.index("function rgbMatch(") : js.index("async function openClip(")]
    subprocess.run(
        [
            "node",
            "-e",
            player
            + """
const assert = require("node:assert/strict");
const dig = "a".repeat(64), overlay = "b".repeat(64);
const src = {mode:"hands", index:0, video_sha256:dig, frames:26, fps:30};
const c = {mode:"overlay", frames:3, fps:30, video_sha256:overlay,
  provenance:{rgb_source:{rgb_sha256:dig, overlay_sha256:overlay}}};
const ids = [3,4,21], data = {signals:{source_frame_index:ids}};
const paired = rgbMatch(c,ids,[src]);
assert.equal(paired,src);
for (const bad of [[3,4,26],[-1,3,4],[3,4,4],[3,2,1],[3,4],["1",2,3],null])
  assert.equal(rgbMatch(c,bad,[src]),null);
for (const bad of [{video_sha256:overlay},{index:"../bad"},{index:1},{mode:"video"},{fps:0}])
  assert.equal(rgbMatch(c,ids,[{...src,...bad}]),null);
assert.equal(rgbMatch({...c,video_sha256:dig},ids,[src]),null);
assert.equal(rgbMatch({...c,provenance:{}},ids,[src]),null);
let frame = 0, race = 1, played = 0;
const rgb = {readyState:4,currentTime:0,play(){played++;return Promise.resolve()}};
const v = {paused:true, playbackRate:1.5};
alignRGB(true);
assert.equal(Math.floor(rgb.currentTime*30),3);
playRGB();assert.equal(played,0);
v.paused=false;playRGB();assert.equal(played,1);assert.equal(rgb.playbackRate,1.5);
frame=2;alignRGB();assert.equal(Math.floor(rgb.currentTime*30),21);
v.paused=true;frame=1;alignRGB(true);assert.equal(Math.floor(rgb.currentTime*30),4);
""",
        ],
        check=True,
    )

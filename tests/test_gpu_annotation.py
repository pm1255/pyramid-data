import base64
import io
import json
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pytest

from pyramid.annotation import vision, language
from pyramid.storage import digest
from scripts import gpu_batch, gpu_vlm


def test_gpu_wire_scalars_keep_rejections():
    parse = gpu_batch.WorkerClient.parse_message
    data = parse(
        '{"goal_supported":"false","outcome_supported":"true","finding":"看不清","actions_supported":["false",true]}'
    )
    language.validate(data, language.verdict_form(2))
    assert data["actions_supported"] == [False, True] and data["goal_supported"] is False
    for bad in ("True", "False", "1", "yes", " true ", 1, None):
        obj = parse(json.dumps({**data, "goal_supported": bad}))
        with pytest.raises(ValueError):
            language.validate(obj, language.verdict_form(2))
    step = dict(goal="拿起", object="餐盒", criterion="离开桌面", outcome="unknown", last_event="4")

    def steps(n):
        return parse(json.dumps({"steps": [dict(step, last_event=n)]}))

    assert language.validate(steps("4"), language.plan_form(4))["steps"][0]["last_event"] == 4
    for bad in ("0", "-1", "4.0", "04", " 4", "5", True, 3.14, 0):
        with pytest.raises(ValueError):
            language.validate(steps(bad), language.plan_form(4))
    with pytest.raises(ValueError):
        language.partition(steps("1")["steps"], 4)


def test_gpu_template_and_payload():
    pytest.importorskip("PIL")
    from PIL import Image

    for schema in [language.plan_form(4), language.motion_form(2, True), language.verdict_form(2)]:
        before = json.dumps(schema)
        prompt = gpu_vlm.prompt_for(schema)
        assert json.dumps(schema) == before
        assert all(key in prompt for key in schema["required"])
    assert gpu_vlm.extract('```json\n{"id":4}\n```') == {"id": 4}
    with pytest.raises(ValueError):
        gpu_vlm.extract('extra {"id":4}')
    with io.BytesIO() as buf:
        Image.new("RGB", (40, 30)).save(buf, "JPEG")
        b64 = base64.b64encode(buf.getvalue()).decode()
    assert gpu_vlm.images_of(dict(images=[b64]))[0].size == (40, 30)
    with pytest.raises(ValueError):
        gpu_vlm.images_of(dict(images=[b64] * 7))
    with pytest.raises(ValueError):
        gpu_vlm.images_of(dict(images=["https://example.org/image"]))


def test_gpu_cache_binds_frames_and_releases_workers_after_error(tmp_path, monkeypatch):
    meta = dict(name="local", digest="ABC", worker_sha256=digest(Path(gpu_vlm.__file__)))
    monkeypatch.setattr(language, "request", lambda *a, **k: dict(models=[meta]))
    asks = []

    def ask(self, text, images, form):
        asks.append(images)
        if text == "error":
            raise OSError
        return {
            "finding": "有变化",
            "goal_supported": True,
            "outcome_supported": False,
            "actions_supported": [False],
        }

    monkeypatch.setattr(gpu_batch.WorkerClient, "ask", ask)
    monkeypatch.setattr(gpu_batch.time, "sleep", lambda _: None)
    pool = gpu_batch.Pool("http://127.0.0.1:18181/api/chat", "local", 10, tmp_path)
    form = language.verdict_form(1)
    for _ in range(2):
        with pytest.raises(OSError):
            pool.ask("error", ["a"], form)
    assert pool.workers.qsize() == 2
    assert pool.interrupted.is_set() and len(asks) == 3
    pool = gpu_batch.Pool("http://127.0.0.1:18181/api/chat", "local", 10, tmp_path)
    assert pool.ask("p", ["a"], form) == pool.ask("p", ["a"], form)
    pool.ask("p", ["b"], form)
    assert len(asks) == 5
    meta["name"] = "other"
    with pytest.raises(RuntimeError):
        gpu_batch.Pool("http://127.0.0.1:18181/api/chat", "local", 10, tmp_path)


def test_abd_cache_is_bound_to_model_video_and_time(tmp_path):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"data")
    key = digest(video)
    clock = np.arange(6) / 25
    ep = SimpleNamespace(videos={"main": video}, timestamps=clock)
    meta = tmp_path / (key + ".json")
    meta.write_text(
        json.dumps(
            dict(
                schema_version="vaga_abd.v1",
                id=key,
                frame_count=6,
                boundaries=[1, 4],
                threshold=0.2,
                view_present=[True, False, False],
            )
        )
    )
    scores = tmp_path / (key + ".npz")
    np.savez_compressed(scores, scores=np.ones(6), timestamps=clock)

    def manifest(model):
        (tmp_path / "manifest.json").write_text(
            json.dumps(dict(model_sha256=model, files={f.name: digest(f) for f in (scores, meta)}))
        )

    manifest("other")
    with pytest.raises(ValueError, match="权重"):
        vision.abd_cached(ep, tmp_path)
    manifest(vision.ABD_SHA256)
    assert [a["frame"] for a in vision.abd_cached(ep, tmp_path)] == [1, 4]
    ep.timestamps = clock * 2
    with pytest.raises(ValueError, match="时间轴"):
        vision.abd_cached(ep, tmp_path)
    ep.timestamps = clock
    scores.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="摘要"):
        vision.abd_cached(ep, tmp_path)
    video.write_bytes(b"other clip")
    with pytest.raises(FileNotFoundError):
        vision.abd_cached(ep, tmp_path)


def test_interrupted_gpu_batch_cannot_replace_current():
    from threading import Event

    gen = SimpleNamespace(interrupted=Event())
    judge = SimpleNamespace(interrupted=Event())
    result = {"errors": [], "rows": [{"counts": {"subtasks": 1}}]}
    gpu_batch.require_complete(result, gen, judge)
    judge.interrupted.set()
    with pytest.raises(RuntimeError):
        gpu_batch.require_complete(result, gen, judge)
    judge.interrupted.clear()
    with pytest.raises(RuntimeError):
        gpu_batch.require_complete({**result, "errors": ["bad"]}, gen, judge)
    with pytest.raises(RuntimeError):
        gpu_batch.require_complete({**result, "rows": []}, gen, judge)


def test_separate_images_include_boundary_frames_and_complete_sheet():
    from pyramid.annotation.config import Settings

    cfg = Settings(separate_keyframes=True, sheet_width=320)
    views = {"main": [np.zeros((16, 32, 3), dtype=np.uint8) for _ in range(10)]}
    spans = [dict(start=n, end=n + 1) for n in range(9)]
    points = list(range(10))
    imgs, layout = language.evidence_images(views, points, spans, cfg)
    assert len(imgs) == 6 and "[0, 2, 4, 6, 9]" in layout
    assert imgs[-1] == language.sheets(views, points, 224)[0]
    with pytest.raises(ValueError):
        Settings(separate_keyframes="false")

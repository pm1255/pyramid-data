"""Small local videos exercise scheduling, progress, publication and error isolation."""

import json
from collections import Counter
from threading import Event, current_thread

import av
import numpy as np
import pytest

from pyramid.annotation import driver, jobs
from pyramid.annotation.config import Settings
from pyramid.model import Episode
from pyramid.storage import DATA, digest, save, slug, write_unit


@pytest.mark.parametrize("value", [0, -1, 5, 2.0, True, "2"])
def test_worker_count_is_bounded(value):
    assert Settings().video_workers == 1
    assert Settings(video_workers=4).public()["video_workers"] == 4
    with pytest.raises(ValueError, match="video_workers"):
        Settings(video_workers=value)


def make_batch(root):
    save(root / "current.json", {"token": "20261222-010203-123456"})
    base = driver.source_dir(root, "current")
    evidence = root / "evidence"
    evidence.mkdir()
    clip = evidence / "small.mp4"
    n, fps = 8, 10
    with av.open(str(clip), "w") as out:
        stream = out.add_stream("mpeg4", rate=fps)
        stream.codec_context.width, stream.codec_context.height = 64, 48
        for _ in range(n):
            video_frame = av.VideoFrame.from_ndarray(np.zeros((48, 64, 3), np.uint8), "rgb24")
            out.mux(stream.encode(video_frame))
        out.mux(stream.encode())
    rows = []
    for key in ("native", "plain", "extra", "broken", "later", "invalid"):
        native = key not in ("plain", "extra", "invalid")
        ep = Episode(
            "umi",
            "test",
            key,
            fps,
            np.arange(n) / fps,
            task="移动",
            signals={"observation.state.eef_pose": np.tile([0, 0, 0, 0, 0, 0, 1.0], (n, 1))},
            videos={"top": clip} if native else {},
        )
        row = dict(id=slug(ep), kind=ep.kind, n=n, path="units/" + slug(ep), status="pass")
        unit = base / row["path"]
        write_unit(ep, unit)
        save(unit / "quality.json", {"status": "pass", "id": row["id"]})
        if key in ("plain", "extra"):
            side = evidence / (row["id"] + ".json")
            side.parent.mkdir(parents=True, exist_ok=True)
            cameras = {"side": dict(file=clip.name, sha256=digest(clip))} if key == "extra" else {}
            save(side, dict(episode_id=row["id"], data_sha256=digest(unit / DATA), cameras=cameras))
        if key == "invalid":
            row["path"] = "../bad"
        rows.append(row)
    (base / "manifest.jsonl").write_text("".join(driver.emit_records(rows)))
    return rows, str(evidence)


@pytest.mark.parametrize("workers", [1, 2])
def test_mixed_batch_order_progress_and_single_decode(tmp_path, monkeypatch, workers):
    rows, evidence = make_batch(tmp_path)
    cfg = Settings(mode="required", video_workers=workers, evidence=evidence, tracker="opencv")
    main = current_thread()
    seen = []
    history = []
    extra_finished = Event()
    decode = driver.videos_for

    def observe(ep, settings):
        if not ep.videos:
            assert current_thread() is main
            return decode(ep, settings)
        seen.append((ep.key, current_thread()))
        if ep.key == "native" and workers > 1:
            # The first video must be able to overlap the sidecar video across a plain row.
            assert extra_finished.wait(10)
        if ep.key == "broken":
            raise ValueError("视频损坏")
        result = decode(ep, settings)
        if ep.key == "extra":
            extra_finished.set()
        return result

    def progress(done, total, episode):
        assert current_thread() is main
        assert jobs.active(tmp_path)["done"] == done
        history.append((done, total, episode))

    monkeypatch.setattr(driver, "videos_for", observe)
    report = driver.annotate(tmp_path, cfg, progress=progress, engines=(None, None))
    assert not jobs.active(tmp_path)
    ids = [r["id"] for r in rows]
    assert history == [(i, len(ids), name) for i, name in enumerate([*ids, ""])]
    assert Counter(k for k, _ in seen) == Counter(["native", "extra", "broken", "later"])
    threads = {thread for _, thread in seen}
    assert len(threads) == workers
    assert (main in threads) == (workers == 1)
    assert [e["id"] for e in report["errors"]] == [ids[3], ids[5]]
    assert "视频损坏" in report["errors"][0]["error"]
    assert "片段路径无效" in report["errors"][1]["error"]
    assert [s.split(" ")[0] for s in report["warnings"]] == [ids[0], ids[2], ids[4]]
    exported = tmp_path / "annotations/runs" / report["token"] / "all.jsonl"
    assert [json.loads(line)["id"] for line in exported.read_bytes().splitlines()] == [
        *ids[:3],
        ids[4],
    ]
    assert driver.verify(tmp_path) == 4

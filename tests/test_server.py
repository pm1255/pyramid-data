"""Exercise the actual HTTP handler with in-memory requests and a temporary inbox."""

import json
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest

from pyramid import checks, pipeline, server

SOURCES = Path(__file__).resolve().parents[1] / "sources"


@pytest.fixture
def request_app(monkeypatch, tmp_path, samples):
    output = tmp_path / "workspace"
    initial = samples.hi
    jobs = [("umi", initial)]
    pipeline.run(jobs, output)
    monkeypatch.setattr(server, "PROJECT", tmp_path)
    monkeypatch.setattr(pipeline, "PROJECT", tmp_path)
    monkeypatch.setattr(pipeline, "examples", lambda: jobs.copy())
    (tmp_path / "frontend").symlink_to(
        SOURCES.parent / "frontend", target_is_directory=True
    )
    captured = {}

    def local(bind, handler):
        captured["handler"] = handler
        return SimpleNamespace(serve_forever=lambda: None, server_close=lambda: None)

    monkeypatch.setattr(server, "ThreadingHTTPServer", local)
    server.serve(SimpleNamespace(output=output, open=False, qa_dir=None, port=8741))

    class MemoryConnection:
        def makefile(self, *args, **kwargs):
            return BytesIO(self.data)

        def sendall(self, block):
            self.out.write(block)

    def call(path, body=None, token="", span=None, *, request_headers=None):
        method = "GET" if body is None else "POST"
        values = {
            "Host": "127.0.0.1:8741",
            "Origin": "http://127.0.0.1:8741",
            "X-Pyramid": token,
            "Content-Length": len(body or b""),
            **(request_headers or {}),
        }
        headers = [
            f"{method} {path} HTTP/1.0",
            *(f"{k}: {v}" for k, v in values.items()),
        ]
        if span:
            headers.append("Range: " + span)
        conn = MemoryConnection()
        conn.data = ("\r\n".join(headers) + "\r\n\r\n").encode() + (body or b"")
        conn.out = BytesIO()
        captured["handler"](conn, ("127.0.0.1", 12345), None)
        head, data = conn.out.getvalue().split(b"\r\n\r\n", 1)
        return int(head.split()[1]), head, data

    key = json.loads(call("/api/info")[-1])["key"]
    return call, key, output


@pytest.mark.parametrize("kind,source", [("umi", "hy"), ("ego", "ego")])
def test_import_and_export(request_app, kind, source, samples):
    call, key, out = request_app
    raw = getattr(samples, source).read_bytes()
    route = "/api/import/" + kind
    assert call(route, raw)[0] == 403
    code, _, res = call(route, raw, key)
    assert code == 200 and json.loads(res) == {"count": 2, "errors": []}
    assert call(route, raw, key)[0] == 400
    assert len(list((out.parent / "inbox" / kind).iterdir())) == 1
    token = json.loads((out / "current.json").read_text())["token"]
    for name in ("accepted", "manifest", "quarantine"):
        status, _, content = call(f"/runs/{token}/{name}.jsonl")
        assert status == 200 and len(content.splitlines()) == (
            0 if name == "quarantine" else 2
        )
    assert json.loads(call("/api/run", b"", key)[2])["count"] == 2
    assert json.loads((out / "current.json").read_text())["token"] != token
    assert call(f"/runs/{token}/audit.json")[0] == 200


def test_bad_input_preserves_queue(request_app, samples):
    call, key, out = request_app
    original = (out / "current.json").read_bytes()
    assert call("/api/import/umi", b'{"x":', key)[0] == 400
    assert call("/api/import/ego", b"bad", key)[0] == 400
    assert call("/api/import/umi", samples.hi.read_bytes(), key)[0] == 400
    assert not list((out.parent / "inbox").glob("*/*"))
    assert original == (out / "current.json").read_bytes()


def test_video_range_and_readonly_recheck(request_app):
    call, key, out = request_app
    (out / "v.mp4").write_bytes(b"0123456789")
    for span, want in [
        ("bytes=0-1", b"01"),
        ("bytes=5-17", b"56789"),
        ("bytes=2-", b"23456789"),
        ("bytes=-2", b"89"),
    ]:
        code, headers, content = call("/v.mp4", span=span)
        assert code == 206 and content == want and b"Accept-Ranges: bytes" in headers
    assert call("/v.mp4", span="bytes=20-30")[0] == 416
    assert call("/v.mp4")[-1] == b"0123456789"
    report = next(out.rglob("quality.json"))
    report.write_text("historical record")
    _, result = checks.check(report.parent, persist=False)
    assert result["status"] == "pass" and report.read_text() == "historical record"


def test_annotation_api_and_isolation(request_app, monkeypatch):
    import threading
    import time
    from pyramid.annotation import language

    call, key, root = request_app
    ready = threading.Event()
    proceed = threading.Event()

    def engine(cfg):
        ready.set()
        assert proceed.wait(6)
        return None, None

    monkeypatch.setattr(language, "clients", engine)
    url = "/api/annotate/current"
    assert call(url, b"")[0] == 403
    assert call("/api/annotate/outside", b"", key)[0] == 404
    assert call("/api/annotate/merged", b"", key)[0] == 400

    def status():
        return json.loads(call("/api/annotation-status")[2])

    assert status()["latest"] is None
    assert call(url, b"", key)[0] == 202
    assert ready.wait(4)
    assert status()["state"] == "running"
    assert call(url, b"", key)[0] == 409
    assert call("/api/run", b"", key)[0] == 409
    proceed.set()
    for _ in range(120):
        if status()["state"] != "running":
            break
        time.sleep(0.03)
    data = status()
    assert data["state"] == "complete" and data["totals"]["accepted"] == 1
    assert call("/annotations/index.html")[0] == 200
    assert call("/annotations/.work/test.jpg")[0] == 403
    prefix = "/annotations/runs/" + data["latest"]["token"]
    assert call(prefix + "/measurements.jsonl")[0] == 200
    assert call("/api/run", b"", key)[0] == 200


def test_ego2robot_entry_and_asset_allowlist(request_app, monkeypatch, tmp_path):
    """Check real HTML asset links and isolate the remaining assets in a fixture."""
    call, _, root = request_app
    project = tmp_path / "replay-ui"
    web = project / "frontend"
    web.mkdir(parents=True)
    html = (server.PROJECT / "frontend/e2r.html").read_bytes()
    (web / "e2r.html").write_bytes(html)
    monkeypatch.setattr(server, "PROJECT", project)
    for name in ("e2r.js", "e2r_scene.js", "e2r.css", "private.js"):
        (web / name).write_text(name)
    for path in ("/ego2robot", "/ego2robot/"):
        code, headers, body = call(path)
        assert code == 200 and body == html
        assert (
            b'src="/ego2robot/app.js"' in body
            and b'href="/ego2robot/style.css"' in body
        )
        assert b"Content-Type: text/html" in headers
        assert b"Content-Security-Policy: default-src 'self'" in headers
        assert b"frame-ancestors 'none'" in headers
        assert b"X-Content-Type-Options: nosniff" in headers
        assert b"Cache-Control: no-store" in headers
    for route, expected in [
        ("app.js", b"e2r.js"),
        ("scene.js", b"e2r_scene.js"),
        ("style.css", b"e2r.css"),
    ]:
        code, _, body = call("/ego2robot/" + route)
        assert code == 200 and body == expected
    assert call("/ego2robot/private.js")[0] in (403, 404)
    assert call("/ego2robot/files/0123456789abcdef/0.mp4")[0] == 404
    assert not (root / ".work/ego2robot").exists()


def test_ego2robot_build_authorization_and_lock(request_app, monkeypatch):
    """Run each scheduled callback directly, with no subprocess or worker threads."""
    from pyramid import ego2robot
    from pyramid.annotation import jobs

    call, key, root = request_app
    pending = []

    def thread(*, target, name, daemon):
        assert name == "pyramid-ego2robot" and daemon
        return SimpleNamespace(start=lambda: pending.append(target))

    monkeypatch.setattr(server, "threading", SimpleNamespace(Thread=thread))
    route = "/api/ego2robot/build"

    def status():
        code, _, body = call("/api/ego2robot")
        assert code == 200
        return json.loads(body)

    assert status() == {"job": {"state": "idle"}, "data": None}
    assert call(route, b"")[0] == 403
    assert call(route, b"", "wrong")[0] == 403
    assert call(route + "/other", b"", key)[0] == 404
    with jobs.progress(root, "current", None):
        assert call(route, b"", key)[0] == 409
    assert not pending

    def failed(base, progress):
        assert base == root
        progress("测试进度")
        assert status()["job"] == {"state": "running", "message": "测试进度"}
        raise ValueError("回放测试异常")

    monkeypatch.setattr(ego2robot, "build", failed)
    assert call(route, b"", key)[0] == 202
    assert status()["job"]["state"] == "running"
    for conflict in (route, "/api/run", "/api/annotate/current"):
        assert call(conflict, b"", key)[0] == 409
    assert len(pending) == 1
    pending.pop()()
    assert status()["job"] == {"state": "error", "message": "回放测试异常"}
    monkeypatch.setattr(ego2robot, "build", lambda base, progress: {"clips": [{}, {}]})
    # The failed callback and the successful callback must both release the lock.
    for _ in range(2):
        assert call(route, b"", key)[0] == 202
        pending.pop()()
        assert status()["job"]["state"] == "complete"


@pytest.fixture
def replay_cache(request_app, monkeypatch):
    """Exercise the actual cache publisher on tiny stand-ins for encoded media."""
    from pyramid import ego2robot

    call, _, root = request_app
    movie = root.parent / "sample.mp4"
    movie.write_bytes(b"0123456789")

    def samples(_):
        clip = dict(
            id="ego/sample/tiny",
            frames=3,
            fps=30,
            provenance={"private": True},
            tasks=[],
            motions=[],
        )
        yield clip, movie, {}, {"signals": {"testing": [1, 2, 3]}}

    def write_movie(src, folder, idx, frames, fps):
        assert src == movie and (idx, frames, fps) == (0, 3, 30)
        (folder / "0.mp4").write_bytes(src.read_bytes())
        (folder / "0.jpg").write_bytes(b"poster")
        (folder / "0.zip").write_bytes(b"package")
        (folder / "panda.bin").write_bytes(b"mesh")

    monkeypatch.setattr(ego2robot, "_samples", samples)
    monkeypatch.setattr(ego2robot, "_movie", write_movie)
    monkeypatch.setattr(ego2robot, "_imports", lambda *args: ())
    monkeypatch.setattr(
        ego2robot, "_solve", lambda *_: pytest.fail("unexpected IK run")
    )
    meta = ego2robot.build(root)
    cache = root / ".work/ego2robot"
    prefix = "/ego2robot/files/" + meta["token"] + "/"
    return call, root, meta, cache / meta["token"], prefix


def test_ego2robot_cache_api_and_seeking(replay_cache):
    from pyramid import ego2robot, storage

    call, root, meta, folder, prefix = replay_cache
    assert (
        json.loads(call("/api/ego2robot")[2])["data"] == meta == ego2robot.current(root)
    )
    ptr = json.loads((folder.parent / "current.json").read_bytes())
    assert ptr == {
        "token": meta["token"],
        "sha256": storage.digest(folder / "manifest.json"),
    }
    assert all(storage.digest(folder / k) == sha for k, sha in meta["sha256"].items())
    assert (
        "provenance" not in meta["clips"][0] and meta["clips"][0]["trainable"] is False
    )
    detail = json.loads(call(prefix + "0.json")[2])
    assert detail["clip"]["provenance"] == {"private": True}
    assert detail["signals"]["testing"] == [1, 2, 3]
    for name, expected in (
        ("0.jpg", b"poster"),
        ("0.zip", b"package"),
        ("panda.bin", b"mesh"),
        ("0.mp4", b"0123456789"),
    ):
        code, _, body = call(prefix + name)
        assert code == 200 and body == expected
    for span, expected, content_range in [
        ("bytes=0-1", b"01", b"0-1/10"),
        ("bytes=4-", b"456789", b"4-9/10"),
        ("bytes=-3", b"789", b"7-9/10"),
        ("bytes=5-55", b"56789", b"5-9/10"),
    ]:
        code, headers, body = call(prefix + "0.mp4", span=span)
        assert code == 206 and body == expected
        assert b"Content-Range: bytes " + content_range in headers
        assert b"Content-Type: video/mp4" in headers
    code, headers, body = call(prefix + "0.mp4", span="bytes=10-12")
    assert code == 416 and b"Content-Range: bytes */10" in headers and not body
    assert call(prefix + "0.mp4", span="bytes=1-2,4-5")[0] == 400


def test_ego2robot_only_published_paths(replay_cache):
    from pyramid import ego2robot

    call, root, meta, folder, prefix = replay_cache
    # A matching filename on disk does not authorize a file absent from the manifest.
    (folder / "1.json").write_bytes(b"unpublished")
    for name in ("1.json", "manifest.json", "01.mp4", "0.npz", "raw.mp4", "input.json"):
        assert call(prefix + name)[0] == 404
    for name in ("../current.json", "/tmp/0.mp4", "subdir/0.jpg"):
        with pytest.raises(ValueError):
            ego2robot.file_for(root, meta["token"], name)
    assert call("/.work/ego2robot/current.json")[0] == 403
    assert call("/.work/ego2robot/" + meta["token"] + "/0.mp4")[0] == 403
    # Even a byte-identical symlink must remain inside the replay cache.
    (folder / "0.mp4").unlink()
    (folder / "0.mp4").symlink_to(root.parent / "sample.mp4")
    assert call(prefix + "0.mp4")[0] == 404
    newer = ego2robot.build(root)
    assert newer["token"] != meta["token"]
    assert call(prefix + "0.jpg")[0] == 404
    assert call("/ego2robot/files/" + newer["token"] + "/0.jpg")[0] == 200


def test_ego2robot_tampered_file_manifest_and_pointer(replay_cache):
    from pyramid import ego2robot

    call, root, meta, folder, prefix = replay_cache
    (folder / "0.mp4").write_bytes(b"abcdefghij")
    assert call(prefix + "0.mp4", span="bytes=0-1")[0] == 404
    assert call(prefix + "0.jpg")[0] == 200
    (folder / "manifest.json").write_text(json.dumps(dict(meta, clips=[])))
    with pytest.raises(ValueError, match="摘要"):
        ego2robot.current(root)
    result = json.loads(call("/api/ego2robot")[2])
    assert result["job"]["state"] == "error" and result["data"] is None
    assert call(prefix + "0.jpg")[0] == 404
    (folder.parent / "current.json").write_text(json.dumps({"token": "../outside"}))
    with pytest.raises(ValueError, match="批次"):
        ego2robot.current(root)


def test_ego2robot_changed_input_keeps_prior_cache(replay_cache, monkeypatch):
    from pyramid import ego2robot

    _, root, prev, folder, _ = replay_cache
    marker = root / "annotations/current.json"
    marker.parent.mkdir(exist_ok=True)
    marker.write_text('{"token":"before"}')
    pointer = (folder.parent / "current.json").read_bytes()

    copy_movie = ego2robot._movie

    def switch(*args):
        copy_movie(*args)
        marker.write_text('{"token":"after"}')

    monkeypatch.setattr(ego2robot, "_movie", switch)
    with pytest.raises(ValueError, match="批次变化"):
        ego2robot.build(root)
    assert pointer == (folder.parent / "current.json").read_bytes()
    assert ego2robot.current(root) == prev


def test_ego2robot_diagnostics_per_arm_and_boundary():
    import numpy as np
    from pyramid import ego2robot

    n = 5
    errors = np.zeros((n, 2, 2))
    errors[0, 0] = [10.0, 10.0]
    errors[1, 0, 0] = 10.01
    errors[2, 1, 1] = 10.01
    errors[3, 1] = [15, 20]
    body = np.zeros((n, 22, 7))
    body[:, :, -1] = 1
    result = dict(errors=errors, body=body, contacts=np.array([0, 0, 0, 2, 3]))
    metrics = ego2robot.diagnostics(result, n)
    assert metrics["limits"] == {"position_mm": 10, "orientation_deg": 10}
    assert metrics["flags"] == [1, 2, 3, 4]
    assert (metrics["off"], metrics["cross"], metrics["max_mm"]) == (3, 2, 15.0)
    assert metrics["p95_mm"] == round(
        float(np.percentile([10.0, 10.01, 0.0, 15.0, 0.0], 95)), 3
    )
    for key, value in [
        ("errors", errors[:, :1]),
        ("contacts", np.zeros((n, 1))),
        ("contacts", np.full(n, -1)),
        ("contacts", np.full(n, np.nan)),
        ("contacts", np.full(n, 0.5)),
        ("body", body[:-1]),
        ("errors", np.full_like(errors, np.nan)),
        ("body", np.full_like(body, np.inf)),
    ]:
        with pytest.raises(ValueError):
            ego2robot.diagnostics({**result, key: value}, n)


@pytest.fixture
def analysis_app(request_app, monkeypatch):
    """Queue the isolated worker locally so tests never bind a port."""
    call, key, root = request_app
    pending = []

    def thread(*, target, args, name, daemon):
        assert name == "pyramid-analysis" and daemon
        return SimpleNamespace(start=lambda: pending.append(lambda: target(*args)))

    monkeypatch.setattr(server, "threading", SimpleNamespace(Thread=thread))

    def status():
        code, headers, body = call("/api/analysis")
        assert code == 200 and b"Cache-Control: no-store" in headers
        data = json.loads(body)
        assert data["live"] is True and set(data) == {"live", "state", "message", "run"}
        return data

    return call, key, root, pending, status


def test_analysis_authorization_and_shared_lock(analysis_app, monkeypatch):
    from pyramid import analysis
    from pyramid.annotation import jobs

    call, key, root, pending, status = analysis_app
    route = "/api/analysis/build"
    assert status()["state"] == "idle"
    assert call("/api/analysis", request_headers={"Host": "other.test"})[0] == 403
    assert call(route, b"{}")[0] == 403
    assert call(route, b"{}", "invalid")[0] == 403
    for field in ("Host", "Origin"):
        assert call(route, b"{}", key, request_headers={field: "other.test"})[0] == 403
    assert call(route + "/job", b"{}", key)[0] == 404
    with jobs.progress(root, "current", None):
        assert call(route, b"{}", key)[0] == 409
    assert pending == []

    def build(base, *, seed, custom_path, progress):
        assert base == root and seed == 42 and custom_path is None
        progress("分类中")
        assert status()["message"] == "分类中"
        return {"run": "test-run"}

    monkeypatch.setattr(analysis, "build", build)
    code, _, body = call(
        route, b"{}", key, request_headers={"Content-Type": "application/json"}
    )
    assert code == 202 and json.loads(body) == {"started": True}
    assert status()["state"] == "running"
    for path in (route, "/api/run", "/api/annotate/current", "/api/ego2robot/build"):
        assert call(path, b"{}", key)[0] == 409
    pending.pop()()
    assert status()["state"] == "complete" and status()["run"] == "test-run"
    assert call("/api/run", b"", key)[0] == 200


def _recipe(**updates):
    return {
        "schema": "pyramid-motion-pairs-v1",
        "token": "test-batch",
        "seed": 2**32 - 1,
        "summary_sha256": "a" * 64,
        "probabilities": {"umi/dataset/clip1": 0.6, "umi/dataset/clip2": 0.4},
        **updates,
    }


def test_analysis_recipe_lifetime_and_error_recovery(analysis_app, monkeypatch):
    from pyramid import analysis

    call, key, root, pending, status = analysis_app
    route = "/api/analysis/build"
    raw = json.dumps({"recipe": _recipe(recipe="custom")}).encode()
    paths = []

    def build(base, *, seed, custom_path, progress):
        assert base == root and seed == 2**32 - 1
        assert custom_path.is_file() and not custom_path.is_relative_to(root)
        assert custom_path.stat().st_mode & 0o077 == 0
        paths.append(custom_path)
        assert json.loads(custom_path.read_bytes()) == _recipe(recipe="custom")
        assert status()["run"] is None
        if len(paths) == 2:
            analysis.read_custom(
                custom_path, dict(token="stale", summary_sha256="a" * 64), seed
            )
        assert (
            analysis.read_custom(custom_path, _recipe(), seed)
            == _recipe()["probabilities"]
        )
        return dict(run="analysis-run")

    monkeypatch.setattr(analysis, "build", build)
    for expected in ("complete", "error", "complete"):
        assert (
            call(
                route,
                raw,
                key,
                request_headers={"Content-Type": "application/json; charset=UTF-8"},
            )[0]
            == 202
        )
        assert status()["state"] == "running" and status()["run"] is None
        pending.pop()()
        assert not paths[-1].exists() and not paths[-1].parent.exists()
        assert status()["state"] == expected
        if expected == "error":
            assert status()["run"] is None and "不匹配" in status()["message"]
        else:
            assert status()["run"] == "analysis-run"


def test_analysis_refuses_invalid_envelopes(analysis_app):
    call, key, _, pending, status = analysis_app
    route = "/api/analysis/build"
    bad = [
        b"",
        b"{",
        b"\xff",
        b"null",
        b"true",
        b"[]",
        b'{"recipe":{}}',
        b'{"recipe":null}',
        b'{"path":"recipe.json"}',
        b'{"recipe":"file.json"}',
        b'{"seed":42}',
        b'{"recipe":{},"recipe":{}}',
        json.dumps({"recipe": _recipe()})
        .replace('"umi/dataset/clip1"', '"umi/dataset/clip2"')
        .encode(),
    ]
    invalid = [
        _recipe(path="/tmp/anything"),
        _recipe(schema=True),
        _recipe(summary_sha256=42),
        _recipe(recipe=None),
        _recipe(token=[]),
        *[_recipe(seed=seed) for seed in (True, 0.3, -1, 2**32, None, "42")],
        *[
            _recipe(probabilities=probs)
            for probs in (
                [],
                {},
                {"": 1},
                {"a": True},
                {"a": "0.5"},
                {"a": -1},
                {"a": 1.01},
                {"a": float("nan")},
                {"a": float("inf")},
            )
        ],
    ]
    bad.extend(json.dumps({"recipe": obj}).encode() for obj in invalid)
    for body in bad:
        assert call(route, body, key)[0] == 400
    for headers in (
        {"Content-Length": 5},
        {"Content-Length": 2 * 1024**2 + 1},
        {"Content-Type": "text/plain"},
        {"Transfer-Encoding": "chunked"},
    ):
        assert call(route, b"{}", key, request_headers=headers)[0] == 400
    assert not pending and status()["state"] == "idle"
    assert call("/api/run", b"", key)[0] == 200

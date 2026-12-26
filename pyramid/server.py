"""Loopback only. No remote upload, no arbitrary commands or paths from the browser."""

import hashlib
import json
import re
import secrets
import threading
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

from .pipeline import PROJECT, queue, run


_ANALYSIS_MAX_BYTES = 2 * 1024**2


def _analysis_recipe(raw):
    """Validate the browser envelope. The builder verifies lineage and train membership."""

    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("配比包含重复字段或片段 ID")
        return obj

    body = json.loads(raw.decode("utf-8"), object_pairs_hook=unique)
    if body == {}:
        return None
    if not isinstance(body, dict) or set(body) != {"recipe"}:
        raise ValueError("请提交空对象或包含 recipe 的 JSON 对象")
    recipe = body["recipe"]
    required = {"schema", "token", "seed", "summary_sha256", "probabilities"}
    if not isinstance(recipe, dict) or not required <= recipe.keys() <= required | {"recipe"}:
        raise ValueError("配比字段不完整或包含未知字段")
    for field in recipe.keys() - {"seed", "probabilities"}:
        if not isinstance(recipe[field], str) or not 0 < len(recipe[field]) <= 256:
            raise ValueError("配比中的版本、批次、摘要和名称必须是非空字符串")
    seed = recipe["seed"]
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("随机种子应为 32 位非负整数")
    probs = recipe["probabilities"]
    if (
        not isinstance(probs, dict)
        or not probs
        or any(
            not 0 < len(k) <= 512 or type(v) not in (int, float) or not 0 <= v <= 1
            for k, v in probs.items()
        )
    ):
        raise ValueError("采样概率必须按片段 ID 指定，取值范围为 0 到 1")
    return recipe


def serve(args):
    base = args.output.resolve()
    bootstrap = not (base / "index.html").exists()
    strict_platform = bool(getattr(args, "platform", False))
    if bootstrap:
        if strict_platform:
            from .annotation.config import Settings
            from .platform import PlatformRunError, run as run_platform

            try:
                report = run_platform(
                    queue(),
                    base,
                    args.qa_dir,
                    config=Settings.load(getattr(args, "config", None)),
                )
            except PlatformRunError as exc:
                raise RuntimeError(exc.report.get("error", "三层流程启动失败")) from exc
            if report["status"] not in ("succeeded", "succeeded_with_quarantine"):
                raise RuntimeError("三层流程没有生成可浏览的结果")
        elif not run(queue(), base, args.qa_dir)["rows"]:
            raise RuntimeError(
                "No converted episodes. Run python -m pyramid run --input ADAPTER PATH "
                "or python -m scripts.demo_release and serve --output demo-output."
            )
    host = f"127.0.0.1:{args.port}"
    key = secrets.token_hex(20)
    lock = threading.Lock()

    from .annotation import jobs
    from .annotation.config import Settings
    from .annotation.driver import annotate, source_dir

    cfg = Settings.load(getattr(args, "config", None))
    auto = bool(getattr(args, "annotate", False)) or strict_platform
    job = {"state": "idle"}
    from . import ego2robot

    replay = {"state": "idle"}
    analysis = dict(live=True, state="idle", message="", run=None)
    assets = {
        "/ego2robot": "e2r.html",
        "/ego2robot/": "e2r.html",
        "/ego2robot/app.js": "e2r.js",
        "/ego2robot/scene.js": "e2r_scene.js",
        "/ego2robot/style.css": "e2r.css",
    }

    def rebuild():
        def progress(message):
            replay.update(state="running", message=message)

        try:
            meta = ego2robot.build(base, progress)
            replay.update(state="complete", message=f"已同步 {len(meta['clips'])} 个片段")
        except Exception as exc:
            replay.update(state="error", message=str(exc)[:300])
        finally:
            lock.release()

    def analyze(recipe):
        def progress(message):
            analysis.update(state="running", message=message)

        try:
            from .analysis import build

            if recipe is None:
                result = build(base, seed=42, custom_path=None, progress=progress)
            else:
                # The browser supplies only data. Keep the private recipe outside
                # the served workspace and close it before the builder reopens it.
                with TemporaryDirectory(prefix="pyramid-analysis-") as tmp:
                    with NamedTemporaryFile(dir=tmp, suffix=".json", mode="w", delete=False) as f:
                        json.dump(recipe, f, allow_nan=False)
                    result = build(
                        base, seed=recipe["seed"], custom_path=Path(f.name), progress=progress
                    )
            analysis.update(state="complete", message="分析结果已更新", run=result["run"])
        except Exception as exc:
            analysis.update(state="error", message=str(exc)[:350])
        finally:
            lock.release()

    def status():
        choices = []
        for group in ("current", "merged", "hifi-part"):
            try:
                if (source_dir(base, group) / "manifest.jsonl").is_file():
                    choices.append(group)
            except (OSError, ValueError, KeyError):
                pass
        report = base / "annotations/current.json"
        return dict(
            **(jobs.active(base) or job),
            sources=choices,
            auto=auto,
            strict_platform=strict_platform,
            mode=cfg.mode,
            tracker=cfg.tracker,
            model=cfg.model,
            latest=json.loads(report.read_bytes()) if report.exists() else None,
        )

    def start_annotation(source):
        # The caller holds the conversion lock. The worker releases it on completion.
        nonlocal job

        def progress(done, total, episode):
            nonlocal job
            job = dict(state="running", source=source, done=done, total=total, episode=episode)

        def work():
            nonlocal job
            try:
                result = annotate(base, cfg, source, progress=progress)
                verified = None
                if strict_platform:
                    from .annotation.driver import verify

                    verified = verify(base)
                job = dict(
                    state="complete" if result["rows"] else "error",
                    source=source,
                    token=result["token"],
                    totals=result["totals"],
                    errors=len(result["errors"]),
                    warnings=len(result.get("warnings", [])),
                    verified=verified,
                    error=result["errors"][0]["error"] if result["errors"] else "",
                )
            except Exception as exc:
                job = {"state": "error", "error": str(exc)[:350]}
            finally:
                lock.release()

        progress(0, 0, "")
        worker = threading.Thread(target=work, name="pyramid-annotation", daemon=True)
        worker.start()

    class Handler(SimpleHTTPRequestHandler):
        extensions_map = {
            **SimpleHTTPRequestHandler.extensions_map,
            ".mp4": "video/mp4",
            ".jsonl": "application/x-ndjson",
        }

        def __init__(self, *a, **kw):
            super().__init__(*a, directory=str(base), **kw)

        def end_headers(self):
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Cache-Control", "no-store")
            super().end_headers()

        def data(self, d, status=200):
            raw = json.dumps(d, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def list_directory(self, path):
            self.send_error(403)

        def send_head(self):
            p = Path(self.translate_path(self.path))
            self.remaining = None
            if self.headers.get("Host") != host:
                self.send_error(403)
                return None
            media = re.fullmatch(r"/ego2robot/files/([0-9a-f]{16})/([^/]+)", self.path)
            if self.path in assets or media:
                try:
                    p = (
                        ego2robot.file_for(base, *media.groups())
                        if media
                        else PROJECT / "frontend" / assets[self.path]
                    )
                    if p.suffix != ".mp4":
                        stream = p.open("rb")
                        self.send_response(200)
                        self.send_header("Content-Type", self.guess_type(str(p)))
                        self.send_header("Content-Length", str(p.stat().st_size))
                        if p.suffix == ".html":
                            self.send_header(
                                "Content-Security-Policy",
                                "default-src 'self'; style-src 'self' 'unsafe-inline'; "
                                "object-src 'none'; base-uri 'none'; frame-ancestors 'none'",
                            )
                        self.end_headers()
                        return stream
                except (OSError, ValueError, KeyError):
                    self.send_error(404)
                    return None
            elif (
                not p.resolve().is_relative_to(base)
                or (p.is_dir() and p != base)
                or ".work" in p.resolve().parts
                or (
                    p != base
                    and p.name != "trace.js"
                    and p.suffix
                    not in {".mp4", ".parquet", ".json", ".jsonl", ".html", ".png", ".jpg"}
                )
            ):
                self.send_error(403)
                return None
            if p.suffix == ".mp4" and p.is_file():
                # Safari probes the first bytes, then requests arbitrary spans for seeking.
                total = p.stat().st_size
                start, end = 0, total - 1
                span = self.headers.get("Range")
                if span:
                    match = re.fullmatch(r"bytes=(\d{0,18})-(\d{0,18})", span)
                    if not match or not any(match.groups()):
                        self.send_error(400)
                        return None
                    left, right = match.groups()
                    if left:
                        start = int(left)
                        if right:
                            end = min(end, int(right))
                    else:
                        start = max(0, total - int(right))
                    if start > end:
                        self.send_response(416)
                        self.send_header("Content-Range", f"bytes */{total}")
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                        return None
                stream = p.open("rb")
                stream.seek(start)
                self.remaining = end - start + 1
                self.send_response(206 if span else 200)
                self.send_header("Content-Type", "video/mp4")
                self.send_header("Accept-Ranges", "bytes")
                if span:
                    self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
                self.send_header("Content-Length", str(self.remaining))
                self.end_headers()
                return stream
            return super().send_head()

        def copyfile(self, source, outputfile):
            if self.remaining is None:
                return super().copyfile(source, outputfile)
            while self.remaining:
                chunk = source.read(min(self.remaining, 1024 * 256))
                if not chunk:
                    break
                outputfile.write(chunk)
                self.remaining -= len(chunk)

        def do_GET(self):
            if self.path == "/api/analysis" and self.headers.get("Host") == host:
                return self.data(analysis.copy())
            if self.path == "/api/ego2robot" and self.headers.get("Host") == host:
                try:
                    return self.data(dict(job=replay.copy(), data=ego2robot.current(base)))
                except (KeyError, OSError, ValueError) as exc:
                    return self.data(dict(job=dict(state="error", message=str(exc)), data=None))
            if self.path == "/favicon.ico" and self.headers.get("Host") == host:
                self.send_response(204)
                self.end_headers()
                return
            if self.path == "/api/info" and self.headers.get("Host") == host:
                return self.data({"key": key})
            if self.path == "/api/annotation-status" and self.headers.get("Host") == host:
                return self.data(status())
            if self.path == "/api/platform-status" and self.headers.get("Host") == host:
                from .platform import read as read_platform

                return self.data(read_platform(base) or {"status": "idle"})
            super().do_GET()

        def do_POST(self):
            if (
                self.headers.get("Host") != host
                or self.headers.get("Origin") != "http://" + host
                or self.headers.get("X-Pyramid") != key
            ):
                return self.send_error(403)
            annotation = re.fullmatch(r"/api/annotate/(current|merged|hifi-part)", self.path)
            if not annotation and self.path not in [
                "/api/run",
                "/api/analysis/build",
                "/api/ego2robot/build",
                "/api/import/umi",
                "/api/import/ego",
            ]:
                return self.send_error(404)
            if jobs.active(base) or not lock.acquire(blocking=False):
                return self.data({"error": "正在转换、标注或生成报告，请稍后重试"}, 409)
            created = None
            background = False
            try:
                if self.path == "/api/analysis/build":
                    if (
                        self.headers.get("Transfer-Encoding")
                        or len(self.headers.get_all("Content-Length", [])) != 1
                    ):
                        raise ValueError("请指定唯一的请求长度")
                    size = int(self.headers["Content-Length"])
                    if not 0 < size <= _ANALYSIS_MAX_BYTES:
                        raise ValueError("分析请求为空或超过 2 MiB")
                    if (
                        self.headers.get("Content-Type")
                        and self.headers.get_content_type() != "application/json"
                    ):
                        raise ValueError("请使用 application/json 提交配比")
                    raw = self.rfile.read(size)
                    if len(raw) != size:
                        raise ValueError("分析请求不完整")
                    recipe = _analysis_recipe(raw)
                    analysis.update(state="running", message="准备分析最新标注", run=None)
                    try:
                        threading.Thread(
                            target=analyze, args=(recipe,), name="pyramid-analysis", daemon=True
                        ).start()
                    except Exception as exc:
                        analysis.update(state="error", message=str(exc)[:350])
                        raise
                    background = True
                    return self.data({"started": True}, 202)
                if self.path == "/api/ego2robot/build":
                    replay.update(state="running", message="准备回放")
                    threading.Thread(target=rebuild, name="pyramid-ego2robot", daemon=True).start()
                    background = True
                    return self.data({"started": True}, 202)
                if annotation:
                    source = annotation[1]
                    if source not in status()["sources"]:
                        raise ValueError("找不到该数据批次")
                    start_annotation(source)
                    background = True
                    return self.data({"started": True, "source": source}, 202)
                pending = None
                if self.path != "/api/run":
                    from . import ego, umi

                    kind = self.path.rsplit("/", 1)[1]
                    ext = ".mp4" if kind == "ego" else ".json"
                    size = int(self.headers.get("Content-Length", 0))
                    if not 0 < size <= (128 if kind == "ego" else 32) * 1024**2:
                        raise ValueError("文件为空或超出大小限制")
                    raw = self.rfile.read(size)
                    if len(raw) != size:
                        raise ValueError("文件不完整")
                    name = "input_" + hashlib.sha256(raw).hexdigest()[:20] + ext
                    folder = PROJECT / "inbox" / kind
                    folder.mkdir(parents=True, exist_ok=True)
                    pending = folder / name
                    if pending.exists():
                        raise ValueError("该文件已导入")
                    with TemporaryDirectory() as temp:
                        tmp = Path(temp) / name
                        tmp.write_bytes(raw)
                        if kind == "umi":
                            json.loads(raw)
                        (sample,) = list((ego if kind == "ego" else umi).load(tmp))
                        from .storage import slug

                        old = json.loads((base / "current.json").read_text())["token"]
                        if any(
                            r["id"] == slug(sample)
                            for r in json.loads((base / "runs" / old / "audit.json").read_text())[
                                "rows"
                            ]
                        ):
                            raise ValueError("当前目录已包含该片段")
                    with pending.open("xb") as f:
                        created = pending
                        f.write(raw)
                result = run(queue(), base, args.qa_dir)
                if pending and not any(r["id"] == slug(sample) for r in result["rows"]):
                    raise ValueError("新文件未完成转换，请查看隔离记录")
                created = None
                if auto and result["rows"]:
                    start_annotation("current")
                    background = True
                self.data(dict(count=len(result["rows"]), errors=result["errors"]))
            except Exception as exc:
                if created:
                    created.unlink(missing_ok=True)
                self.data({"error": str(exc)[:500]}, 400)
            finally:
                if not background:
                    lock.release()

    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    if bootstrap and auto and not strict_platform:
        lock.acquire()
        start_annotation("current")
    print("http://" + host + "/", flush=True)
    if args.open:
        webbrowser.open("http://" + host + "/")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()

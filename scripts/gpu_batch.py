"""Two GPU replicas per role. Run from the project root with python -m scripts.gpu_batch."""

import argparse
import hashlib
import json
import os
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from http.client import HTTPException
from pathlib import Path
from queue import Queue
from threading import Event
from urllib.parse import urlsplit

from pyramid.annotation import driver, language, temporal
from pyramid.annotation.config import Settings
from pyramid.storage import save, digest


class WorkerClient(language.Client):
    """Normalize exact JSON scalar spellings in the GPU wire format before validation."""

    @staticmethod
    def parse_message(content):
        obj = json.loads(content)
        if not isinstance(obj, dict):
            return obj
        steps = obj.get("steps")
        if isinstance(steps, list):
            for step in steps:
                if isinstance(step, dict):
                    value = step.get("last_event")
                    if isinstance(value, str) and value in {str(i) for i in range(1, 11)}:
                        step["last_event"] = int(value)
        for key in (
            "goal_supported",
            "outcome_supported",
            "actions_supported",
            "object_ok",
            "action_ok",
            "end_ok",
            "supported",
        ):
            if key not in obj:
                continue

            def boolean(v):
                return json.loads(v) if v in ("true", "false") else v

            value = obj[key]
            obj[key] = [boolean(v) for v in value] if isinstance(value, list) else boolean(value)
        return obj


class Pool:
    """Each worker processes one image prompt at a time. Only validated JSON is cached."""

    def __init__(self, endpoint, model, timeout, cache):
        self.model = model
        self.interrupted = Event()
        self.cache = cache
        cache.mkdir(parents=True, exist_ok=True)
        self.workers = Queue()
        port = urlsplit(endpoint).port
        metadata = []
        for index in [port, port + 2]:
            base = f"http://127.0.0.1:{index}/api"
            meta = language.request(base + "/tags", timeout=8)["models"][0]
            if (
                meta["name"] != model
                or not meta.get("digest")
                or meta["worker_sha256"] != digest(Path(__file__).with_name("gpu_vlm.py"))
            ):
                raise RuntimeError(f"推理服务版本或模型不一致 {index}")
            metadata.append(meta)
            self.workers.put(WorkerClient(base + "/chat", model, timeout))
        if metadata[0] != metadata[1]:
            raise RuntimeError(f"副本不一致 {model}")
        self.meta = metadata[0]
        self.digest = self.meta["digest"]
        self.version = [
            language.PROMPT_VERSION,
            digest(Path(language.__file__)),
            digest(Path(temporal.__file__)),
            digest(Path(__file__)),
            self.meta,
        ]

    def ask(self, text, images, form):
        key = hashlib.sha256(
            json.dumps([self.version, text, images, form], sort_keys=True).encode()
        ).hexdigest()
        file = self.cache / (key + ".json")
        if file.is_file():
            saved = json.loads(file.read_bytes())
            if saved["key"] != key:
                raise ValueError("模型结果缓存键不匹配")
            return language.validate(saved["answer"], form)
        engine = self.workers.get()
        try:
            start = time.monotonic()
            if self.interrupted.is_set():
                raise ConnectionError("推理服务中断")
            for attempt in range(3):
                try:
                    answer = engine.ask(text, images, form)
                    break
                except (OSError, HTTPException, ValueError) as exc:
                    if isinstance(exc, ValueError) and "视觉模型返回 HTTP" not in str(exc):
                        raise
                    if attempt == 2:
                        self.interrupted.set()
                        raise
                    time.sleep(1 + attempt)
            temp = self.cache / (uuid.uuid4().hex + ".tmp")
            save(temp, {"key": key, "answer": answer})
            temp.replace(file)
            print(
                self.model,
                next(iter(form["properties"])),
                key[:8],
                round(time.monotonic() - start, 2),
                flush=True,
            )
            return answer
        finally:
            self.workers.put(engine)


def evaluate(root, cfg, engines, selected, out):
    """Calibration is isolated. It never advances the annotation pointer or publishes JSONL."""
    base = driver.source_dir(root, "merged")
    rows = [json.loads(s) for s in (base / "manifest.jsonl").read_bytes().splitlines()]
    rows = [r for r in rows if r["id"] in selected]
    if {r["id"] for r in rows} != set(selected):
        raise ValueError("未找到试跑片段")
    out.mkdir(parents=True, exist_ok=False)
    save(
        out / "run.json",
        dict(
            config=cfg.public(), models=[c.meta for c in engines], episodes=selected, publish=False
        ),
    )
    print(str(out), flush=True)

    def run(row):
        folder = out / row["id"]
        folder.mkdir(parents=True)
        item = driver.process(driver.allowed_unit(root, base, row), folder, row, cfg, engines)
        print("evaluated", row["id"], item["counts"], flush=True)

    with ThreadPoolExecutor(cfg.video_workers) as pool:
        list(pool.map(run, rows))


def require_complete(run, gen, judge):
    if gen.interrupted.is_set() or judge.interrupted.is_set() or run["errors"]:
        raise RuntimeError(f"推理中断或片段处理失败，保留上批结果。{run['errors'][:3]}")
    if not any(row["counts"]["subtasks"] for row in run["rows"]):
        raise RuntimeError("本批没有通过的子任务，未切换默认批次")


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/gpu.json")
    parser.add_argument("--workspace", type=Path, default=Path("workspace"))
    parser.add_argument("--probe", action="store_true", help="同模型试跑，只能写入诊断目录")
    parser.add_argument("--only", action="append", help="试跑片段 ID")
    args = parser.parse_args()
    if bool(args.only) != args.probe:
        parser.error("--probe requires explicit --only, production uses the merged manifest")
    root = args.workspace.resolve()
    cfg = Settings.load(args.config)
    cache = root / "gpu" / "responses"
    gen = Pool(cfg.endpoint, cfg.model, cfg.timeout, cache)
    if args.probe:
        cfg = replace(cfg, judge_model=cfg.model, judge_endpoint=cfg.endpoint)
        evaluate(root, cfg, (gen, gen), args.only, root / "gpu" / "probes" / uuid.uuid4().hex[:10])
        return
    judge = Pool(cfg.judge_endpoint, cfg.judge_model, cfg.timeout, cache)
    if judge.digest == gen.digest:
        raise ValueError("生成与复核模型必须不同")
    run = driver.annotate(
        root,
        cfg,
        source="merged",
        engines=(gen, judge),
        before_commit=lambda result: require_complete(result, gen, judge),
    )
    save(
        root / "gpu" / (run["token"] + ".json"),
        dict(
            models=[gen.meta, judge.meta],
            abd_cache_sha256=digest(Path(cfg.abd_cache) / "manifest.json"),
        ),
    )
    print(run["token"], run.get("totals"), run["errors"], run.get("warnings"), flush=True)
    if run["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

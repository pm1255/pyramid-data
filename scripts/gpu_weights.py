"""Resume ModelScope safetensors downloads and verify against the repository SHA-256."""

import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests


def digest(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch_range(job):
    path, start, stop, size, url = job
    for n in range(5):
        try:
            with requests.get(
                url, headers={"Range": f"bytes={start}-{stop - 1}"}, timeout=(15, 60), stream=True
            ) as response:
                response.raise_for_status()
                if (
                    response.status_code != 206
                    or response.headers.get("Content-Range") != f"bytes {start}-{stop - 1}/{size}"
                ):
                    raise ValueError("unexpected range")
                with path.open("r+b") as stream:
                    stream.seek(start)
                    for chunk in response.iter_content(1024 * 1024):
                        if stream.tell() + len(chunk) > stop:
                            raise ValueError("oversized range")
                        stream.write(chunk)
                    if stream.tell() != stop:
                        raise ValueError("incomplete range")
            return start, stop
        except (requests.RequestException, ValueError) as exc:
            print(path, start, type(exc).__name__, flush=True)
            if n == 4:
                raise RuntimeError(f"download failed at {start}") from None
            time.sleep(2**n)


def fetch_model(scale):
    model = f"Qwen3-VL-{scale}-Instruct"
    directory = Path(model)
    directory.mkdir(exist_ok=True)
    manifest = Path(scale + ".json")
    if not manifest.exists():
        response = requests.get(
            f"https://www.modelscope.cn/api/v1/models/Qwen/{model}/repo/files?Revision=master&Recursive=true",
            timeout=40,
        )
        response.raise_for_status()
        manifest.write_bytes(response.content)
    files = {}
    for item in json.loads(manifest.read_bytes())["Data"]["Files"]:
        name = item["Path"]
        if name != Path(name).name or not name.endswith((".txt", ".json", ".safetensors")):
            continue
        files[name] = item["Sha256"]
        output = directory / name
        if output.exists():
            if digest(output) != item["Sha256"]:
                raise ValueError(f"SHA256 mismatch: {output}")
            continue
        part = output.with_suffix(output.suffix + ".part")
        part.touch(exist_ok=True)
        url = f"https://www.modelscope.cn/models/Qwen/{model}/resolve/master/{name}"
        size = int(item["Size"])
        checkpoint = part.with_suffix(".offset")
        first = int(checkpoint.read_text()) if checkpoint.exists() else part.stat().st_size
        if not 0 <= first <= size:
            raise ValueError("invalid offset")
        print(time.ctime(), output, first, size, flush=True)
        if size < 8 * 1024 * 1024:
            response = requests.get(url, timeout=90)
            response.raise_for_status()
            part.write_bytes(response.content)
        else:
            checkpoint.write_text(str(first))
            block = 64 * 1024 * 1024
            jobs = [(part, i, min(i + block, size), size, url) for i in range(first, size, block)]
            with ThreadPoolExecutor(12) as pool:
                for a, b in pool.map(fetch_range, jobs):
                    temp = checkpoint.with_suffix(".tmp")
                    temp.write_text(str(b))
                    temp.replace(checkpoint)
                    print(time.ctime(), output, b, size, flush=True)
        if part.stat().st_size != size or digest(part) != item["Sha256"]:
            raise ValueError(f"SHA256 mismatch: {part}")
        part.replace(output)
        checkpoint.unlink(missing_ok=True)
    (directory / "verified.sha256.json").write_text(json.dumps(files, sort_keys=True))
    print(time.ctime(), "verified", model, flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    for scale in ("4B", "8B"):
        fetch_model(scale)

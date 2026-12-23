"""Fetch pinned public safetensors and configuration files. Never execute remote code."""

import argparse
import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile


def verify(p, meta):
    if p.stat().st_size != meta["bytes"]:
        return False
    with p.open("rb") as f:
        if meta["sha256"]:
            return hashlib.file_digest(f, "sha256").hexdigest() == meta["sha256"]
        obj = b"blob " + str(meta["bytes"]).encode() + b"\0" + f.read()
        return hashlib.sha1(obj).hexdigest() == meta["blob"]


def fetch(spec):
    repo, rev, name, meta = spec
    dest = args.root / repo.split("/")[-1] / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() or args.verify_only:
        if not verify(dest, meta):
            raise ValueError(f"Bad local checksum: {dest}")
        return
    with NamedTemporaryFile(dir=dest.parent, delete=False) as tmp:
        path = Path(tmp.name)
    try:
        for revision in [rev, "main"]:
            cmd = [
                "curl",
                "-fsSL",
                "--proto",
                "=https",
                "--retry",
                "2",
                "--connect-timeout",
                "15",
                "--max-time",
                "360",
                "--max-filesize",
                str(max(65536, meta["bytes"])),
                "-o",
                str(path),
                f"https://{args.host}/{repo}/resolve/{revision}/{name}",
            ]
            if subprocess.run(cmd).returncode == 0 and verify(path, meta):
                path.replace(dest)
                print("Verified", dest, flush=True)
                return
        raise ValueError(f"Check download: {dest}")
    finally:
        path.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--host", choices=["huggingface.co", "hf-mirror.com"], default="huggingface.co"
    )
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[1] / ".models"
    )
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--depth", action="store_true", help="Select the metric depth and camera models")
    args = parser.parse_args()
    pins = json.loads(Path(__file__).with_name(
        "rgb-depth-models.json" if args.depth else "vision-models.json"
    ).read_text())
    with ThreadPoolExecutor(max_workers=5) as pool:
        list(
            pool.map(
                fetch, [(r, d["rev"], n, m) for r, d in pins.items() for n, m in d["files"].items()]
            )
        )
    print("All model files verified")

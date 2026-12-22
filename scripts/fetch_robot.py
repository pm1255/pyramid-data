"""Get SO follower episode/task indexes and the first trajectory shard, no videos."""

import argparse
import hashlib
import os
import subprocess
import tempfile
from pathlib import Path

REPO = "yangxinye/real_so101_record_v1"
REVISION = "849b10956137a72fa86f2accbb85ec0f4d585d51"
DEFAULT_PATH = Path(__file__).resolve().parents[1] / "sources" / "robot"
FILES = {
    "meta/info.json": "924c0679b14018e340322641b68a5e44257fe605c63f5b50d523be2fac1efd94",
    "meta/tasks.parquet": "75f39d26e49f34e7c031d46a68ebf1670bb248bf785cd97805884843a23a4464",
    "meta/episodes/chunk-000/file-000.parquet": "6cbf90bcaea0c7272227d28bcb24b46a4c773e4d0393d28a990a622afb0b41de",
    "data/chunk-000/file-000.parquet": "191fc7b54056c152cb103b7aae028db39d3dbcf9d0598f710210b97b2a64b737",
}


def check(path: Path, expected: str) -> None:
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"SHA-256 校验失败，保留现有文件。{path}")


def fetch(root: Path, *, mirror: bool = False, verify_only: bool = False) -> None:
    host = "hf-mirror.com" if mirror else "huggingface.co"
    base = f"https://{host}/datasets/{REPO}/resolve/{REVISION}"
    for name, digest in FILES.items():
        target = root / name
        if target.exists() or verify_only:
            check(target, digest)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=target.parent) as temp:
                tmp = Path(temp) / target.name
                subprocess.run(
                    [
                        "curl",
                        "-q",
                        "--fail",
                        "--silent",
                        "--show-error",
                        "--location",
                        "--proto",
                        "=https",
                        "--proto-redir",
                        "=https",
                        "--retry",
                        "2",
                        "--connect-timeout",
                        "10",
                        "--max-time",
                        "90",
                        "--max-filesize",
                        "200000",
                        "--output",
                        str(tmp),
                        f"{base}/{name}",
                    ],
                    check=True,
                )
                check(tmp, digest)
                os.link(tmp, target)
        print("SHA-256 OK", name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--mirror", action="store_true", help="Use hf-mirror.com")
    parser.add_argument("--verify-only", action="store_true", help="Offline checksum check")
    args = parser.parse_args()
    fetch(args.output, mirror=args.mirror, verify_only=args.verify_only)

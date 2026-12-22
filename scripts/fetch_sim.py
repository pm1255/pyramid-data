"""Fetch exactly episode 0 of LeRobot's MIT-licensed ALOHA sim transfer dataset."""

import argparse
import hashlib
import os
import subprocess
import tempfile
from pathlib import Path

REVISION = "8f81f044cbc65d9c1efbe5a302e8f9f4c16a86ed"
REPOSITORY = "datasets/lerobot/aloha_sim_transfer_cube_human"
DEFAULT_PATH = Path(__file__).resolve().parents[1] / "sources" / "sim"
# Pinned at LeRobot v2.1, where each episode has its own video and parquet.
FILES = {
    "meta/info.json": "8f10c5ee8a58bbebbf31fdb8548c3b4e8af346690c8b8a036152ca2e7044a1a6",
    "meta/tasks.jsonl": "97645f5276fc9db0aba3617d2c4a541b94dcb73653d1d56643bcb3086583c693",
    "meta/episodes.jsonl": "ccc43077314365e2bab846ceafefa329f097737bbb14e537d293d1126e8465b5",
    "data/chunk-000/episode_000000.parquet": "032a360d852afe64860b41d28ba2bc60737753362b985aee3ad3ca3bf43967cc",
    "videos/chunk-000/observation.images.top/episode_000000.mp4": "ef794082f52304f1b4a7ed6be6e4a44db075e604baa99b1a353cafb52dd7ef0a",
}


def check(path: Path, expected: str) -> None:
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != expected:
        raise ValueError(f"SHA-256 校验失败，保留现有文件。{path} 实际值 {digest}")


def fetch(root: Path, *, mirror: bool = False, verify_only: bool = False) -> None:
    host = "hf-mirror.com" if mirror else "huggingface.co"
    base = f"https://{host}/{REPOSITORY}/resolve/{REVISION}"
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
                        "2000000",
                        "--output",
                        str(tmp),
                        f"{base}/{name}",
                    ],
                    check=True,
                )
                check(tmp, digest)
                os.link(tmp, target)  # publish only verified data, never replace a local file
        print("SHA-256 OK", name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--mirror", action="store_true", help="Use hf-mirror.com")
    parser.add_argument("--verify-only", action="store_true", help="Offline checksum check")
    args = parser.parse_args()
    fetch(args.output, mirror=args.mirror, verify_only=args.verify_only)

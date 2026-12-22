"""Fetch two complete, unmodified EgoTouch chest-camera clips and their task labels."""

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path

DEFAULT_PATH = Path(__file__).resolve().parents[1] / "sources" / "ego"
REPO = "easyminnn/egotouch-lerobot"
REVISION = "4d1b2671674b14a7df346724c4533666ca3ad69b"
INDEX_HASH = "ab2cb0af882a326cb864504a23816f7e29898cfd543029c44a2f5a2de3118574"
# Selected from meta/episodes.jsonl at REVISION, with SHA-256 from the Git LFS pointers.
CLIPS = {
    905: (
        "Home/put misc items into cabinet",
        353,
        "554c9d1caa9c1af123f377bc75d729f401d22ac10a10c8fe847a848dba300943",
    ),
    1096: (
        "Home/use microwave",
        328,
        "57c5d6c0b629671acb27a09d82e38c88fb52dc7e1fc53cb1faa29a0a1890dd38",
    ),
}


def description(index: int) -> dict:
    task, length, digest = CLIPS[index]
    source = f"videos/chunk-{index // 1000:03d}/observation.images.main/episode_{index:06d}.mp4"
    return {
        "dataset": "egotouch",
        "key": f"ep{index:06d}",
        "task": task,
        "length": length,
        "fps": 30,
        "camera_mount": "chest",
        "source": REPO,
        "revision": REVISION,
        "source_video": source,
        "source_episode": index,
        "source_has_action": False,
        "source_index_sha256": INDEX_HASH,
        "url": f"https://huggingface.co/datasets/{REPO}/blob/{REVISION}/{source}",
        "license": "MIT",
        "sha256": digest,
    }


def _check(file: Path, expected: str) -> None:
    with file.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"{file}: SHA-256 mismatch")


def fetch(root: Path, *, mirror: bool = False, verify_only: bool = False) -> None:
    host = "hf-mirror.com" if mirror else "huggingface.co"
    if not verify_only:
        root.mkdir(parents=True, exist_ok=True)
    for index in CLIPS:
        info = description(index)
        video = root / Path(info["source_video"]).name
        sidecar = video.with_suffix(".json")
        if sidecar.exists() or verify_only:
            if json.loads(sidecar.read_text(encoding="utf-8")) != info:
                raise ValueError(f"{sidecar}: unexpected metadata, left unchanged")
        if video.exists() or verify_only:
            _check(video, info["sha256"])
        else:
            url = f"https://{host}/datasets/{REPO}/resolve/{REVISION}/{info['source_video']}"
            with tempfile.TemporaryDirectory(dir=root) as scratch:
                tmp = Path(scratch) / "clip.part"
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
                        "4000000",
                        "--output",
                        str(tmp),
                        url,
                    ],
                    check=True,
                )
                _check(tmp, info["sha256"])
                os.link(tmp, video)
        if not verify_only and not sidecar.exists():
            with sidecar.open("x", encoding="utf-8") as out:
                json.dump(info, out, ensure_ascii=False, indent=2)
                out.write("\n")
        print("SHA-256 OK", video.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--mirror", action="store_true", help="Use hf-mirror.com")
    parser.add_argument("--verify-only", action="store_true", help="Check local files offline")
    args = parser.parse_args()
    fetch(args.output, mirror=args.mirror, verify_only=args.verify_only)

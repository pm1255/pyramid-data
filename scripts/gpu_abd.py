"""Pack content-addressed single-view inputs or import the remote VAGA-ABD result archive."""

import argparse
import io
import json
import re
import sys
import tarfile
from pathlib import Path
from pyramid.annotation import driver, geometry, vision
from pyramid.annotation.config import Settings
from pyramid.storage import read_unit, digest, DATA, save


def inputs(root, cfg):
    base = driver.source_dir(root, "merged")
    entries = [json.loads(s) for s in (base / "manifest.jsonl").read_bytes().splitlines()]
    for index in driver._video_indices(root, base, entries, cfg):
        row = entries[index]
        unit = driver.allowed_unit(root, base, row)
        ep = read_unit(unit)
        sidecar = geometry.load_evidence(ep, cfg, digest(unit / DATA))
        ep.videos.update(driver.extra_cameras(ep, cfg, sidecar))
        views = vision._views(ep.videos)
        if set(views) != {"--main"}:
            raise ValueError("Only one main camera is supported")
        video = Path(views["--main"])
        yield row["id"], digest(video), video, ep


def pack(items):
    jobs = []
    seen = set()
    with tarfile.open(fileobj=sys.stdout.buffer, mode="w|", dereference=True) as output:
        for ep_id, key, video, ep in items:
            if key in seen:
                continue
            seen.add(key)
            member = tarfile.TarInfo(key + ".mp4")
            member.size = video.stat().st_size
            member.mode = 0o600
            with video.open("rb") as stream:
                output.addfile(member, stream)
            jobs.append(
                json.dumps(
                    dict(
                        id=key,
                        views={"main": {"path": member.name}},
                        frame_count=len(ep.timestamps),
                    )
                )
            )
            print(ep_id, key, file=sys.stderr)
        data = ("\n".join(jobs) + "\n").encode()
        info = tarfile.TarInfo("jobs.jsonl")
        info.size = len(data)
        output.addfile(info, io.BytesIO(data))


def receive(items, target):
    if target.exists():
        raise FileExistsError(target)
    expected = {k + suffix for _, k, _, _ in items for suffix in (".json", ".npz")}
    staging = target.with_name(target.name + ".partial")
    staging.mkdir(parents=True, exist_ok=False)
    hashes = {}
    with tarfile.open(fileobj=sys.stdin.buffer, mode="r|*") as source:
        for member in source:
            if not re.fullmatch(r"scores/[0-9a-f]{64}\.(json|npz)", member.name):
                continue
            name = Path(member.name).name
            if name not in expected:
                continue
            if name in hashes or not member.isfile() or not 0 < member.size <= 4 * 1024**2:
                raise ValueError("Invalid VAGA result")
            file = staging / name
            file.write_bytes(source.extractfile(member).read())
            hashes[name] = digest(file)
    if expected != hashes.keys():
        raise ValueError(f"Missing results {expected - hashes.keys()}")
    save(staging / "manifest.json", dict(model_sha256=vision.ABD_SHA256, files=hashes))
    total = 0
    for ep_id, key, video, ep in items:
        events = vision.abd_cached(ep, staging)
        print(ep_id, len(ep.timestamps), len(events))
        total += len(events)
    staging.rename(target)
    print("boundaries", total)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("pack", "receive", "check"))
    parser.add_argument("--config", default="configs/gpu.json")
    parser.add_argument("--workspace", type=Path, default=Path("workspace"))
    parser.add_argument("--only", action="append")
    args = parser.parse_args()
    if not args.only:
        parser.error("specify each approved public episode with --only")
    cfg = Settings.load(args.config)
    items = [item for item in inputs(args.workspace.resolve(), cfg) if item[0] in args.only]
    if set(args.only) != {item[0] for item in items}:
        raise ValueError("selected episodes not available")
    if args.action == "pack":
        pack(items)
    elif args.action == "receive":
        receive(items, Path(cfg.abd_cache))
    else:
        for ep_id, key, video, ep in items:
            print(ep_id, len(vision.abd_cached(ep, cfg.abd_cache)))


if __name__ == "__main__":
    main()

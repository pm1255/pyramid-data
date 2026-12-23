"""List contiguous two-hand detections and optionally extract a matched 30 Hz video."""

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.export_transfer import prepare_clip


def spans(valid):
    if valid.ndim != 2 or valid.shape[1] != 2 or not np.isin(valid, (0, 1)).all():
        raise ValueError("Expected a binary N x 2 hand mask")
    transition = np.diff(np.r_[0, valid.all(axis=1), 0])
    runs = zip(
        np.flatnonzero(transition == 1), np.flatnonzero(transition == -1), strict=True
    )
    return sorted(((int(b - a), int(a), int(b)) for a, b in runs), reverse=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "tracks", type=Path, help="Full-video NPZ from scripts.e2r_rgb_hands"
    )
    p.add_argument("--movie", type=Path)
    p.add_argument(
        "--frames", nargs=2, type=int, metavar=("START", "STOP"), help="Exclusive stop"
    )
    p.add_argument("--output", type=Path, help="New folder for rgb.mp4 and hands.npz")
    args = p.parse_args()
    extract = [args.movie, args.frames, args.output]
    if any(extract) and not all(extract):
        p.error("Extraction requires --movie, --frames and --output together")
    with np.load(args.tracks, allow_pickle=False) as data:
        valid = data["valid"]
    rows = spans(valid)
    print(
        json.dumps(
            dict(
                frames=len(valid),
                both=sum(n for n, _, _ in rows),
                spans=[dict(start=a, stop=b, length=n) for n, a, b in rows],
            )
        )
    )
    if args.output:
        prepare_clip(args.movie, args.tracks, args.output, *args.frames)


if __name__ == "__main__":
    main()

"""Offline RGB experiment: per-frame indoor depth and multiview camera estimates.

The two models predict different scales. These estimates are kept separate
from the action pipeline. Use the pinned third-party checkout in guides/experiments.md.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np

from scripts.fetch_vision import verify

ROOT = Path(__file__).resolve().parents[1]
PINS = Path(__file__).with_name("rgb-depth-models.json")
INDOOR = "Depth-Anything-V2-Metric-Indoor-Small-hf"


def verify_models(folder):
    pins = json.loads(PINS.read_bytes())
    for repo, pin in pins.items():
        for name, meta in pin["files"].items():
            file = folder / repo.split("/")[-1] / name
            if not file.is_file() or not verify(file, meta):
                raise ValueError(
                    f"Missing or changed model file {file}. Run scripts.fetch_vision --depth."
                )
    return {repo: pin["rev"] for repo, pin in pins.items()}


def read(movie, width):
    if width < 1:
        raise ValueError("Width must be positive")
    cap = cv2.VideoCapture(str(movie))
    frames = []
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not 0 < fps <= 240 or count < 2:
            raise ValueError(
                "Expected a short constant-frame-rate clip with at least two frames"
            )
        for i in range(count):
            ok, bgr = cap.read()
            if not ok or abs(cap.get(cv2.CAP_PROP_POS_MSEC) - i * 1000 / fps) > 1:
                raise ValueError(f"Frame or timestamp mismatch at {i}")
            h, w = bgr.shape[:2]
            if w != width:
                bgr = cv2.resize(
                    bgr,
                    (width, max(1, round(h * width / w))),
                    interpolation=cv2.INTER_AREA,
                )
            if frames and frames[0].shape != bgr.shape:
                raise ValueError("Changing frame shape")
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        if cap.read()[0]:
            raise ValueError("Extra frames beyond declared duration")
    finally:
        cap.release()
    return frames, fps


def pack(frames, width):
    import torch

    h, w = frames[0].shape[:2]
    height = max(1, round(width * h / (w * 14))) * 14
    pixels = np.stack(
        [cv2.resize(f, (width, height), interpolation=cv2.INTER_AREA) for f in frames]
    )
    x = torch.from_numpy(pixels).permute(0, 3, 1, 2).float() / 255
    mean = torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
    std = torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]
    return ((x - mean) / std).contiguous()


def metric(frames, models, device):
    from transformers import DepthAnythingForDepthEstimation

    net = (
        DepthAnythingForDepthEstimation.from_pretrained(
            models / INDOOR, local_files_only=True, use_safetensors=True
        )
        .to(device)
        .eval()
    )
    values = []
    for i in range(0, len(frames), 6):
        x = pack(frames[i : i + 6], 448).to(device)
        d = net(pixel_values=x).predicted_depth.float().cpu().numpy()
        if not np.isfinite(d).all() or np.any(d <= 0):
            raise ValueError("Nonpositive or nonfinite depth")
        values.append(d)
    return np.concatenate(values)


def keyframes(n):
    if n < 2:
        raise ValueError("Need at least two frames")
    return np.linspace(0, n - 1, min(26, n)).round().astype(int)


def multiview(frames, models, source, device):
    # Only use the backbone and camera decoder. No 3DGS export dependencies.
    config = source / "depth_anything_3/configs/da3-small.yaml"
    if not config.is_file():
        raise ValueError("Expected the pinned Depth-Anything-3 source checkout")
    sys.path.insert(0, str(source))
    from depth_anything_3.cfg import load_config, create_object
    from safetensors.torch import load_file

    # This checkout decorates affine_inverse with torch.jit.script. In PyTorch
    # builds without TorchScript, run the same tensor function in eager mode.
    import torch
    from contextlib import nullcontext
    from unittest.mock import patch

    eager = (
        nullcontext()
        if hasattr(torch.jit, "script")
        else patch.object(torch.jit, "script", lambda fn: fn, create=True)
    )
    with eager:
        net = create_object(load_config(str(config)))
    state = load_file(str(models / "DA3-SMALL/model.safetensors"))
    # Upstream shares the LayerNorm across four auxiliary levels. Safetensors
    # serializes the shared parameters once. Restore only proven aliases.
    state = {k.removeprefix("model."): v for k, v in state.items()}
    shared = {}
    for key, parameter in net.named_parameters(remove_duplicate=False):
        if key in state:
            shared[id(parameter)] = state[key]
    for key, parameter in net.named_parameters(remove_duplicate=False):
        if id(parameter) in shared:
            state.setdefault(key, shared[id(parameter)])
    net.load_state_dict(state, strict=True)
    net = net.to(device).eval()
    indices = keyframes(len(frames))
    x = pack([frames[i] for i in indices], 336).to(device)
    pred = net(x[None], ref_view_strategy="middle")
    k = pred.intrinsics[0].float().cpu().numpy().copy()
    h, w = frames[0].shape[:2]
    k[:, 0, :] *= w / x.shape[-1]
    k[:, 1, :] *= h / x.shape[-2]
    return dict(
        keyframes=indices,
        relative=pred.depth[0].float().cpu().numpy(),
        K=k,
        extrinsic=pred.extrinsics[0].float().cpu().numpy(),
    )


def check_cache(path, digest, wh, count, fps, revisions):
    with np.load(path, allow_pickle=False) as cache:
        if (
            str(cache["sha256"]) != digest
            or list(cache["wh"]) != list(wh)
            or float(cache["fps"]) != fps
            or "models" not in cache
            or json.loads(str(cache["models"])) != revisions
        ):
            raise ValueError("Existing cache identifies a different movie or model")
        depth = cache["depth"]
        if (
            depth.ndim != 3
            or len(depth) != count
            or not np.isfinite(depth).all()
            or np.any(depth <= 0)
        ):
            raise ValueError("Invalid cached depth")


def run(args, device):
    start = time.monotonic()
    rev = verify_models(args.models)
    with args.movie.open("rb") as movie:
        sha = hashlib.file_digest(movie, "sha256").hexdigest()
    frames, fps = read(args.movie, args.width)
    wh = frames[0].shape[1::-1]
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    cache = out / "metric.npz"
    if cache.is_file():
        check_cache(cache, sha, wh, len(frames), fps, rev)
    else:
        depth = metric(frames, args.models, device)
        np.savez(cache, depth=depth, fps=fps, sha256=sha, wh=wh, models=json.dumps(rev))
    cameras = multiview(frames, args.models, args.da3.resolve() / "src", device)
    for name, value in cameras.items():
        if len(value) != len(cameras["keyframes"]) or not np.isfinite(value).all():
            raise ValueError(f"Invalid {name}")
    np.savez(out / "camera.npz", **cameras, sha256=sha)
    record = dict(
        rgb_sha256=sha,
        models=rev,
        frames=len(frames),
        fps=fps,
        wh=wh,
        device=device,
        calibration="predicted",
        camera_scale="relative",
        trainable=False,
        seconds=time.monotonic() - start,
    )
    (out / "depth.json").write_text(
        json.dumps(record, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(record))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--movie", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--models", type=Path, default=ROOT / ".models")
    p.add_argument("--da3", type=Path, default=ROOT / "third_party/Depth-Anything-3")
    p.add_argument("--width", type=int, default=768)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    group.add_argument("--cpu", dest="device", action="store_const", const="cpu")
    args = p.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch

    if sys.platform == "darwin":
        torch.backends.mkldnn.enabled = False
    torch.set_num_threads(min(torch.get_num_threads(), 5))
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA unavailable. Install a CUDA-enabled PyTorch build or pass --cpu")
    with torch.inference_mode():
        run(args, device)


if __name__ == "__main__":
    main()

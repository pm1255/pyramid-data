"""Local RGB-only camera compensation, human removal and approximate plate reconstruction.

Run scripts/e2r_rgb_clean.py --help for usage; see evidence/rgb-inference/cache.
The only source inputs are the 905 bundle input.mp4 and the Humanola demonstration
MP4. Grounding DINO is loaded strictly from local files. Humanola also consumes
only the uv and valid outputs of the separate RGB MediaPipe pass. No video
input is sent to a remote model. These examples use clip-specific appearance
priors and conventional image synthesis, not measured background truth.
Use --cache to repeat the clean-up with previously computed detector boxes.
The cache key includes the SHA256 of the MP4 bytes (ZIP member 0/input.mp4).

Examples from the project root:

  .venv/bin/python scripts/e2r_rgb_clean.py --cache --profile 905 --movie INPUT.zip --output RUN/905
  .venv/bin/python scripts/e2r_rgb_clean.py --cache --profile humanola --movie evidence/hands/demo.mp4 --hands RGB_HANDS.npz --output RUN/humanola

RGB_HANDS.npz must contain valid(T,2) and uv(T,2,21,2) in original pixel units.
T.npy transforms [u, v, 1] in each processed frame to the 2D reference view
named in summary.json. It provides no metric depth or camera extrinsics.
"""

from __future__ import annotations

import argparse
import hashlib
from tempfile import TemporaryDirectory
import json
import os
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "evidence" / "rgb-inference" / "cache"
PROMPTS = {
    "905": "a black glove. a human hand. a human arm. black wrist strap.",
    "humanola": "a person. a human hand. a forearm. a black wristband. a white shirt.",
}
os.environ["HF_HUB_OFFLINE"] = "1"
cv2.setNumThreads(3)


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def video(name, p):
    cap = cv2.VideoCapture(str(p))
    images = []
    fps = cap.get(cv2.CAP_PROP_FPS)
    original = (
        int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    )
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if name == "humanola":
            frame = cv2.resize(frame, (768, 480), interpolation=cv2.INTER_AREA)
        images.append(frame)
    cap.release()
    if not np.isfinite(fps) or fps <= 0 or len(images) < 2 or min(original) < 2:
        raise ValueError("Unexpected RGB input time axis")
    return images, fps, original


def detect(name, frames):
    import torch
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    torch.set_num_threads(4)
    path = str(ROOT / ".models/grounding-dino-tiny")
    proc = AutoProcessor.from_pretrained(path, local_files_only=True)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(
        path, local_files_only=True, use_safetensors=True
    ).eval()
    out = {}
    spacing = 10 if name == "905" else 25
    for i in sorted(set(range(0, len(frames), spacing)) | {len(frames) - 1}):
        img = frames[i]
        inputs = proc(
            images=img[:, :, ::-1].copy(), text=PROMPTS[name], return_tensors="pt"
        )
        with torch.inference_mode():
            pred = model(**inputs)
        result = proc.post_process_grounded_object_detection(
            pred,
            input_ids=inputs.input_ids,
            threshold=0.16,
            text_threshold=0.15,
            target_sizes=[img.shape[:2]],
        )[0]
        out[i] = [
            (
                round(float(result["scores"][j]), 3),
                result["text_labels"][j],
                result["boxes"][j].round().int().tolist(),
            )
            for j in result["scores"].argsort(descending=True)[:10]
        ]
    return out


def ellipse(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def foreground(frames, key):
    """Fuse forward and backward dense DIS flow at intermediate frames."""
    h, w = frames[0].shape[:2]
    indices = sorted(key)
    if indices[0] != 0 or indices[-1] != len(frames) - 1:
        raise ValueError("Missing segmentation keyframes")
    gray = [
        cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (w // 2, h // 2))
        for f in frames
    ]
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    dis.setVariationalRefinementIterations(1)
    xy = np.stack(np.meshgrid(np.arange(w), np.arange(h)), axis=-1).astype(np.float32)

    def carry(first, last):
        step = 1 if first < last else -1
        m = key[first].astype(np.float32)
        result = {first: m}
        for i in range(first + step, last + step, step):
            flow = dis.calc(gray[i], gray[i - step], None)
            field = xy + cv2.resize(flow, (w, h)) * 2
            m = cv2.remap(
                m, field, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
            )
            result[i] = m
        return result

    masks = np.zeros((len(frames), h, w), np.uint8)
    for a, b in zip(indices[:-1], indices[1:]):
        left, right = carry(a, b), carry(b, a)
        for i in range(a, b + 1):
            ratio = (i - a) / (b - a)
            p = left[i] * (1 - ratio) + right[i] * ratio
            if a == 0:
                p = np.maximum(p, 0.4 * right[i])
            masks[i] |= (p > 0.21).astype(np.uint8)
    return masks


def background_motion(frames, masks):
    """Map each frame to a common view using only directly visible background."""
    gray = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
    h, w = gray[0].shape
    ref = int(np.argmin(masks.sum(axis=(1, 2))))

    def features(i):
        m = 255 * (1 - cv2.dilate(masks[i], ellipse(6)))
        k, d = detector.detectAndCompute(gray[i], m)
        return np.asarray([p.pt for p in k], np.float32), d

    detector = cv2.SIFT_create(nfeatures=1100, contrastThreshold=0.015)
    matcher = cv2.BFMatcher()
    target, desc = features(ref)
    out = []
    for i, f in enumerate(gray):
        source, s = features(i)
        good = [
            a
            for a, b in matcher.knnMatch(s, desc, k=2)
            if a.distance < 0.73 * b.distance
        ]
        M = None
        if len(good) >= 5:
            p = source[[m.queryIdx for m in good]]
            q = target[[m.trainIdx for m in good]]
            M, inliers = cv2.estimateAffinePartial2D(
                p, q, method=cv2.RANSAC, ransacReprojThreshold=4.0
            )
            if M is not None and (
                inliers.sum() < 5 or not 0.65 < np.linalg.det(M[:, :2]) < 1.55
            ):
                M = None
        if M is None:
            M = out[-1] if out else np.eye(2, 3)
        out.append(M)
    return np.array(out)


def grid_preview(path, images, count=12):
    h, w = images[0].shape[:2]
    small = [
        cv2.resize(images[i], (360, round(h * 360 / w)), interpolation=cv2.INTER_AREA)
        for i in np.linspace(0, len(images) - 1, count).astype(int)
    ]
    cv2.imwrite(
        str(path), np.vstack([np.hstack(small[i : i + 3]) for i in range(0, count, 3)])
    )


def hand_support(name, masks, hands):
    """Extend hand masks using only RGB MediaPipe landmarks if available."""
    if hands is not None:
        valid, uv = hands
        for i, m in enumerate(masks):
            for pts in uv[i, valid[i]]:
                if np.isfinite(pts).all():
                    hull = cv2.convexHull(np.round(pts).astype(np.int32))
                    cv2.fillConvexPoly(m, hull, 1)
                    cv2.polylines(m, [hull], True, 1, 10)
    for i, m in enumerate(masks):
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, ellipse(7))
        # Fill internal islands (fingers, sensor attachments and thin cables).
        count, labels, stats, _ = cv2.connectedComponentsWithStats(1 - m)
        fill = stats[:, cv2.CC_STAT_AREA] < (9000 if name == "905" else 1600)
        fill[0] = False
        m[fill[labels]] = 1
        masks[i] = cv2.dilate(m, ellipse(7 if name == "905" else 5))
    return masks


def mask_preview(out, frames, masks):
    arr = []
    for i in np.linspace(0, len(frames) - 1, 18).astype(int):
        f = frames[i].copy()
        m = masks[i].astype(bool)
        f[m] = f[m] // 2 + [0, 0, 124]
        arr.append(f)
    grid_preview(out / "masks.jpg", arr, len(arr))


def warp(arr, M, shape, back=False):
    flags = cv2.INTER_LINEAR | (cv2.WARP_INVERSE_MAP if back else 0)
    return cv2.warpAffine(arr, M, shape[::-1], flags=flags)


def fill_rgb(image, bad):
    """Smooth low-frequency fallback, shared by all frames in an atlas."""
    if not bad.any():
        return image
    h, w = bad.shape
    scaled = cv2.resize(image, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
    small = cv2.resize(
        bad.astype(np.uint8), (w // 4, h // 4), interpolation=cv2.INTER_AREA
    )
    small = cv2.dilate(small, ellipse(1))
    finish = cv2.inpaint(scaled, small, 3, cv2.INPAINT_NS)
    finish = cv2.resize(finish, (w, h), interpolation=cv2.INTER_CUBIC)
    out = image.copy()
    out[bad] = finish[bad]
    return out


def atlas(frames, masks, ms):
    h, w = masks.shape[1:]
    # Use 2D similarity registration on the observed background. A larger
    # canvas than the reference frame provides support at the image borders.
    H, W = h + h // 2, w + w // 2
    ms = ms.copy()
    ms[:, :, 2] += [w // 4, h // 4]
    ids = np.linspace(0, len(frames) - 1, 25).astype(int)
    layers = []
    for i in ids:
        clear = 255 * (1 - cv2.dilate(masks[i], ellipse(3)))
        good = warp(clear, ms[i], (H, W)) == 255
        img = warp(frames[i], ms[i], (H, W))
        layers.append((img, good))
    # Robust median of directly observed colours, in strips to bound RAM.
    base = np.zeros((H, W, 3), np.uint8)
    count = np.zeros((H, W), np.uint8)
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for y in range(0, H, 36):
            row = slice(y, y + 36)
            obs = np.stack([im[row] for im, _ in layers]).astype(np.float32)
            valid = np.stack([ok[row] for _, ok in layers])
            count[row] = valid.sum(axis=0)
            obs[~valid] = np.nan
            base[row] = np.nan_to_num(np.nanmedian(obs, axis=0)).astype(np.uint8)
    return fill_rgb(base, count == 0), count, ms


def landmarks_humanola(frames, raw, hands):
    """Interpolate detected wristband centres and constrain them by hand keypoints."""
    h, w = frames[0].shape[:2]
    seq = []
    for k, rows in raw.items():
        person = next((b for score, label, b in rows if "person" in label), None)
        if person is None:
            continue
        bands = [
            np.array([(x + x2) / 2, (y + y2) / 2, x2 - x, y2 - y])
            for s, label, (x, y, x2, y2) in rows
            if "wristband" in label and s > 0.27
        ]
        if len(bands) < 2:
            continue
        bands = sorted(bands[:2], key=lambda b: b[0])
        seq.append((int(k), np.array(bands).ravel().tolist() + person))
    if not seq:
        raise ValueError("Humanola profile requires detected wristbands and a person")
    ts, samples = zip(*seq)
    pred = np.stack(
        [np.interp(np.arange(len(frames)), ts, q) for q in np.array(samples).T], 1
    )
    valid, uv = hands
    masks = []
    for i, frame in enumerate(frames):
        m = np.zeros((h, w), np.uint8)
        x, y, x2, y2 = pred[i, -4:].astype(int)
        band = pred[i, :8].reshape(2, 4)
        b, g, r = cv2.split(frame.astype(np.int16))
        skin = ((r - g > 8) & (r - b > 15) & (g - b > 1)).astype(np.uint8)
        dark = (cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) < 58).astype(np.uint8)
        centers = []
        for side, (bx, by, bw, bh) in enumerate(band):
            pts = uv[i, side]
            offset = -1 if side == 0 else 1
            if not valid[i, side]:
                pts = np.array([[bx - offset * bw * 0.4, by - 0.9 * bh]])
            wrist = pts[0]
            hull = cv2.convexHull(np.rint(pts).astype(np.int32))
            cv2.fillConvexPoly(m, hull, 1)
            cv2.polylines(m, [hull], True, 1, 16)
            # Nearby dark strap refines the temporally interpolated detection.
            cx, cy = np.rint([bx, by]).astype(int)
            roi = np.zeros_like(m)
            cv2.circle(roi, (cx, cy), int(bw * 0.66), 1, -1)
            ys, xs = np.nonzero(roi & dark)
            if len(xs) > 100:
                cx, cy = int(xs.mean()), int(ys.mean())
            centers.append((cx, cy))
            cv2.line(m, tuple(wrist.round().astype(int)), (cx, cy), 1, int(bw * 0.62))
            cv2.circle(m, (cx, cy), int(0.5 * bw), 1, -1)
            cv2.circle(roi, (cx, cy), int(0.82 * bw), 1, -1)
            m |= roi & dark
            arm = np.zeros_like(m)
            cv2.line(
                arm,
                (cx, cy),
                (x + int(bw * 0.5) if side == 0 else x2 - int(bw * 0.5), h),
                1,
                int(bw * 1.8),
            )
            arm[:cy] = 0
            m |= arm & skin
        (lx, ly), (rx, ry) = centers
        torso = np.array([(lx, ly), (rx, ry), (rx + 20, h), (lx - 20, h)])
        area = np.zeros_like(m)
        cv2.fillConvexPoly(area, torso, 1)
        area[: int(min(ly, ry))] = 0
        m |= area & dark
        m[int(max(ly, ry)) :, lx:rx] = 1
        ys, xs = np.nonzero(area & dark)
        if len(ys) > 100:
            m[int(np.percentile(ys, 35)) :, lx:rx] = 1
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, ellipse(7))
        masks.append(m)
    return np.array(masks)


def glove_grab(frames, raw):
    """Grounded glove and arm proposals refined by local contrast graph cuts."""
    h, w = frames[0].shape[:2]
    anchors = {}
    for i, rows in raw.items():
        frame = frames[int(i)]
        b, g, r = cv2.split(frame.astype(np.int16))
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        dark = hsv[:, :, 2] < 104
        # Skin visible through glove openings or connected to the wrist.
        skin = (
            (r - b > 16)
            & (r - g > 6)
            & (g - b > 0)
            & (r > 155)
            & (b > 100)
            & (hsv[:, :, 1] < 135)
        )
        arm = np.zeros((h, w), np.uint8)
        near = np.zeros_like(arm)
        fg = np.zeros_like(arm)
        for score, text, box in rows:
            x, y, x2, y2 = box
            if min(x, y, w - x2) < 3 or score < 0.194:
                continue
            if "arm" in text and y2 > 0.96 * h and 0.12 * w < x2 - x < 0.8 * w:
                arm[y:y2, x:x2] = 1
            if not any(k in text for k in ("glove", "strap", "hand")) or y2 < h * 0.24:
                continue
            near[y:y2, x:x2] = 1
            if score > 0.25:
                cv2.ellipse(
                    fg,
                    ((x + x2) // 2, (y + y2) // 2),
                    ((x2 - x) // 4, (y2 - y) // 4),
                    0,
                    0,
                    360,
                    1,
                    -1,
                )
        search = cv2.dilate(near | arm, ellipse(10))
        sure = (fg.astype(bool) & dark) | (skin & arm.astype(bool))
        m = np.where(search, cv2.GC_PR_BGD, cv2.GC_BGD).astype(np.uint8)
        m[((near > 0) & dark) | ((search > 0) & skin)] = cv2.GC_PR_FGD
        m[sure] = cv2.GC_FGD
        cv2.grabCut(frame, m, None, None, None, 3, cv2.GC_INIT_WITH_MASK)
        seg = (m & 1).astype(np.uint8)
        # Retain dark accessories protruding from gloves on lighter surfaces.
        close = cv2.dilate(seg, ellipse(30)).astype(bool)
        seg[close & dark & (near > 0)] = 1
        # Discard background outside the glove proposals unless supported
        # by forearm colour or thin attached dark accessories.
        near = cv2.dilate(near, ellipse(12)).astype(bool)
        seg[~near & ~skin & (arm == 0)] = 0
        seg[near & (hsv[:, :, 2] > 145) & ~skin & (arm == 0)] = 0
        seg[close & skin] = 1
        cable = (hsv[:, :, 2] < 65).astype(np.uint8) & arm
        seg |= cable & cv2.dilate(seg, ellipse(14))
        seg = cv2.morphologyEx(seg, cv2.MORPH_CLOSE, ellipse(8))
        anchors[int(i)] = cv2.morphologyEx(seg, cv2.MORPH_CLOSE, ellipse(5))
    return anchors


def floor_extend(plate, count):
    """Infer a flat neutral floor texture from exposed tile regions.

    Missing areas have no recoverable ground truth. Synthesize from one
    registered background view so inferred texture stays attached to the scene.
    """
    h, w = count.shape
    ys, xs = np.indices((h, w))
    hsv = cv2.cvtColor(plate, cv2.COLOR_BGR2HSV)
    white = (hsv[:, :, 1] < 46) & (hsv[:, :, 2] > 142) & (count >= 2) & (ys > h // 2)
    white = cv2.morphologyEx(white.astype(np.uint8), cv2.MORPH_CLOSE, ellipse(4))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(white)
    if n < 2:
        return plate
    floor = (labels == np.argmax(stats[1:, 4]) + 1).astype(np.uint8)
    dist = cv2.distanceTransform(floor, cv2.DIST_L2, 5)
    q, p = np.unravel_index(dist.argmax(), dist.shape)
    r = int(0.67 * dist.max())
    if r < 12:
        return plate
    # The upper envelope of the connected floor patch provides the table edge.
    x = np.flatnonzero(floor.any(0))
    y = np.argmax(floor[:, x], 0)
    use = y < np.percentile(y, 60)
    if use.sum() < 2:
        return plate
    vx, vy, x0, y0 = cv2.fitLine(
        np.stack([x[use], y[use]], 1).astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01
    ).reshape(-1)
    slope = np.clip(vy / vx, -0.4, 0.4)
    edge = y0 + (xs - x0) * slope
    texture = plate[q - r : q + r, p - r : p + r]
    source = cv2.remap(
        texture,
        (xs - p + r).astype(np.float32),
        (ys - q + r).astype(np.float32),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    # Reduce illumination and contrast in unobserved areas further from the donor.
    distance = np.abs(xs - p) / w
    darkening = np.clip(1.0 - 1.05 * distance, 0.57, 1.0)
    target = source * darkening[:, :, None]
    hole = (count < 2) & (ys > edge) & (xs > p - w * 0.32) & (xs < p + w * 0.1)
    alpha = cv2.GaussianBlur(hole.astype(np.float32), (19, 19), 4.0)[:, :, None]
    return np.clip(plate * (1.0 - alpha) + target * alpha, 0, 255).astype(np.uint8)


def torso_boxes(raw, height):
    """Only accept bottom-edge shirts across every sampled detection frame."""
    bottom = {
        frame: [r for r in rows if "shirt" in r[1] and r[2][3] >= .95 * height]
        for frame, rows in raw.items()
    }
    return bottom if all(bottom.values()) else {}


def refine(name, frames, masks, raw, *, skip_shirt=False):
    # Only the white-shirt tabletop take needs the extra torso rectangle.
    # On a laundry take the shirt may itself be the manipulated object.
    if name == "humanola" and skip_shirt:
        return masks
    if name == "905":
        for i, (frame, m) in enumerate(zip(frames, masks)):
            h, w = m.shape
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            # Also catch partial dark gloves entering or exiting at the boundary.
            dark = (gray < 70).astype(np.uint8)
            count, labs, stats, _ = cv2.connectedComponentsWithStats(dark)
            ids = np.unique(labs[-3:])
            ids = ids[
                (stats[ids, cv2.CC_STAT_AREA] > 100)
                & (stats[ids, cv2.CC_STAT_AREA] < h * w * 0.18)
            ]
            if len(ids):
                m |= cv2.dilate(np.isin(labs, ids).astype(np.uint8), ellipse(12))
            # Most foreground has a dark glove or arm entry. Remove small islands.
            count, labs, stats, _ = cv2.connectedComponentsWithStats(m)
            keep = stats[:, cv2.CC_STAT_AREA] > 0.004 * h * w
            keep[0] = False
            m[:] = keep[labs]
    else:
        samples = []
        for k, rows in raw.items():
            shirt = next(r[2] for r in rows if "shirt" in r[1])
            samples.append((int(k), shirt))
        ids, boxes = zip(*samples)
        box = np.stack(
            [np.interp(np.arange(len(frames)), ids, p) for p in np.array(boxes).T], 1
        )
        for i, (frame, m) in enumerate(zip(frames, masks)):
            h, w = m.shape
            x, y, x2, y2 = box[i].astype(int)
            m[y - 14 :, x - 24 : x2 + 24] = 1
            # Suppress the dark strap/equipment between both arms.
            dark = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) < 62
            local = np.zeros_like(m)
            local[y - int((h - y) * 0.6) :, x - 12 : x2 + 12] = 1
            m |= cv2.dilate((dark & local).astype(np.uint8), ellipse(7))
            m[:] = cv2.morphologyEx(m, cv2.MORPH_CLOSE, ellipse(10))
    return masks


def render(name, frames, fps, masks, ms, raw, out, provenance, *, skip_shirt=False):
    import av
    from fractions import Fraction

    shape = frames[0].shape[:2]
    h, w = shape
    masks = refine(name, frames, masks, raw, skip_shirt=skip_shirt)
    # A door closing changes background geometry. Detect the transition from
    # the area of bright surfaces in the upper half, not from task metadata.
    if name == "905":
        brightness = np.array(
            [
                (cv2.cvtColor(f[: h // 2], cv2.COLOR_BGR2GRAY) > 190).mean()
                for f in frames
            ]
        )
        split = int(np.argmax(brightness > np.percentile(brightness, 30) + 0.15))
        split = split if 0 < split < len(frames) - 1 else len(frames)
    else:
        split = len(frames)
    plate, count, _ = atlas(frames[:split], masks[:split], ms[:split])
    if name == "humanola":
        plate = floor_extend(plate, count)
    cv2.imwrite(str(out / "plate_pre.jpg"), plate)
    mats = ms.copy()
    mats[:, :, 2] += [w // 4, h // 4]
    ids = set(np.linspace(0, len(frames) - 1, 18).astype(int))
    previews = []
    missing = total = 0

    with av.open(str(out / "clean.next.mp4"), "w") as enc:
        stream = enc.add_stream(
            "libx264", rate=Fraction(str(fps)), options={"preset": "fast", "crf": "17"}
        )
        stream.codec_context.width = w
        stream.codec_context.height = h
        stream.codec_context.pix_fmt = "yuv420p"
        for i, (f, m, A) in enumerate(zip(frames, masks, mats)):
            candidate = warp(plate, A, shape, True)
            support = warp(count, A, shape, True)
            if i >= split:
                # Never borrow a pre-change image inside a moving door.
                candidate = fill_rgb(f, m.astype(bool))
                support[:] = 0
            elif name == "905":
                # Preserve structures whose colours are consistent with the atlas.
                same = np.max(cv2.absdiff(f, candidate), axis=2) < 24
                static = (same & (support >= 3)).astype(np.uint8)
                static = cv2.morphologyEx(static, cv2.MORPH_OPEN, ellipse(3))
                static = cv2.erode(static, ellipse(3))
                static[:] = static & (cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) > 50)
                m[static > 0] = 0
            alpha = cv2.GaussianBlur(m.astype(np.float32), (15, 15), 2.3)[:, :, None]
            result = np.clip(f * (1 - alpha) + candidate * alpha, 0, 255).astype(
                np.uint8
            )
            if i in ids:
                previews.append(result)
            missing += int(((support == 0) & (m > 0)).sum())
            total += int(m.sum())
            packet = av.VideoFrame.from_ndarray(result, format="bgr24")
            for p in stream.encode(packet):
                enc.mux(p)
        for p in stream.encode():
            enc.mux(p)
    grid_preview(out / "result.jpg", previews, 18)
    mask_preview(out, frames, masks)
    with av.open(str(out / "clean.next.mp4")) as stream:
        if abs(float(stream.streams.video[0].average_rate) - fps) > 1e-5:
            raise ValueError("Output FPS mismatch")
        n = 0
        for frame in stream.decode(video=0):
            if (frame.width, frame.height) != (w, h) or abs(
                frame.time - n / fps
            ) > 1e-4:
                raise ValueError("Output size or presentation time mismatch")
            n += 1
        if n != len(frames) or masks.shape != (n, h, w) or not masks.any((1, 2)).all():
            raise ValueError("Incomplete video or masks")
    np.save(out / "mask.next.npy", masks.astype(bool))
    (out / "mask.next.npy").replace(out / "mask.npy")
    (out / "clean.next.mp4").replace(out / "clean.mp4")
    summary = dict(
        name=name,
        frames=len(frames),
        width=w,
        height=h,
        fps=fps,
        detector="grounding-dino-tiny",
        foreground="GrabCut + DIS" if name == "905" else "MediaPipe + RGB regions",
        masked_fraction=float(masks.mean()),
        spatial_fill_fraction_of_mask=missing / total,
        camera_change_frame=split if split < len(frames) else None,
        reconstruction="SIFT registration and median atlas with spatial fill",
        observed_ground_truth=False,
        **provenance,
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)


def rgb_hands(path, n, original, target):
    if path is None:
        return None
    with np.load(path, allow_pickle=False) as data:
        valid = data["valid"].astype(bool)
        uv = data["uv"]
    if (
        valid.shape != (n, 2)
        or uv.shape != (n, 2, 21, 2)
        or not np.isfinite(uv[valid]).all()
    ):
        raise ValueError("Expected per-frame valid(T,2) and RGB uv(T,2,21,2) landmarks")
    sx, sy = target[0] / original[0], target[1] / original[1]
    return valid, uv * (sx if sx == sy else np.array([sx, sy]))


def run(name, movie, hand_path, out, cache_dir=None, *, skip_shirt=False, auto_shirt=False):
    """Regenerate from the RGB input, with an optional source-verified DINO cache."""
    if not movie.is_file() or movie.suffix.lower() not in (".mp4", ".zip"):
        raise ValueError("Supply a local MP4 or a bundle ZIP containing 0/input.mp4")
    if name == "humanola" and hand_path is None:
        raise ValueError("Humanola requires --hands from the RGB MediaPipe pass")
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as stage:
        p = movie
        if p.suffix.lower() == ".zip":
            p = Path(stage) / "input.mp4"
            with ZipFile(movie) as z:
                p.write_bytes(z.read("0/input.mp4"))
        digest = sha256(p)
        frames, fps, original = video(name, p)
    h, w = frames[0].shape[:2]
    hands = rgb_hands(hand_path, len(frames), original, (w, h))
    meta = dict(
        profile=name,
        source_sha256=digest,
        detector="grounding-dino-tiny",
        width=w,
        height=h,
        frames=len(frames),
        fps=fps,
    )
    if cache_dir is not None:
        cache = json.loads((cache_dir / (name + ".json")).read_bytes())
        if any(cache.get(key) != value for key, value in meta.items()):
            raise ValueError(
                "DINO cache does not match source SHA256, profile or time axis"
            )
        rows = cache["boxes"]
    else:
        os.environ.setdefault("MPLCONFIGDIR", str(out.resolve() / "mpl"))
        rows = detect(name, frames)
    rows = dict(sorted(rows.items(), key=lambda pair: int(pair[0])))
    (out / "detections.json").write_text(
        json.dumps(dict(**meta, boxes=rows), separators=(",", ":")) + "\n"
    )
    if name == "905":
        masks = foreground(frames, glove_grab(frames, rows))
    else:
        masks = landmarks_humanola(frames, rows, hands)
    masks = hand_support(name, masks, hands)
    ms = background_motion(frames, masks)
    ref = int(np.argmin(masks.sum(axis=(1, 2))))
    provenance = dict(
        source_sha256=digest,
        hands_sha256=sha256(hand_path) if hand_path else None,
        transform="frame_pixel_to_reference_pixel_2x3",
        reference_frame=ref,
    )
    if auto_shirt:
        rows = torso_boxes(rows, h)
        skip_shirt = not rows
        provenance["shirt_refinement"] = not skip_shirt
        provenance["shirt_policy"] = "bottom edge at 95% of height on every keyframe"
    if skip_shirt and name == "humanola":
        provenance["shirt_refinement"] = False
    render(name, frames, fps, masks, ms, rows, out, provenance, skip_shirt=skip_shirt)
    np.save(out / "T.npy", ms)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--profile", "--clip", choices=list(PROMPTS), required=True)
    shirt = parser.add_mutually_exclusive_group()
    shirt.add_argument(
        "--auto-shirt", action="store_true",
        help="Humanola only. Require a bottom-edge shirt on every detection keyframe.",
    )
    shirt.add_argument(
        "--skip-shirt", action="store_true",
        help="Humanola only. Keep hand and wrist masks without the white-shirt torso pass.",
    )
    parser.add_argument(
        "--movie",
        type=Path,
        required=True,
        help="MP4 or bundle ZIP containing 0/input.mp4",
    )
    parser.add_argument(
        "--hands",
        type=Path,
        help="RGB-derived MediaPipe uv and valid NPZ, required for humanola",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="run directory for clean.mp4, mask.npy, T.npy",
    )
    parser.add_argument(
        "--cache",
        action="store_true",
        help="reuse verified RGB detector outputs without PyTorch",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=CACHE,
        help="directory with <profile>.json DINO detections",
    )
    args = parser.parse_args()
    if args.auto_shirt and args.profile != "humanola":
        parser.error("--auto-shirt requires --profile humanola")
    run(
        args.profile,
        args.movie,
        args.hands,
        args.output,
        args.cache_dir if args.cache else None,
        skip_shirt=args.skip_shirt,
        auto_shirt=args.auto_shirt,
    )


if __name__ == "__main__":
    main()

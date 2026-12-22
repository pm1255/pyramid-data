"""Single-view proposal masks and tracks. Outputs are unreviewed, even with a seed box."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import math

import cv2
import numpy as np

DINO = "grounding-dino-tiny"
SAM = "sam2.1-hiera-tiny"


def _box(box, w, h):
    coords = np.asarray(box, dtype=float)
    if coords.shape != (4,) or not np.isfinite(coords).all():
        raise ValueError("检测框必须含四个有限的像素坐标")
    x1, y1, x2, y2 = coords
    if x1 >= x2 or y1 >= y2:
        raise ValueError("检测框起点必须小于终点")
    out = [max(0, math.floor(x1)), max(0, math.floor(y1)),
           min(w, math.ceil(x2)), min(h, math.ceil(y2))]
    if out[2] <= out[0] or out[3] <= out[1]:
        raise ValueError("检测框在画面外")
    return out


def _iou(a, b):
    overlap = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    return overlap / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - overlap)


def _seed(raw, n, w, h):
    t = raw["frame"]
    if not isinstance(t, (int, np.integer)) or isinstance(t, bool) or not 0 <= t < n:
        raise ValueError("检测框的帧号超出视频范围")
    score = float(raw.get("score", 1.0))
    if not 0 <= score <= 1:
        raise ValueError("候选框评分应在 0 至 1 之间")
    return dict(frame=int(t), box=_box(raw["box"], w, h), label=str(raw["label"]),
                origin="seed", score=score)


def _observe(track, output, t, mask, score):
    """Only write pixels actually segmented. Never use a box in place of a missing mask."""
    mask = np.ascontiguousarray(mask, dtype=np.uint8)
    x, y, w, h = cv2.boundingRect(mask)
    if not w or not h:
        return
    relative = Path("masks") / track["id"] / f"{t:06d}.png"
    dest = output / relative
    dest.parent.mkdir(exist_ok=True, parents=True)
    ok = cv2.imwrite(str(dest), mask * 255, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not ok:
        raise OSError(f"无法写入掩码 {dest}")
    track["observations"].append(dict(frame=t, box=[x, y, x+w, y+h],
                                      score=round(float(np.clip(score, 0, 1)), 5),
                                      mask=relative.as_posix(), area=int(cv2.countNonZero(mask))))


def _components(binary):
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(cleaned, connectivity=8)
    for idx, row in enumerate(stats[1:], start=1):
        x, y, w, h, area = map(int, row)
        if area >= 12:
            yield x, y, w, h, area, labels[y:y+h, x:x+w] == idx


def _color(hue):
    return next(name for end, name in ((9, "红色"), (21, "橙色"), (35, "黄色"),
                (85, "绿色"), (100, "青色"), (132, "蓝色"), (151, "紫色"),
                (171, "粉色"), (180, "红色")) if hue < end)


def _huediff(values, ref):
    d = np.abs(values.astype(np.int16)-int(ref))
    return np.minimum(d, 180-d)


def _colors(frames, indices):
    """Discover a compact, nearly single-hue foreground region, without fixed coordinates."""
    for t in indices:
        hsv = cv2.cvtColor(frames[t], cv2.COLOR_RGB2HSV)
        bright = cv2.inRange(hsv, (0, 110, 65), (179, 255, 255))
        options = []
        for x, y, w, h, area, part in _components(bright):
            ratio = min(w, h) / max(w, h)
            fill = area / (w*h)
            if not max(24, bright.size*.0004) <= area <= bright.size*.10 or ratio < .52 or fill < .52:
                continue
            pixels = hsv[y:y+h, x:x+w][part]
            hue = int(np.bincount(pixels[:, 0]).argmax())
            purity = np.mean(_huediff(pixels[:, 0], hue) < 10)
            if purity < .8:
                continue
            strength = float(np.mean(pixels[:, 1]))/255
            score = float(.22*fill + .18*ratio + .20*purity + .20*strength)
            options.append(dict(frame=t, box=[x, y, x+w, y+h], label=_color(hue)+"区域",
                                origin="color", hue=hue, score=score))
        if options:
            return max(options, key=lambda p: p["score"])


def _motion(frames, indices):
    """Difference from a robust background, applicable primarily to fixed video cameras."""
    if len(indices) < 2:
        return None, None
    gray = [cv2.cvtColor(frames[t], cv2.COLOR_RGB2GRAY) for t in indices]
    background = np.median(gray, axis=0).astype(np.uint8)
    best = None
    for t, frame in zip(indices, gray):
        diff = cv2.absdiff(frame, background)
        mask = (diff > 24).astype(np.uint8)
        if cv2.countNonZero(mask) > mask.size*.5:
            continue
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        for x, y, w, h, area, part in _components(mask):
            if not max(20, mask.size*.00025) <= area <= mask.size*.17:
                continue
            contrast = float(np.mean(diff[y:y+h, x:x+w][part])) / 255
            border = (x == 0 or y == 0 or x+w == mask.shape[1] or y+h == mask.shape[0])
            rank = math.sqrt(area) * area / (w*h) * contrast * (.3 if border else 1.)
            if best is None or rank > best[0]:
                best = rank, dict(frame=t, box=[x, y, x+w, y+h], label="运动区域",
                                  score=.30+.25*contrast, origin="motion")
    return (best[1], background) if best else (None, None)


def _appearance(frame, seed):
    """Fixed appearance reference prevents cumulative colour drift after an occlusion."""
    x, y, x2, y2 = seed["box"]
    patch = frame[y:y2, x:x2]
    h, w = patch.shape[:2]
    center = patch[h//4:h-h//4, w//4:w-w//4]
    rgb = np.median(center.reshape(-1, 3), axis=0).astype(np.uint8)
    hue, sat, val = cv2.cvtColor(rgb[None, None, :], cv2.COLOR_RGB2HSV)[0, 0]
    if "hue" in seed or (sat > 90 and val > 50):
        return seed.get("hue", int(hue)), None
    return None, rgb


def _locate(frame, appearance, box, background):
    """Local re-detection with a displacement/scale gate. Output is a connected mask."""
    hue, rgb = appearance
    x, y, x2, y2 = box
    w, h = x2-x, y2-y
    px, py = max(12, w), max(12, h)
    u, v = max(0, x-px), max(0, y-py)
    region = frame[v:y2+py, u:x2+px]
    if background is not None:
        delta = cv2.absdiff(cv2.cvtColor(region, cv2.COLOR_RGB2GRAY), background[v:y2+py, u:x2+px])
        fg = cv2.morphologyEx((delta > 24).astype(np.uint8), cv2.MORPH_CLOSE,
                              np.ones((5, 5), np.uint8))
    elif hue is not None:
        hs, s, b = cv2.split(cv2.cvtColor(region, cv2.COLOR_RGB2HSV))
        fg = (_huediff(hs, hue) <= 12) & (s >= 75) & (b >= 42)
    else:
        fg = np.max(np.abs(region.astype(np.int16)-rgb), axis=-1) <= 38
    best = None
    for a, b, width, height, area, part in _components(fg.astype(np.uint8)):
        a, b = a+u, b+v
        proposal = [a, b, a+width, b+height]
        ratio = width*height/(w*h)
        dist = math.hypot(a+width/2-(x+w/2), b+height/2-(y+h/2))
        if not .10 <= ratio <= 3.5 or dist > max(14, math.hypot(w, h)):
            continue
        consistency = (.42*_iou(box, proposal) + .23*min(ratio, 1/ratio)
                       + .2*area/(width*height) + .15*math.exp(-dist/max(w, h)))
        if best is None or consistency > best[0]:
            best = consistency, proposal, part
    return best


def _opencv(frames, output, tracks, background):
    for track in tracks:
        seed = track["seed"]
        t = seed["frame"]
        appearance = _appearance(frames[t], seed)
        for direction in (1, -1):
            box = seed["box"]
            misses = 0
            for i in (range(t, len(frames)) if direction == 1 else range(t-1, -1, -1)):
                match = _locate(frames[i], appearance, box, background)
                if match is None:
                    misses += 1
                    if misses >= 8:
                        break
                    continue
                misses = 0
                consistency, box, part = match
                x, y, x2, y2 = box
                mask = np.zeros(frames[i].shape[:2], np.uint8)
                mask[y:y2, x:x2] = part
                _observe(track, output, i, mask, seed["score"]*consistency)


def _detect_dino(frames, model_dir, query, device):
    """Run a local text-grounded detector, trying later frames only if needed."""
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    path = model_dir / DINO
    processor = AutoProcessor.from_pretrained(str(path), local_files_only=True)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(
        str(path), local_files_only=True, use_safetensors=True).to(device).eval()
    prompt = (query or "a block. a cup. a bottle. a box. an object").strip().lower().rstrip(".") + "."
    h, w = frames[0].shape[:2]
    for t in dict.fromkeys([0, len(frames)//2, len(frames)-1]):
        inputs = processor(images=frames[t], text=prompt, return_tensors="pt").to(device)
        outputs = model(**inputs)
        found = processor.post_process_grounded_object_detection(
            outputs, input_ids=inputs.input_ids, threshold=.25, text_threshold=.20,
            target_sizes=[(h, w)])[0]
        accepted = []
        for i in found["scores"].argsort(descending=True).tolist():
            try:
                box = _box(found["boxes"][i].tolist(), w, h)
            except ValueError:
                continue
            if any(_iou(box, old["box"]) > .50 for old in accepted):
                continue
            accepted.append(dict(frame=t, box=box, label=found["text_labels"][i] or prompt,
                                 origin="grounding_dino", score=float(found["scores"][i].item())))
            if len(accepted) >= 4:
                break
        if accepted:
            return accepted
    return []


def _video_sam(frames, output, tracks, model_dir, device):
    import torch
    from transformers import Sam2VideoModel, Sam2VideoProcessor

    path = str(model_dir / SAM)
    processor = Sam2VideoProcessor.from_pretrained(path, local_files_only=True)
    model = Sam2VideoModel.from_pretrained(path, local_files_only=True,
                                          use_safetensors=True).to(device).eval()
    shape = frames[0].shape[:2]
    groups = defaultdict(list)
    for target in tracks:
        groups[target["seed"]["frame"]].append(target)
    for anchor, group in groups.items():
        ids = list(range(1, len(group)+1))
        boxes = [target["seed"]["box"] for target in group]
        # Each direction starts at the same prompt, so no frames before a late seed are lost.
        for order in (range(anchor, len(frames)), range(anchor, -1, -1)):
            if order.step < 0 and anchor == 0:
                continue
            session = processor.init_video_session(inference_device=device)
            processor.add_inputs_to_inference_session(
                inference_session=session, frame_idx=0, obj_ids=ids.copy(),
                input_boxes=[boxes], original_size=shape)
            for step, frame_idx in enumerate(order):
                inputs = processor(images=frames[frame_idx], return_tensors="pt").to(device)
                pred = model(inference_session=session, frame=inputs.pixel_values[0])
                # HF 4.57.3 uses the size of this dict as the stream index. Retain its
                # keys but release image tensors already encoded into the tracking memory.
                if isinstance(getattr(session, "processed_frames", None), dict):
                    session.processed_frames[step] = None
                if order.step < 0 and step == 0:
                    continue
                logits = processor.post_process_masks(
                    [pred.pred_masks], original_sizes=[shape], binarize=False)[0]
                logits = logits.reshape(len(group), *shape)
                for target, values in zip(group, logits, strict=True):
                    mask = values > 0
                    if not mask.any():
                        continue
                    confidence = torch.sigmoid(values[mask]).mean().item()
                    _observe(target, output, frame_idx, mask.cpu().numpy(),
                             confidence * target["seed"]["score"])


def track(frames, output, *, seeds=None, backend="auto", model_dir=None, query=None):
    """Track objects in one camera, using RGB uint8 arrays and half-open pixel boxes."""
    if backend not in ("auto", "opencv", "grounded_sam2"):
        raise ValueError(f"不支持的跟踪后端 {backend}")
    if not len(frames):
        raise ValueError("视频中没有帧")
    shape = np.shape(frames[0])
    if (len(shape) != 3 or shape[2] != 3 or min(shape) <= 0
            or any(not isinstance(f, np.ndarray) or f.dtype != np.uint8 or f.shape != shape
                   for f in frames)):
        raise ValueError("请提供尺寸一致的 RGB uint8 帧")
    h, w = shape[:2]
    proposals = [_seed(raw, len(frames), w, h) for raw in (seeds or [])]
    root = Path(model_dir).resolve() if model_dir else None
    needed = [SAM] if proposals else [DINO, SAM]
    ready = root and all((root / d / "config.json").is_file() for d in needed)
    if backend == "auto":
        backend = "grounded_sam2" if ready else "opencv"
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    issues = []
    background = None
    result = dict(backend=backend, issues=issues, status="candidate", tracks=[],
                  frames=len(frames), resolution=[w, h], query=query,
                  box_format="xyxy_pixels_half_open", verified=False)
    if backend == "grounded_sam2":
        if not ready:
            raise FileNotFoundError(f"缺少本地模型目录或配置 {'、'.join(needed)}，请设置 model_dir")
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
        result.update(device=device, models=needed, score_type="seed_score_x_mean_foreground_sigmoid")
        if not proposals:
            with torch.inference_mode():
                proposals = _detect_dino(frames, root, query, device)
    else:
        result["score_type"] = "seed_score_x_region_consistency"
        if query:
            issues.append("OpenCV 仅定位图像区域，未验证查询词对应的物体。")
        if not proposals:
            indices = np.linspace(0, len(frames)-1, min(9, len(frames)), dtype=int).tolist()
            detected = _colors(frames, indices)
            if not detected:
                detected, background = _motion(frames, indices)
            if detected:
                proposals = [detected]
                if detected["origin"] == "motion":
                    issues.append("运动区域可能包含相机运动、手臂或阴影。")
    if not proposals:
        issues.append("没有检出可靠候选，可提供目标框后重试。")
        return result

    tracks = [dict(id=f"obj_{i:03d}", label=p["label"], status="candidate", seed=p,
                   verified=False, observations=[]) for i, p in enumerate(proposals, start=1)]
    if backend == "grounded_sam2":
        with torch.inference_mode():
            _video_sam(frames, output, tracks, root, device)
    else:
        _opencv(frames, output, tracks, background)
    for item in tracks:
        obs = item["observations"]
        obs.sort(key=lambda row: row["frame"])
        item["coverage"] = len(obs) / len(frames)
        if len(obs) < len(frames):
            issues.append(f"{item['id']} 有 {len(frames)-len(obs)} 帧无有效掩码，未插值。")
        if obs:
            result["tracks"].append(item)
    return result

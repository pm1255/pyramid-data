"""Prepare reviewed RGB intervals locally, without invoking any model or remote service."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import unquote

import av
import yaml

from scripts import gpu_report

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = "244a4ee02f02b2e93e94a81f27963597e0815ce6"
STAGES = [
    "depth_pose",
    "hand",
    "action",
    "smoothing",
    "arm_segmentation",
    "hand_inpaint",
    "robot_inpaint",
]


def _sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _save(path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _published(clip):
    if (
        clip.get("kind") != "ego"
        or not clip.get("id", "").startswith("ego/")
        or clip.get("source") != "pass"
        or clip.get("isolated") is not False
        or clip.get("grade") not in ("S", "A", "B", "C")
    ):
        raise ValueError("仅允许已通过源质检且未隔离的 Ego 片段")
    n, fps = clip["frames"], clip["fps"]
    if type(n) is not int or n < 2 or not math.isfinite(fps) or fps <= 0:
        raise ValueError("视频时间轴无效")
    selected = []
    for t in clip["tasks"]:
        # gpu_report attaches goal and proof only for verified tasks matched
        # against the checksummed subtasks.jsonl channel of this specific run.
        if "reason" in t or t.get("rejected") or not t.get("goal"):
            continue
        a, b = t["a"], t["b"]
        if (
            type(a) is not int
            or type(b) is not int
            or not 0 <= a < b < n
            or (selected and a < selected[-1]["b"])
            or not isinstance(t["goal"], str)
            or not t["goal"].strip()
            or not t.get("proof")
            or any(type(i) is not int or not a <= i <= b for i in t["proof"])
        ):
            raise ValueError("已发布子任务的区间、目标或证据帧无效")
        selected.append(t)
    if not selected:
        raise ValueError("没有已发布的 Ego 子任务区间")
    return selected


def _source(root, report, clip):
    if report["preview"] or clip not in report["clips"]:
        raise ValueError("片段与当前正式发布批次不一致")
    videos = clip["videos"]
    cam = (
        "cam_aux_0"
        if "cam_aux_0" in videos
        else (next(iter(videos)) if len(videos) == 1 else None)
    )
    if cam is None:
        raise ValueError("无法确定唯一的第一视角视频")
    path = gpu_report.inside(root, Path("gpu") / report["token"] / unquote(videos[cam]))
    return cam, path


def _frames(path, n, fps):
    """Decode in presentation order and fail on drift, missing or extra frames."""
    with av.open(str(path), mode="r", format="mp4") as stream:
        if len(stream.streams.video) != 1:
            raise ValueError("输入需要单路 MP4 视频")
        video = stream.streams.video[0]
        rate = video.average_rate
        if not rate or not math.isclose(float(rate), fps, rel_tol=1e-5):
            raise ValueError("视频帧率与标注不一致")
        first = previous = None
        count = 0
        for f in stream.decode(video):
            if first is None:
                first = f.time
            if (
                count >= n
                or f.time is None
                or (previous is not None and f.time <= previous)
                or abs(f.time - first - count / fps) > 0.25 / fps
            ):
                raise ValueError("视频时间戳与标注不一致")
            previous = f.time
            yield count, f, rate
            count += 1
        if count != n:
            raise ValueError("视频帧数与标注不一致")


def _cut(iterator, current, task, path):
    """Inclusive endpoints. Keep the last source frame for a shared boundary."""
    a, b = task["a"], task["b"]
    while current[0] < a:
        current = next(iterator)
    _, first, rate = current
    original = hashlib.sha256()
    with av.open(
        str(path), mode="w", format="mp4", options={"movflags": "+faststart"}
    ) as out:
        video = out.add_stream(
            "libx264", rate=rate, options={"crf": "0", "preset": "fast"}
        )
        codec = video.codec_context
        codec.width, codec.height, codec.pix_fmt = first.width, first.height, "yuv420p"
        for i in range(a, b + 1):
            if i > a:
                current = next(iterator)
            idx, frame, _ = current
            if idx != i or (frame.width, frame.height) != (first.width, first.height):
                raise ValueError("子任务帧号或分辨率不一致")
            pixels = frame.to_ndarray(format="yuv420p")
            original.update(pixels.tobytes())
            f = av.VideoFrame.from_ndarray(pixels, format="yuv420p")
            f.pts, f.time_base = i - a, 1 / rate
            for packet in video.encode(f):
                out.mux(packet)
        for packet in video.encode():
            out.mux(packet)
    check = hashlib.sha256()
    for _, frame, _ in _frames(path, b - a + 1, float(rate)):
        check.update(frame.to_ndarray(format="yuv420p").tobytes())
    if check.digest() != original.digest():
        raise ValueError("导出帧与原始区间不一致")
    return current


def _config():
    """Use raw video stages with estimated cameras and a virtual Panda pair."""
    return dict(
        mode=STAGES,
        skip_existing=True,
        n_processes=1,
        debug=False,
        verbose=False,
        square=False,
        epic=False,
        output_resize=True,
        depth_for_overlay=True,
        depth_model="da3nested",
        da3_process_res=504,
        da3_model_root="${oc.env:DA3_MODEL_ROOT,third_party/depth-anything-3/models}",
        known_intrinsics=False,
        use_calibration_base=False,
        camera_intrinsics="",
        camera_extrinsics="",
        hand_backend="anyhand",
        anyhand_backend="wilor",
        dynhamr_enabled=False,
        anyhand_root="${oc.env:ANYHAND_ROOT,third_party/AnyHand}",
        wilor_root="${oc.env:WILOR_ROOT,third_party/WiLoR}",
        sam3_checkpoint="${oc.env:SAM3_CHECKPOINT,third_party/sam3/checkpoints/sam3/sam3.pt}",
        sam3_text_prompt="person",
        grasp_finger_mode="index_only",
        robot="Panda",
        robot_pool=["Panda"],
        gripper="Robotiq85",
        bimanual_setup="shoulders",
        target_hand="both",
        constrained_hand=True,
        frame_sampling_method="all",
        input_resolution=480,
        output_resolution=480,
        enable_cross_collision=True,
        render=True,
        demo_name="",
        data_root_dir="${oc.env:DATA_ROOT,.}",
        processed_data_root_dir="${oc.env:PROCESSED_DATA_ROOT,.}",
    )


def _prepare(video, clip, output, root, report):
    items = _published(clip)
    camera, reference = _source(root, report, clip)
    video = Path(video) if video is not None else reference
    if not video.is_file() or video.suffix.lower() != ".mp4":
        raise ValueError("需要本地 MP4 文件")
    source_sha = _sha(reference)
    if _sha(video) != source_sha:
        raise ValueError("视频与发布批次的源文件摘要不符")
    output = Path(output)
    if output.is_symlink() or (
        output.exists() and (not output.is_dir() or any(output.iterdir()))
    ):
        raise ValueError("输出位置必须是新目录或空目录")
    output.parent.mkdir(parents=True, exist_ok=True)
    n, fps = clip["frames"], clip["fps"]
    manifest = dict(
        episode_id=clip["id"],
        batch=report["token"],
        camera=camera,
        source_sha256=source_sha,
        frames=n,
        fps=fps,
        upstream_commit=UPSTREAM,
        frame_bounds="inclusive",
        calibrated=False,
        stages=STAGES,
        demos=[],
    )
    with TemporaryDirectory(dir=output.parent, prefix=".e2r-") as tmp:
        dest = Path(tmp) / "bundle"
        dest.mkdir()
        (dest / "raw.yaml").write_text(
            yaml.safe_dump(_config(), sort_keys=False), encoding="utf-8"
        )
        (dest / "README.md").write_text(
            "# Ego2Robot RGB input\n\n"
            "Each numbered directory contains a released subtask, its lossless "
            "input.mp4 segment and a frame-local subtask_processor/subtasks.json. "
            "Source frame bounds in manifest.json are inclusive. Read raw.yaml "
            "for the requested processing stages. The camera is uncalibrated. "
            "Generated actions require separate validation before use.\n",
            encoding="utf-8",
        )
        if clip["id"].startswith("ego/egotouch/"):
            notice = ROOT / "sources/ego/LICENSE-TOUCHANYTHING.txt"
            if not notice.is_file():
                raise ValueError(
                    "Place the EgoTouch license at sources/ego/LICENSE-TOUCHANYTHING.txt before packaging its clips"
                )
            (dest / notice.name).write_bytes(notice.read_bytes())
            manifest["source"] = "easyminnn/egotouch-lerobot"
            manifest["source_revision"] = "4d1b2671674b14a7df346724c4533666ca3ad69b"
            manifest["license"] = "MIT"
        iterator = _frames(video, n, fps)
        try:
            current = next(iterator)
            for number, task in enumerate(items):
                demo = dest / str(number)
                labels = demo / "subtask_processor"
                labels.mkdir(parents=True)
                current = _cut(iterator, current, task, demo / "input.mp4")
                a, b = task["a"], task["b"]
                length, goal = b - a + 1, task["goal"]
                # Ego2Robot's subtask converter selects sf <= frame_indices <= ef.
                sub = dict(
                    description=goal,
                    start_frame=0,
                    end_frame=length - 1,
                    start_time=0.0,
                    end_time=(length - 1) / fps,
                )
                _save(
                    labels / "subtasks.json",
                    dict(
                        video_path="../input.mp4",
                        fps=fps,
                        total_frames=length,
                        task_description=goal,
                        n_subtasks=1,
                        subtasks=[sub],
                    ),
                )
                _save(
                    demo / "info.json",
                    dict(text=goal, episode_index=number, num_frames=length),
                )
                manifest["demos"].append(
                    dict(
                        directory=str(number),
                        task_id=task["id"],
                        goal=goal,
                        outcome=task.get("outcome"),
                        source_start_frame=a,
                        source_end_frame=b,
                        frames=length,
                        source_evidence_frames=task["proof"],
                        evidence_frames=[i - a for i in task["proof"]],
                    )
                )
            for _ in iterator:
                pass  # Check the unexported suffix as well.
        finally:
            iterator.close()
        if _sha(video) != source_sha:
            raise ValueError("打包期间源视频发生变化")
        manifest["files"] = {
            p.relative_to(dest).as_posix(): _sha(p)
            for p in sorted(dest.rglob("*"))
            if p.is_file()
        }
        _save(dest / "manifest.json", manifest)
        dest.rename(output)
    return manifest


def bundle(
    video: Path, clip: dict, output: Path, *, root=gpu_report.DEFAULT_ROOT
) -> dict:
    """Recheck the committed report and export only published Ego intervals."""
    root = Path(root).resolve()
    return _prepare(video, clip, output, root, gpu_report.collect(root))


def main():
    parser = argparse.ArgumentParser(
        description="离线生成 Ego2Robot 已发布子任务视频目录"
    )
    parser.add_argument("--episode", required=True, help="完整 Ego 片段 ID")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=gpu_report.DEFAULT_ROOT)
    args = parser.parse_args()
    root = args.root.resolve()
    try:
        report = gpu_report.collect(root)
        clip = next((c for c in report["clips"] if c["id"] == args.episode), None)
        if clip is None:
            raise ValueError("当前正式批次不存在此视频片段")
        manifest = _prepare(None, clip, args.output, root, report)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(
        json.dumps(
            dict(
                output=str(args.output),
                batch=manifest["batch"],
                demos=len(manifest["demos"]),
            ),
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()

"""Render the EgoTouch 905 annotation review from the archived record and MP4.

Requires Pillow and a Simplified Chinese font in addition to the CPU requirements.
No inference, manual edits, interpolated masks or rendered surrogate frames.
"""

import argparse
import hashlib
import json
from bisect import bisect_right
from functools import lru_cache
from pathlib import Path

import av

MEDIA = Path(__file__).resolve().parents[1] / "docs/media"
ORIGINAL = MEDIA / "samples/ego.mp4"
TARGET = MEDIA / "ego-905-review.mp4"
SOURCE_SHA = "f209b66bd2e6ec977582d19db62ae47fe7e96e3e06908afafead3d70dbfb27ee"
N, FPS = 353, 30
W, H = 1280, 720
CAMERA = "cam_aux_0"
INK, NOTE, LINE = "#172438", "#526278", "#d1d9e3"
OK, NO, CANDIDATE = "#007360", "#9b4a16", "#ffd35b"
TEAL, GRAY = "#47d2b7", "#52627a"


def active(rows, frame):
    """Where intervals share a frame, activate the next label at that frame."""
    if not 0 <= frame < N:
        raise ValueError("Frame outside episode")
    return bisect_right([r["start"] for r in rows], frame) - 1


def load_record(unit):
    r = json.loads((unit / "record.json").read_bytes())
    ontology_path = unit / "ontology.json"
    if not ontology_path.is_file():
        raise ValueError("Canonical ontology export is missing")
    ontology = json.loads(ontology_path.read_bytes())
    if ontology.get("episode_id") != r.get("episode_id") or ontology.get("grammar") != "predicate(object, target)":
        raise ValueError("Canonical ontology does not match the record")
    (track,) = r["tracking"][CAMERA]["tracks"]
    if (
        r["episode_id"] != "ego/egotouch/ep000905"
        or (r["frames"], r["fps"]) != (N, FPS)
        or r["task"] != "Home/put misc items into cabinet"
        or r["contacts"]
        or track["verified"]
        or track["label"] != "蓝色区域"
        or any(m["publish_measurement"] for m in r["motions"])
    ):
        raise ValueError("Expected the camera-only EgoTouch 905 study record")
    for key, count, flag in (
        ("subtasks", 3, "publish"),
        ("motions", 20, "publish_semantic"),
    ):
        rows = r[key]
        if (
            len(rows) != count
            or rows[0]["start"] != 0
            or rows[-1]["end"] != N - 1
            or any(a["end"] != b["start"] for a, b in zip(rows, rows[1:]))
            or any(a["start"] >= a["end"] for a in rows)
        ):
            raise ValueError("Inconsistent annotation intervals")
        expected = [(121, 236)] if key == "subtasks" else [(133, 152), (152, 174)]
        if [(a["start"], a["end"]) for a in rows if a[flag]] != expected:
            raise ValueError("Publication decisions changed")
    if [o["frame"] for o in track["observations"]] != list(range(82)):
        raise ValueError("Candidate coverage changed")
    if any(row.get("release") for row in ontology.get("subtasks", [])) or any(
        row.get("release") for row in ontology.get("motion_cot", [])
    ):
        raise ValueError("This camera-only example must not release canonical actions")
    r["_ontology"] = ontology
    return r


class Review:
    def __init__(self, unit, font, index):
        from PIL import ImageFont

        self.unit = unit.resolve()
        self.r = load_record(self.unit)
        self.ontology = self.r["_ontology"]
        self.canonical_tasks = {row["id"]: row for row in self.ontology["subtasks"]}
        self.canonical_motions = {row["id"]: row for row in self.ontology["motion_cot"]}
        (track,) = self.r["tracking"][CAMERA]["tracks"]
        self.masks = {v["frame"]: v for v in track["observations"]}
        self.font = lru_cache(None)(
            lambda size: ImageFont.truetype(str(font), size, index=index)
        )

    def frame(self, rgb, n):
        from PIL import Image, ImageDraw, ImageFilter

        canvas = Image.new("RGB", (W, H), "#f8fafc")
        draw = ImageDraw.Draw(canvas)

        def text(x, y, value, size=22, color=INK, anchor="lm"):
            font = self.font(size)
            w = draw.textlength(value, font=font)
            if x + w > W and anchor == "lm":
                raise ValueError(f"Text overflows the video: {value}")
            draw.text((x, y), value, font=font, fill=color, anchor=anchor)

        def stage(kind, i, row, y, publish):
            text(752, y, f"{kind}  {i + 1:02d}", 22)
            text(958, y, f"F{row['start']:03d} – F{row['end']:03d}", 20, NOTE)
            color = OK if publish else NO
            draw.ellipse((1157, y - 5, 1167, y + 5), color)
            text(1248, y, "已发布" if publish else "未发布", 21, color, "rm")

        def rule(y):
            draw.line((752, y, 1248, y), LINE, width=2)

        if rgb.size != (640, 480):
            raise ValueError("Wrong input size")
        # Apply only the actual pixels in this frame's stored mask, before scaling.
        if n in self.masks:
            obs = self.masks[n]
            path = (self.unit / "objects" / CAMERA / obs["mask"]).resolve()
            if not path.is_relative_to(self.unit):
                raise ValueError("Mask outside episode")
            with Image.open(path) as src:
                mask = src.convert("L")
            if mask.size != rgb.size or mask.histogram()[255] != obs["area"]:
                raise ValueError("Mask does not match this observation")
            overlay = Image.new("RGB", rgb.size, CANDIDATE)
            edge = mask.filter(ImageFilter.MaxFilter(5))
            visible = Image.composite(Image.blend(rgb, overlay, 0.20), overlay, mask)
            rgb = Image.composite(visible, rgb, edge)
        canvas.paste(rgb.resize((720, 540), Image.Resampling.LANCZOS))

        # Source instruction is translated for the film. Other text uses the record.
        text(752, 32, "EgoTouch   /   905", 25)
        text(1248, 32, f"F{n:03d}    {n / FPS:05.2f} s", 22, NOTE, "rm")
        text(752, 79, "原始指令", 21, NOTE)
        text(870, 79, "将杂物放进柜子", 25)
        rule(111)

        i = active(self.r["subtasks"], n)
        j = active(self.r["motions"], n)
        s, m = self.r["subtasks"][i], self.r["motions"][j]
        if s["id"] != m["subtask_id"]:
            raise ValueError("Parent and motion window disagree")
        cs = self.canonical_tasks[s["id"]]
        stage("子任务", i, s, 145, cs["release"])
        text(752, 190, cs["surface_form_zh"], 24, OK if cs["release"] else CANDIDATE)
        text(752, 225, f"{cs['predicate']}({cs['object']}, {cs['target']})", 18, OK if cs["release"] else CANDIDATE)
        text(752, 250, "候选层　RGB 未确认物体身份、位移轨迹和最终落点", 18, NO)
        rule(268)

        cm = self.canonical_motions[m["id"]]
        stage("Motion CoT", j, m, 294, cm["release"])
        grammar = f"{cm['predicate']}({cm['object']}, {cm['target']})"
        text(752, 339, grammar, 18, OK if cm["release"] else CANDIDATE)
        text(752, 372, cm["surface_form_zh"], 22, OK if cm["release"] else CANDIDATE)
        raw = cm.get("raw", {})
        proposal_line = raw.get("relation") or raw.get("effect") or "模型没有提供可发布的动作证据"
        text(752, 405, f"模型提议　{proposal_line[:24]}", 18, NOTE)
        text(752, 435, "仅作候选　物体身份和目标落点未被 RGB 单独证实", 17, NO)

        rule(447)
        if n in self.masks:
            draw.rectangle((753, 471, 768, 486), fill=CANDIDATE, outline="#b58a21")
            text(781, 479, "蓝色区域候选掩码　·　未核验", 21)
        else:
            text(752, 479, "本帧无有效掩码，未插值", 21, NOTE)
        text(752, 516, "仅使用视频与指令，无轨迹或触觉标签", 21, NOTE)

        draw.rectangle((0, 540, W, H), "#172438")
        start, end = 202, 1248

        def x(f):
            return start + round((end - start) * f / N)

        text(32, 566, "全片统计", 19, "#b8c7db")
        for k in [0, 121, 236, 352]:
            text(
                x(k),
                566,
                f"F{k:03d}",
                18,
                "#b8c7db",
                "lm" if k == 0 else ("rm" if k == 352 else "mm"),
            )
        for y, label, ratio, rows, flag, canonical in (
            (604, "子任务", "0 / 3", self.r["subtasks"], "release", self.canonical_tasks),
            (646, "动作窗", "0 / 20", self.r["motions"], "release", self.canonical_motions),
            (688, "掩码", "82 / 353", [], None, None),
        ):
            text(32, y, label, 20, "white")
            text(182, y, ratio, 19, TEAL if rows else CANDIDATE, "rm")
            if rows:
                for row in rows:
                    stop = end if row["end"] == N - 1 else x(row["end"]) - 3
                    draw.rectangle(
                        (x(row["start"]), y - 11, stop, y + 11),
                        TEAL if canonical[row["id"]][flag] else GRAY,
                    )
            else:
                draw.rectangle((start, y - 7, end, y + 7), "#35455b")
                draw.rectangle((start, y - 7, x(82) - 1, y + 7), CANDIDATE)
        cursor = x(n + 0.5)
        draw.line((cursor, 587, cursor, 703), "white", width=4)
        draw.ellipse((cursor - 5, 581, cursor + 5, 591), "white")
        return canvas


def render(unit, output, font, index):
    if output.exists():
        raise FileExistsError(output)
    if hashlib.sha256(ORIGINAL.read_bytes()).hexdigest() != SOURCE_SHA:
        raise ValueError("Expected the unmodified browser source")
    review = Review(unit, font, index)
    with (
        av.open(str(ORIGINAL)) as source,
        av.open(
            str(output), "w", format="mp4", options={"movflags": "+faststart"}
        ) as dest,
    ):
        dest.metadata.update(
            title="Pyramid · EgoTouch 905 · 自动标注回放",
            comment="Video © 2026 TouchAnything contributors (MIT). Pyramid added annotation text, mask contours and a timeline. See docs/media/samples/LICENSE-EGOTOUCH.txt.\n\n"
            + (MEDIA / "samples/LICENSE-EGOTOUCH.txt").read_text(encoding="utf-8"),
        )
        stream = dest.add_stream(
            "libx264", rate=FPS, options={"crf": "21", "preset": "medium"}
        )
        codec = stream.codec_context
        codec.width, codec.height, codec.pix_fmt = W, H, "yuv420p"
        codec.gop_size = FPS
        for n, fr in zip(range(N), source.decode(video=0), strict=True):
            if abs(float(fr.pts * fr.time_base) - n / FPS) > 0.001:
                raise ValueError("Input timeline changed")
            out = av.VideoFrame.from_image(review.frame(fr.to_image(), n))
            out.pts = n
            for packet in stream.encode(out):
                dest.mux(packet)
        for packet in stream.encode():
            dest.mux(packet)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--unit", type=Path, default=MEDIA / "ego-905")
    parser.add_argument("--output", type=Path, default=TARGET)
    parser.add_argument(
        "--font",
        type=Path,
        default=Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
    )
    parser.add_argument("--font-index", type=int, default=2)
    args = parser.parse_args()
    render(args.unit, args.output, args.font, args.font_index)

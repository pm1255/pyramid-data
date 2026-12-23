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
    return r


class Review:
    def __init__(self, unit, font, index):
        from PIL import ImageFont

        self.unit = unit.resolve()
        self.r = load_record(self.unit)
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
        stage("子任务", i, s, 145, s["publish"])
        if s["publish"]:
            text(752, 190, f"{s['goal']}  /  {s['object']}", 30, OK)
            text(752, 230, f"完成条件　{s['criterion']}　·　目标帧 F{s['end']}", 22)
        else:
            proposal = s["proposal"]
            text(752, 190, f"候选　{proposal['goal']}  /  {proposal['object']}", 28)
            text(752, 230, s["issues"][0], 22, NO)
        rule(260)

        stage("Motion CoT", j, m, 294, m["publish_semantic"])
        if m["publish_semantic"]:
            d = m["semantic"]["description"]
            text(752, 339, f"左手{d['left']}　·　右手{d['right']}", 26, OK)
            text(752, 379, f"{d['coordination']}　·　预期{d['effect']}", 22)
            contact = "　·　画面中可见接触" if d["contact"] == "visible" else ""
            text(752, 415, d["relation"] + contact, 21, NOTE)
        elif not s["publish"]:
            text(752, 340, m["rejection"], 23)
            text(752, 384, "保留时间区间，动作描述留空", 21, NOTE)
        else:
            text(752, 338, "核验记录", 20, NOTE)
            note = m["rejection"]
            cut = len(note) if len(note) <= 21 else note.rfind("，", 0, 20) + 1 or 20
            text(752, 374, note[:cut], 22)
            text(752, 405, note[cut:], 22)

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
        for y, label, ratio, rows, flag in (
            (604, "子任务", "1 / 3", self.r["subtasks"], "publish"),
            (646, "动作窗", "2 / 20", self.r["motions"], "publish_semantic"),
            (688, "掩码", "82 / 353", [], None),
        ):
            text(32, y, label, 20, "white")
            text(182, y, ratio, 19, TEAL if rows else CANDIDATE, "rm")
            if rows:
                for row in rows:
                    stop = end if row["end"] == N - 1 else x(row["end"]) - 3
                    draw.rectangle(
                        (x(row["start"]), y - 11, stop, y + 11),
                        TEAL if row[flag] else GRAY,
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

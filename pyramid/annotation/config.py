"""Local only. Dataset fields cannot configure a network destination."""

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    mode: str = "auto"
    endpoint: str = "http://127.0.0.1:11563/api/chat"
    model: str = "qwen3-vl:2b-instruct"
    judge_model: str = ""
    judge_endpoint: str = ""
    retries: int = 2
    timeout: int = 180
    tracker: str = "auto"
    models: str = ""
    query: str = ""
    abd: str = ""
    evidence: str = ""
    window_seconds: float = 1.0
    group_windows: int = 10
    action_vocabulary: bool = False
    max_pixels: int = 320000000
    motion_batch: int = 5
    sheet_width: int = 192
    video_workers: int = 1
    abd_cache: str = ""
    separate_keyframes: bool = False
    phase_seconds: float = 0

    def __post_init__(self):
        if type(self.phase_seconds) not in (float, int) or not (
            self.phase_seconds == 0 or 1 <= self.phase_seconds <= 8
        ):
            raise ValueError("阶段长度须为 1 到 8 秒或 0（关闭）")
        if type(self.separate_keyframes) is not bool:
            raise ValueError("separate_keyframes 须为布尔值")
        for u in (self.endpoint, self.judge_endpoint or self.endpoint):
            if not re.fullmatch(
                r"http://127\.0\.0\.1:[1-9][0-9]{0,4}/(api/chat|v1/chat/completions)", u
            ):
                raise ValueError("视觉模型仅限 127.0.0.1 的 Ollama 或 OpenAI 兼容服务")
        for m in (self.model, self.judge_model or self.model):
            if not re.fullmatch(r"[\w./:-]{1,128}", m) or "cloud" in m.lower():
                raise ValueError("请使用本地模型")
        if (
            type(self.group_windows) is not int
            or not 1 <= self.group_windows <= 10
            or type(self.action_vocabulary) is not bool
        ):
            raise ValueError("子任务上下文须为 1 到 10 个窗口，动作词表开关须为布尔值")
        if type(self.motion_batch) is not int or not 1 <= self.motion_batch <= 5:
            raise ValueError("motion_batch 须为 1 到 5 个运动区间")
        if type(self.sheet_width) is not int or not 128 <= self.sheet_width <= 384:
            raise ValueError("sheet_width 须为 128 到 384 的整数像素值")
        if type(self.video_workers) is not int or not 1 <= self.video_workers <= 4:
            raise ValueError("video_workers 须为 1 到 4 的整数")
        if self.tracker not in ("auto", "opencv", "grounded_sam2"):
            raise ValueError("未知的跟踪后端")
        if (
            self.mode not in ("auto", "required", "off")
            or type(self.retries) is not int
            or not 0 <= self.retries <= 5
        ):
            raise ValueError("mode 或 retries 无效")
        if (
            not 0.1 <= self.window_seconds <= 10
            or not 1 <= self.timeout <= 1800
            or self.max_pixels <= 0
        ):
            raise ValueError("窗口、处理上限或超时设置错误")

    @classmethod
    def load(cls, file):
        return cls(**json.loads(Path(file).read_bytes())) if file else cls()

    def public(self):
        return {
            k: v
            for k, v in asdict(self).items()
            if k not in ("models", "evidence", "abd", "abd_cache")
        } | {
            "use_vaga": bool(self.abd or self.abd_cache),
            "use_abd_cache": bool(self.abd_cache),
            "use_evidence": bool(self.evidence),
            "use_models": bool(self.models),
        }

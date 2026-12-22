"""Offline checks for visual evidence resolution, batching and controlled motion prompts."""

import base64
import math
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from pyramid.annotation import language
from pyramid.annotation.config import Settings


@pytest.mark.parametrize(
    "field,value",
    [
        ("motion_batch", 0),
        ("motion_batch", 6),
        ("motion_batch", True),
        ("motion_batch", 2.0),
        ("sheet_width", 127),
        ("sheet_width", 385),
        ("sheet_width", None),
        ("sheet_width", 192.0),
    ],
)
def test_invalid_settings(field, value):
    with pytest.raises(ValueError, match=field):
        Settings(**{field: value})


def test_legacy_defaults_and_custom_settings(tmp_path):
    cfg = Settings()
    assert (cfg.motion_batch, cfg.sheet_width) == (5, 192)
    frames = {"head": [np.zeros((60, 80, 3), np.uint8)]}
    assert language.sheets(frames, [0]) == language.sheets(frames, [0], 192)
    path = tmp_path / "settings.json"
    path.write_text('{"motion_batch":1,"sheet_width":128}')
    public = Settings.load(path).public()
    assert (public["motion_batch"], public["sheet_width"]) == (1, 128)


def test_small_batches_and_retry_keep_full_parent_proof_and_reject_unknown_hands():
    cfg = Settings(motion_batch=2, sheet_width=384, action_vocabulary=True, retries=1)
    ep = SimpleNamespace(task="拿起杯子", timestamps=np.arange(31) / 10)
    videos = {cam: np.zeros((31, 60, 80, 3), np.uint8) for cam in ("head", "side")}
    spans = [
        dict(id=i, start=i * 10, end=(i + 1) * 10, measurement={"valid": False})
        for i in range(3)
    ]
    plan = dict(goal="拿杯子", object="杯子", criterion="杯底离桌", outcome="unknown", last_event=3)
    good = dict(
        relation="手在杯子旁",
        left="靠近",
        right="未知",
        effect="接近杯子",
        contact="none",
        coordination="左手主导",
    )
    bad = dict(good, left="未知", contact="visible")
    gen, judge = Mock(model="gen"), Mock(model="judge")
    gen.ask.side_effect = [
        dict(steps=[plan]),
        dict(actions=[good, bad]),
        dict(actions=[bad]),
        dict(actions=[good]),
    ]
    # An overconfident visual judge cannot override the local two-unknown-hands check.
    judge.ask.side_effect = [
        dict(
            finding="手靠近杯子",
            goal_supported=True,
            outcome_supported=False,
            actions_supported=[True] * n,
        )
        for n in (2, 1, 1)
    ]
    tasks, log = language.label(ep, videos, spans, cfg, (gen, judge))
    assert len(tasks) == 1 and tasks[0]["status"] == "verified"
    assert spans[0]["semantic"] and spans[2]["semantic"]
    assert spans[1]["semantic"] is None and "双手均无可见动作依据" in spans[1]["rejection"]
    assert [r["attempt"] for r in log if r["stage"] == "motion"] == [0, 1, 0]
    assert gen.ask.call_count == 4 and judge.ask.call_count == 3
    for client in (gen, judge):
        rows = [r for r in log if r["model"] == client.model]
        for call, row in zip(client.ask.call_args_list, rows, strict=True):
            prompt, images, form = call.args
            n = len(row["frames"])
            cols = min(n, 4)
            assert len(images) == 2
            for encoded in images:
                arr = np.frombuffer(base64.b64decode(encoded), np.uint8)
                sheet = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                assert sheet.shape[:2] == (math.ceil(n / cols) * 316, cols * 384)
            if row["stage"] == "motion":
                hands = form["properties"]["actions"]["items"]["properties"]
                for side in ("left", "right"):
                    assert "、".join(hands[side]["enum"]) in prompt
                assert "画面左右" in prompt and "left=靠近，right=未知" in prompt
            if row["stage"] == "verify":
                assert row["frames"][0] == 0 and row["frames"][-1] == 30
                assert "双手动作均未知" in prompt and "声称接触却未见接触" in prompt

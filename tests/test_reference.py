"""Validate the developer manual using only published files and the standard library."""

import ast
import json
import math
import re
import subprocess
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pytest

ROOT = Path(__file__).resolve().parents[1]
GUIDES = ROOT / "guides" / "reference"


def test_reference_index():
    index = (GUIDES / "README.md").read_text(encoding="utf-8")
    for item in [*GUIDES.glob("*.md"), *GUIDES.glob("examples/*.json")]:
        if item.name != "README.md":
            assert f"]({item.relative_to(GUIDES).as_posix()})" in index


@pytest.mark.parametrize("page", sorted(GUIDES.glob("*.md")), ids=lambda p: p.name)
def test_reference_links_and_snippets(page):
    text = page.read_text(encoding="utf-8")
    for raw in re.findall(r"\]\(([^)]+)\)", text):
        url = urlsplit(raw)
        if url.scheme == "https":
            continue
        target = (page.parent / unquote(url.path)).resolve() if url.path else page
        assert target.is_relative_to(ROOT) and target.is_file(), raw
        if url.fragment and target.suffix == ".md":
            body = target.read_text(encoding="utf-8")
            headings = re.findall(r"^#+ (.+)$", body, flags=re.MULTILINE)
            anchors = {
                re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-") for h in headings
            }
            assert unquote(url.fragment) in anchors, raw

    # Parse examples without downloading models, opening ports or launching workers.
    for lang, block in re.findall(
        r"^```(\w+)\n(.*?)^```", text, re.MULTILINE | re.DOTALL
    ):
        if lang == "python":
            ast.parse(block)
        if lang == "json":
            json.loads(block)
        if lang in {"bash", "sh"}:
            subprocess.run([lang, "-n"], input=block, text=True, check=True)
            for module in re.findall(r" -m ((?:scripts|pyramid)\.\w+)", block):
                assert (ROOT / (module.replace(".", "/") + ".py")).is_file(), module


def test_design_examples_are_not_published_labels():
    examples = GUIDES / "examples"
    demo = json.loads((examples / "handover_example.json").read_bytes())
    assert demo["source_type"] == "illustrative"
    assert demo["eligible_for_semantic_training"] is False
    parent = demo["subtasks"][0]
    start, end = parent["span_frames"]
    for step in demo["motion_cot"]:
        a, b = step["span_frames"]
        assert step["subtask_id"] == parent["id"] and start <= a < b <= end

    draft = json.loads((examples / "hifi_motion_draft.json").read_bytes())
    assert draft["eligible_for_semantic_training"] is False and not draft["subtasks"]
    for step in draft["motion_cot"]:
        assert step["eligible_for_semantic_training"] is False
        assert step["contact"] == "unknown" and step["desired_change"] is None
        assert step["span_frames"] == step["endpoint_state_frames"]
        for hand in step["measured_motion"].values():
            length = math.hypot(*hand["delta_position_m"])
            assert abs(length - hand["net_displacement_m"]) < 2e-6

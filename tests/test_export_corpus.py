"""Check the public quality examples without downloading any recordings."""

import json
from pathlib import Path

import numpy as np
import pytest

from pyramid.model import Episode
from pyramid.umi import GRIP, STATE, TARGET
from scripts.export_corpus import SOURCES, bins, diagnostic, extract


def test_peak_bins_use_the_same_edges_as_the_page():
    assert bins(np.arange(353)) == [i * 353 // 20 - 1 for i in range(1, 21)]
    for v in (np.arange(100), np.full(200, np.nan), np.ones((200, 2))):
        with pytest.raises(ValueError, match="diagnostic"):
            bins(v)


def test_range_check_counts_overlapping_flags_once():
    grip = np.zeros((400, 2))
    grip[:5] = [-0.01, 1.2]
    grip[-1, 0] = 1.000001  # Inside the tolerance
    target = np.zeros_like(grip)
    target[4:8, 0] = 1.5
    ep = Episode(
        "sim",
        "example",
        "example",
        50,
        np.arange(400) / 50,
        signals={GRIP: grip, TARGET: target},
        meta={"gripper": {"range": [0, 1]}},
    )
    assert diagnostic(ep) == [8] + [0] * 19


def test_transition_bins_use_both_hands_and_all_joints():
    t = np.arange(401) / 25
    pose = np.zeros((len(t), 14))
    pose[:, 0] = 0.2 * t
    pose[:, 7] = -0.6 * t
    valid = np.ones(len(t), dtype=bool)
    ep = Episode(
        "umi",
        "example",
        "example",
        25,
        t,
        signals={STATE: pose, "valid.frame": valid, "valid.state": valid.copy()},
    )
    assert diagnostic(ep) == [0.6] * 20
    valid[99] = False
    with pytest.raises(ValueError, match="complete state"):
        diagnostic(ep)
    action = np.zeros((len(t), 5))
    action[1:21, -1] = 0.001
    ep = Episode(
        "robot",
        "example",
        "example",
        25,
        t,
        signals={"action.joint_position": action},
    )
    assert diagnostic(ep) == [19, 19] + [20] * 18


def test_duplicate_inputs_are_rejected(tmp_path):
    (tmp_path / "summary.json").write_text("{}")
    item = {"id": "private", "status": "pass", "n": 300, "dataset": "Hy-UMI"}
    (tmp_path / "manifest.jsonl").write_text((json.dumps(item) + "\n") * 2)
    with pytest.raises(ValueError, match="Duplicate"):
        extract(tmp_path)


def test_page_contains_only_counts_and_window_statistics():
    js = (Path(__file__).resolve().parents[1] / "docs" / "corpus.js").read_text()
    data = json.loads(js.split("const snapshot = ", 1)[1].split(";", 1)[0])
    assert set(data) == set(SOURCES.values())
    for row in data.values():
        assert set(row) == {"passed", "review", "failed", "frames", "n", "hz", "bins"}
        assert len(row["bins"]) == 20
        assert all(type(v) in (float, int) for v in [row["n"], row["hz"], *row["bins"]])
    for k, n in dict(passed=1132, review=9, failed=0, frames=486731).items():
        assert sum(row[k] for row in data.values()) == n
    assert sum(data["sim"]["bins"]) == 178

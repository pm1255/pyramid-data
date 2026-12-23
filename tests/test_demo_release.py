"""Exercise the actual public demo in isolation on a CPU."""

import json
import socket

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from pyramid import frames, umi
from pyramid.storage import read_unit
from scripts.demo_release import build_demo
from scripts.verify_tags import verify


def test_existing_output_is_untouched(tmp_path):
    marker = tmp_path / "existing"
    marker.write_bytes(b"keep")
    with pytest.raises(FileExistsError):
        build_demo(tmp_path)
    assert list(tmp_path.iterdir()) == [marker]
    assert marker.read_bytes() == b"keep"


def test_offline_demo(tmp_path, monkeypatch):
    def no_connections(*args, **kwargs):
        pytest.fail("The demo attempted a network connection")

    monkeypatch.setattr(socket.socket, "connect", no_connections)
    root = tmp_path / "demo"
    result = build_demo(root)
    for page in ("index.html", "annotations/index.html", "analysis/index.html"):
        assert (root / page).stat().st_size > 0

    batch = root / "runs" / result["batch"]
    quarantine = json.loads((batch / "quarantine.jsonl").read_bytes())
    assert quarantine["issues"] == ["motion"]
    assert quarantine["id"].endswith("ep000012")
    assert quarantine["license"] == "synthetic" and not quarantine["url"]
    unit = read_unit(batch / quarantine["path"])
    assert unit.meta["synthetic"] and unit.dataset == "Synthetic-UMI"
    restored = frames.to_source(unit.signals[umi.STATE], unit.meta["frame"])
    source = json.loads((root / "synthetic-input/sample-12.json").read_bytes())
    actual = restored.reshape(-1, 7)
    expected = np.asarray(source["data"][umi.STATE]).reshape(-1, 7)
    np.testing.assert_allclose(actual[:, :3], expected[:, :3], atol=1e-6)
    # A quaternion and its negative denote the same orientation.
    np.testing.assert_allclose(
        Rotation.from_quat(actual[:, 3:]).as_matrix(),
        Rotation.from_quat(expected[:, 3:]).as_matrix(),
        atol=1e-6,
    )

    stats = result["totals"]
    assert stats["accepted"] == 12 and stats["measurements"] > 0
    assert stats["subtasks"] == stats["motion_cot"] == stats["contacts"] == 0
    assert verify(root) == (13, stats["measurements"])
    assert len(result["proxy"]["recipes"]) == 4
    train_ids = {
        r["id"] for r in result["rows"] if r.get("score", {}).get("split") == "train"
    }
    assert len(train_ids) == 10 and quarantine["id"] not in train_ids
    exports = root / "analysis/runs" / result["run"]
    weights = [
        json.loads(line) for line in (exports / "train.jsonl").read_bytes().splitlines()
    ]
    assert {row["episode_id"] for row in weights} == train_ids
    assert sum(row["probability"] for row in weights) == pytest.approx(1)

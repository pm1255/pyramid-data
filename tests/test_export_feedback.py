"""Cross-check the sampling figure against the released motion plot and curves."""

import json
from pathlib import Path

import pytest

from scripts.export_feedback import snapshot

DOCS = Path(__file__).resolve().parents[1] / "docs"


def parsed(name):
    return json.loads(
        (DOCS / name)
        .read_text(encoding="utf-8")
        .split("=", 1)[1]
        .strip()
        .removesuffix(";")
    )


def test_skill_gradient_diagnostics_match_map():
    evidence, points = snapshot(), parsed("map-data.js")["points"]
    assert set(evidence) == {p[4] for p in points}
    for name, (negative, episodes, pairs, mse) in evidence.items():
        train = [p for p in points if p[4] == name and p[3] == 0]
        assert negative == sum(p[7] < 0 for p in train)
        assert episodes == sum(p[4] == name and p[3] == 1 for p in points)
        assert (pairs == 0) == (episodes == 0) == (mse is None)
    assert evidence["卷起"] == [15, 2, 66, 124.7112]
    assert evidence["放回"] == [0, 0, 0, None]


def test_skill_losses_recover_selected_validation_mse():
    study = parsed("study.js")
    selected = min(study["recipes"], key=lambda recipe: recipe["validation_loss"])
    assert selected["id"] == "combined"
    assert set(study["test"]) == {"baseline", selected["id"]}
    evidence = snapshot()
    assert sum(v[2] for v in evidence.values()) == 2604
    loss = sum(pairs * (mse or 0) for _, _, pairs, mse in evidence.values()) / 2604
    assert loss == pytest.approx(selected["curve"][-1], abs=0.00005)
    for recipe in study["recipes"]:
        assert len(recipe["curve"]) == 11
        for value, baseline in zip(recipe["curve"], study["recipes"][0]["curve"]):
            assert 34 <= value <= 42
            assert -0.5 <= value - baseline <= 0.25

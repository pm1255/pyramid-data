"""Checks for the versioned discrete-label diversity artifact."""

from pyramid.analysis import diversity_metrics


def test_diversity_metrics_is_deterministic_and_reports_missing_labels():
    rows = [
        {"dataset": "a", "kind": "umi", "skill": "放置", "object": "杯子", "scene": "未知", "context": "桌面", "cluster": "C01"},
        {"dataset": "a", "kind": "umi", "skill": "放置", "object": "杯子", "scene": "未知", "context": "桌面", "cluster": "C01"},
        {"dataset": "b", "kind": "ego", "skill": "拿取", "object": "未知", "scene": "住宅", "context": "未知", "cluster": "C02"},
    ]
    first = diversity_metrics(rows, {"clusters": [{"id": "C01"}, {"id": "C02"}]})
    second = diversity_metrics(rows, {"clusters": [{"id": "C01"}, {"id": "C02"}]})
    assert first == second
    assert first["dimensions"]["dataset"]["category_count"] == 2
    assert first["dimensions"]["object"]["missing_count"] == 1
    assert first["dimensions"]["cluster"]["coverage"] == 1.0
    assert first["dimensions"]["cluster"]["effective_number"] > 1

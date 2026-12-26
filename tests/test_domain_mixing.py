import numpy as np

from pyramid.domain_mixing import SCHEMA, plan


def test_domain_plan_uses_loss_success_and_gradient_with_bounded_curve():
    result = plan(
        {
            "schema": SCHEMA,
            "target_success_rate": 0.9,
            "benchmark_gradient": [1.0, 0.0, 0.0],
            "domains": [
                {"domain": "umi", "kind": "umi", "loss": 1.0, "success_rate": None, "gradient": [1, 0, 0], "sample_count": 100},
                {"domain": "sim", "kind": "sim", "loss": 1.4, "success_rate": 0.6, "gradient": [0.9, 0.1, 0], "sample_count": 50},
                {"domain": "robot", "kind": "robot", "loss": 1.1, "success_rate": 0.8, "gradient": [0, 1, 0], "sample_count": 25},
            ],
        },
        steps=4,
        learning_rate=0.5,
    )
    assert result["status"] == "ok"
    assert result["recommended_proportions"]["sim"] > result["base_proportions"]["sim"]
    actions = {row["domain"]: row["action"] for row in result["ranked_domains"]}
    assert actions["sim"] == "increase"
    assert actions["robot"] == "decrease"
    assert len(result["autoregressive_curve"]) == 5
    assert np.isclose(sum(result["recommended_proportions"].values()), 1.0)
    for name, value in result["recommended_proportions"].items():
        assert value <= 3 * result["base_proportions"][name] + 1e-12


def test_domain_plan_returns_to_first_layer_without_suitable_data():
    result = plan(
        {
            "schema": SCHEMA,
            "domains": [
                {"domain": "sim", "loss": 1.0, "gradient": [], "sample_count": 10},
                {"domain": "robot", "loss": 1.0, "gradient": [1, 0], "sample_count": 0},
            ],
        }
    )
    assert result["status"] == "fallback_first_layer"
    assert result["fallback"]["target_layer"] == "entry_orchestration"


def test_domain_plan_rejects_mixed_gradient_dimensions():
    result = plan(
        {
            "schema": SCHEMA,
            "benchmark_gradient": [1, 0, 0],
            "domains": [
                {"domain": "sim", "loss": 1.0, "gradient": [1, 0], "sample_count": 10},
                {"domain": "robot", "loss": 1.0, "gradient": [1, 0, 0], "sample_count": 10},
            ],
        }
    )
    assert result["status"] == "fallback_first_layer"
    assert result["reason"] == "gradient_dimension_mismatch"

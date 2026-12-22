"""Tests for trajectory comparison on real-time motion-window measurements."""

import json

import numpy as np
import pytest

from pyramid.analysis_trajectory import analyze, BINS


def row(key, fps=10, **meta):
    return dict(id=key, fps=fps, kind="umi", aligned=True, status="pass", **meta)


def window(key, a, b, dx=0.2, dy=0.1, deg=30):
    def hand(vec, turn):
        return dict(
            valid=True,
            delta_xyz_m=vec,
            path_length_m=float(np.linalg.norm(vec)),
            rotation_vector_deg=[0, turn, 0],
            rotation_deg=abs(turn),
        )

    return dict(
        episode_id=key,
        start=a,
        end=b,
        measurement=dict(
            valid=True,
            reference_frame="episode_right_anchor",
            hands=dict(left=hand([dx, 0, 0], deg), right=hand([0, dy, 0], -deg)),
        ),
    )


def test_motion_respects_elapsed_time_and_ignores_source_skill_and_gripper_units():
    a = row("a", fps=10, dataset="one", skill="拿取")
    b = row("b", fps=30, dataset="two", skill="移动")
    seen = {
        "a": [window("a", 0, 10)],
        "b": [window("b", 0, 3, 0.02, 0.01, 3), window("b", 3, 30, 0.18, 0.09, 27)],
    }
    for key, unit in [("a", "rad"), ("b", "raw")]:
        seen[key][0]["measurement"]["hands"]["left"]["gripper"] = dict(
            unit=unit,
            change="close" if key == "b" else "stable",
            delta=1e4 if key == "b" else 0.5,
        )
    d = analyze([a, b], seen)
    x = d["items"]["a"]
    assert d["meta"]["feature_count"] == 361
    assert x["distance"] == pytest.approx(0, abs=1.0e-10)
    assert x["similarity"] == pytest.approx(1.0)
    assert x["nearest_id"] == "b" and x["duplicate_candidate"]
    assert not d["pairs"][0]["same_skill"]
    assert x["duration_s"] == 1 and x["path_m"] == pytest.approx(0.3)
    assert x["rotation_deg"] == pytest.approx(60.0)
    np.testing.assert_allclose(x["speed_mps"], [[0.2, 0.1]] * BINS)


@pytest.mark.parametrize("variant", ["order", "speed", "size", "axis", "hand"])
def test_kinematic_differences_survive_projection_and_compression(variant):
    rows = [row("a"), row("b", fps=5 if variant == "speed" else 10)]
    clips = {k: [window(k, 0, 5), window(k, 5, 10, -0.2, -0.1, -30)] for k in "ab"}
    if variant == "order":
        clips["b"] = [window("b", 0, 5, -0.2, -0.1, -30), window("b", 5, 10)]
    if variant == "size":
        clips["b"][0] = window("b", 0, 5, 0.6, 0.3)
    if variant == "axis":
        clips["b"][0]["measurement"]["hands"]["left"]["rotation_vector_deg"] = [
            30,
            0,
            0,
        ]
    if variant == "hand":
        hands = clips["b"][0]["measurement"]["hands"]
        hands["left"], hands["right"] = hands["right"], hands["left"]
    result = analyze(rows, clips)
    assert result["items"]["a"]["distance"] > 0
    assert result["items"]["a"]["similarity"] < 1


def test_fit_isolation_order_independence_and_representatives():
    ids = [f"fit-{i:02d}" for i in range(40)]
    rows = [row(k, skill="放下") for k in ids]
    seen = {k: [window(k, 0, 10, 0.03 * i, 0.001 * i**2, i)] for i, k in enumerate(ids)}
    expected = analyze(rows, seen)
    assert analyze(list(reversed(rows)), seen) == expected
    seen["held"] = [window("held", 0, 10, -30.0, -40.0, 150.0)]
    actual = analyze(rows + [row("held")], seen, fit_ids=set(ids))
    assert actual["meta"]["fit_count"] == len(ids)
    assert actual["meta"]["explained_ratio"] == pytest.approx(
        expected["meta"]["explained_ratio"]
    )
    assert actual["meta"]["reference_distance"] == pytest.approx(
        expected["meta"]["reference_distance"]
    )
    assert len(actual["clusters"]) > 1
    assert sum(g["count"] for g in actual["clusters"]) == len(ids) + 1
    assert sum(g["fit_count"] for g in actual["clusters"]) == len(ids)
    for x, y in zip(actual["clusters"], expected["clusters"], strict=True):
        assert x["representative_id"] in ids
        assert x["representative_id"] == y["representative_id"]
        assert x["path_m"] == pytest.approx(y["path_m"])
    for i in ids:
        x, y = actual["items"][i], expected["items"][i]
        assert x["cluster"] == y["cluster"]
        assert [x["x"], x["y"]] == pytest.approx([y["x"], y["y"]])
    json.dumps(actual, allow_nan=False)


def test_empty_singleton_and_equal_trajectories():
    assert not analyze([], {})["items"]
    seen = {"a": [window("a", 0, 8, 0, 0, 0)]}
    one = analyze([row("a")], seen)
    assert one["items"]["a"]["nearest_id"] is None
    assert one["items"]["a"]["similarity"] is None and not one["pairs"]
    assert one["meta"]["explained_ratio"] == [0.0, 0.0]
    same = {str(i): [window(str(i), 0, 8)] for i in range(30)}
    result = analyze([row(key) for key in same], same)
    assert len(result["clusters"]) == 1
    # Deterministic tie breaking means only the first two are reciprocal.
    assert len(result["pairs"]) == 1
    assert result["pairs"][0]["similarity"] == 1.0
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize(
    "failure",
    [
        "empty",
        "nonfinite",
        "alignment",
        "status",
        "interval",
        "fps",
        "gap",
        "source",
        "invalid",
        "shape",
        "mismatch",
    ],
)
def test_invalid_measurement_never_turns_into_a_zero_motion(failure):
    meta = row("a", n=11)
    clip = [window("a", 0, 5), window("a", 5, 10)]
    m = clip[0]["measurement"]
    if failure == "empty":
        clip.clear()
    elif failure == "nonfinite":
        m["hands"]["left"]["delta_xyz_m"][0] = float("nan")
    elif failure == "alignment":
        meta["aligned"] = False
    elif failure == "status":
        meta["status"] = "review"
    elif failure == "interval":
        clip[-1]["end"] = 11
    elif failure == "fps":
        meta["fps"] = 0
    elif failure == "gap":
        clip[-1]["start"] = 6
    elif failure == "source":
        m["reference_frame"] = "source_native"
    elif failure == "invalid":
        m["hands"]["left"]["valid"] = False
    elif failure == "shape":
        m["hands"]["left"]["rotation_vector_deg"] = [0, 0]
    elif failure == "mismatch":
        clip[0]["episode_id"] = "other"
    with pytest.raises(ValueError):
        analyze([meta], {"a": clip})


def test_invalid_fit_ids():
    seen = {"a": [window("a", 0, 10)]}
    for ids in ([], ["a", "missing"]):
        with pytest.raises(ValueError):
            analyze([row("a")], seen, fit_ids=ids)
    with pytest.raises(ValueError):
        analyze([row("a"), row("a")], seen)

"""Numerical correctness, leakage guards and sampling semantics of UMI proxy training."""

from copy import deepcopy
import json

import numpy as np
import pytest

from pyramid import analysis_proxy as proxy


def window(ep, frame, x=0.02):
    return {
        "episode_id": ep,
        "start": frame,
        "end": frame + 5,
        "measurement": {
            "reference_frame": "episode_right_anchor",
            "valid": True,
            "hands": {
                "left": {"valid": True, "delta_xyz_m": [x, 0.0, -x]},
                "right": {"valid": True, "delta_xyz_m": [x / 2, x, 0.0]},
            },
        },
    }


@pytest.fixture
def data(monkeypatch):
    # Training stays real, but uses shorter runs in tests.
    monkeypatch.setattr(proxy, "_STEPS", 6)
    monkeypatch.setattr(proxy, "_WARMUP", 3)
    monkeypatch.setattr(proxy, "_CHECKPOINT", 2)
    rows = []
    windows = {}
    for i in range(20):
        ident = f"ep{i}"
        rows.append(
            dict(
                id=ident,
                source_id=f"source-{i}",
                skill="抬起" if i < 7 else "拿取",
                dataset=f"D{i % 2}",
                cluster="C1" if i < 17 else "C2",
                kind="umi",
                aligned=True,
                status="pass",
                fps=25.0,
            )
        )
        windows[ident] = [window(ident, 5 * j, (i - j) / 200) for j in range(3 + i % 4)]
    return rows, windows


def test_analytical_gradient_matches_central_difference():
    rand = np.random.default_rng(2)
    t = proxy._init(rand)
    x, y = rand.normal(size=(8, 7)), rand.normal(size=(8, 6))
    loss, grad = proxy._gradient(x, y, t)
    assert loss > 0
    eps = 1e-6
    for block, gradient in zip(t, grad):
        for row, column in [(0, 1), (2, 2), (-1, -1)]:
            original = block[row, column]
            block[row, column] = original + eps
            a = proxy._gradient(x, y, t)[0]
            block[row, column] = original - eps
            b = proxy._gradient(x, y, t)[0]
            block[row, column] = original
            assert gradient[row, column] == pytest.approx((a - b) / (2 * eps), abs=1e-8)


def test_pairs_have_physical_units_and_no_lookahead():
    seq = [window("A", 0), window("A", 5, x=0.5)]
    x, y = proxy._examples(seq, 25.0)
    np.testing.assert_allclose(x, [[2, 0, -2, 1, 2, 0, 0.2]])
    np.testing.assert_allclose(y, [[50, 0, -50, 25, 50, 0]])
    seq[1]["end"] += 5
    seq[1]["measurement"]["hands"]["right"]["delta_xyz_m"][0] = 42
    xx, yy = proxy._examples(seq, 25.0)
    np.testing.assert_array_equal(x, xx)
    assert not np.array_equal(y, yy)


def test_pair_indices_do_not_bridge_gaps_or_invalid_rows():
    seq = [window("A", 5 * i) for i in range(10)]
    seq[2]["measurement"]["valid"] = False
    seq[4]["start"] += 1
    seq[5]["measurement"]["hands"]["left"]["valid"] = False
    seq[6]["measurement"]["hands"]["right"]["delta_xyz_m"][1] = np.inf
    seq[7]["measurement"]["reference_frame"] = "camera"
    seq[9]["episode_id"] = "B"
    assert proxy.pair_indices(seq) == [(0, 1)]


def test_grouped_split_deterministic(data):
    rows, _ = data
    rows.append(dict(rows[0], id="duplicate"))
    part = proxy.split(rows)
    assert part["duplicate"] == part["ep0"]
    assert proxy.split(list(reversed(rows))) == part
    assert proxy.split(rows, seed=45) != part
    with pytest.raises(ValueError):
        proxy.split(rows + [rows[0]])


def test_training_uses_train_only_and_holdout_is_blind(data):
    rows, windows = data
    result = proxy.evaluate(rows, windows)
    assert result["status"] == "ok"
    assert result["splits"]["train"]["episodes"] == 16
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert result == proxy.evaluate(rows[::-1], windows)
    test_id = next(k for k, v in proxy.split(rows).items() if v == "test")
    windows[test_id][-1]["measurement"]["hands"]["left"]["delta_xyz_m"] = [
        1.0,
        -1.0,
        -2.0,
    ]
    changed = proxy.evaluate(rows, windows)
    assert result["test_loss"] != changed["test_loss"]
    for field in ("test_loss", "baseline_test_loss"):
        result.pop(field)
        changed.pop(field)
    assert result == changed


def test_invalid_sources_and_duplicate_data_blocked(data):
    rows, windows = data
    part = proxy.split(rows)
    for phase in ("train", "validation"):
        key = next(k for k in part if part[k] == phase)
        windows[key][0]["data_sha256"] = "same"
    with pytest.raises(ValueError, match="Duplicate recording"):
        proxy.evaluate(rows, windows)
    rows[0]["aligned"] = False
    with pytest.raises(ValueError, match="aligned"):
        proxy.evaluate(rows, windows)


def test_probabilities_are_per_pair_and_bound_to_training_partition(data):
    rows, windows = data
    result = proxy.evaluate(rows, windows)
    pairs = result["splits"]["train"]["pairs"]
    assert len(result["recipes"]) == 4
    assert result["recipes"][0]["ess"] == pytest.approx(pairs)
    assert (
        result["selected"]
        == min(result["recipes"], key=lambda r: r["validation_loss"])["id"]
    )
    for recipe in result["recipes"]:
        assert len(recipe["curve"]) == 4
        assert recipe["validation_loss"] == recipe["curve"][-1]
        k = recipe["id"]
        assert sum(
            s["probabilities"][k] for s in result["samples"].values()
        ) == pytest.approx(1)
        for item in result["samples"].values():
            p = item["pair_weights"][k]
            assert p * item["pairs"] == pytest.approx(item["probabilities"][k])
            if item["split"] == "train":
                assert 0 < p <= 3 / pairs + 1e-12
                assert item["norm"] >= 0 and -1 <= item["cosine"] <= 1
            else:
                assert p == 0
                assert item["norm"] is item["loss"] is item["cosine"] is None
    matrix = np.asarray(result["matrix"])
    np.testing.assert_allclose(matrix, matrix.T)
    np.testing.assert_allclose(np.diag(matrix), 1)
    for key in ("validation", "train", "test"):
        assert result["splits"][key]["pairs"] == sum(
            s["pairs"] for s in result["samples"].values() if s["split"] == key
        )
    assert (
        sum(r["pairs"] for r in result["validation_by_skill"])
        == result["splits"]["validation"]["pairs"]
    )


def test_cap_redistributes_remaining_mass():
    base = np.array([0.01, 0.09, 0.9])
    actual = proxy._capped_mass(base, np.array([10000.0, 100.0, 1.0]))
    np.testing.assert_allclose(actual, [0.03, 0.27, 0.70])
    assert proxy._cosine(np.zeros(2), np.ones(2)) is None
    assert proxy._cosine(np.ones(2), -np.ones(2)) == pytest.approx(-1)


def test_all_candidates_match_when_no_motion(data):
    rows, windows = data
    for seq in windows.values():
        for w in seq:
            for hand in w["measurement"]["hands"].values():
                hand["delta_xyz_m"] = [0, 0, 0]
    result = proxy.evaluate(rows, windows)
    assert result["selected"] == "baseline" and result["test_loss"] == 0.0
    assert all(s["cosine"] is None for s in result["samples"].values())
    assert all(r["validation_loss"] == 0.0 for r in result["recipes"])


def test_unusable_windows_are_excluded_and_insufficient_is_explicit(data):
    rows, windows = data
    assert proxy.evaluate([], {})["status"] == "insufficient"
    for seq in windows.values():
        del seq[1:]
    report = proxy.evaluate(rows, windows)
    assert report["status"] == "insufficient" and report["selected"] is None
    assert all(s["split"] == "excluded" for s in report["samples"].values())


def test_custom_training_equals_replayed_recipe(data):
    rows, windows = data
    reference = proxy.evaluate(rows, windows)
    custom = {
        k: v["probabilities"]["combined"]
        for k, v in reference["samples"].items()
        if v["split"] == "train"
    }
    original = deepcopy(custom)
    run = proxy.evaluate(rows, windows, custom=custom)
    assert original == custom
    assert run["recipes"][-1]["id"] == "custom"
    assert run["recipes"][:4] == reference["recipes"]
    assert run["recipes"][-1]["curve"] == reference["recipes"][-1]["curve"]
    assert run["selected"] == reference["selected"]


@pytest.mark.parametrize(
    "bad", ["unknown", "excluded", "negative", "nan", "string", "sum", "cap"]
)
def test_invalid_custom_recipes(data, bad):
    rows, windows = data
    ids = [k for k, v in proxy.split(rows).items() if v == "train"]
    custom = dict.fromkeys(ids, 1 / len(ids))
    if bad == "unknown":
        custom["alien"] = 0
    elif bad == "excluded":
        custom[next(k for k in proxy.split(rows) if k not in ids)] = custom.pop(ids[0])
    elif bad == "cap":
        custom = dict.fromkeys(ids, 0.0)
        custom[ids[0]] = 1.0
    else:
        custom[ids[0]] = {"negative": -0.1, "nan": np.nan, "string": "0", "sum": 0.5}[
            bad
        ]
    with pytest.raises(ValueError):
        proxy.evaluate(rows, windows, custom=custom)


def test_robustness_no_test_access_and_first_seed_matches(data):
    rows, windows = data
    part = proxy.split(rows)
    result = proxy.evaluate(rows, windows)

    class Guard(dict):
        def get(self, key, default=None):
            assert part[key] != "test"
            return super().get(key, default)

    replay = proxy.robustness(rows, Guard(windows))
    assert replay["runs"] == 5
    assert len(replay["recipes"]) == 4
    assert sum(r["wins"] for r in replay["recipes"]) == 5
    assert replay == proxy.robustness(rows[::-1], windows)
    for v, original in zip(replay["recipes"], result["recipes"]):
        assert v["id"] == original["id"]
        assert v["losses"][0] == original["validation_loss"]
        assert len(v["losses"]) == 5
        assert v["mean"] == pytest.approx(np.mean(v["losses"]))
        assert v["std"] == pytest.approx(np.std(v["losses"]))
        assert v["std"] > 0
    assert proxy.robustness([], {}) == {"runs": 0, "recipes": []}


def test_robustness_keeps_custom_probabilities_fixed(data):
    rows, windows = data
    original = proxy.evaluate(rows, windows)
    custom = {
        k: v["probabilities"]["gradient"]
        for k, v in original["samples"].items()
        if v["split"] == "train"
    }
    replay = proxy.robustness(rows, windows, custom=custom)
    runs = {s["id"]: s for s in replay["recipes"]}
    assert runs["custom"]["losses"] == runs["gradient"]["losses"]
    assert runs["custom"]["wins"] == 0  # pre-existing recipe wins exact ties


def test_exact_browser_round_trip_no_test_access(data):
    import base64

    rows, windows = data
    partition = proxy.split(rows)
    main = proxy.evaluate(rows, windows)

    class Guard(dict):
        def get(self, key, default=None):
            assert partition[key] != "test"
            return super().get(key, default)

    payload = proxy.browser_inputs(rows[::-1], Guard(windows))
    assert set(payload) == {
        "train_ids",
        "counts",
        "x",
        "y",
        "vx",
        "vy",
        "first",
        "last",
        "uniforms",
        "steps",
        "batch_size",
        "interval",
    }
    ids = payload["train_ids"]
    assert ids == sorted(k for k, phase in partition.items() if phase == "train")
    assert payload["counts"] == [main["samples"][k]["pairs"] for k in ids]
    assert payload["interval"] == main["budget"]["interval"]
    n = main["splits"]["train"]["pairs"]
    v = main["splits"]["validation"]["pairs"]

    def matrix(key, shape):
        raw = base64.b64decode(payload[key], validate=True)
        return np.frombuffer(raw, dtype="<f8").reshape(shape)

    x, y = matrix("x", (n, 7)), matrix("y", (n, 6))
    val = matrix("vx", (v, 7)), matrix("vy", (v, 6))
    model = matrix("first", (8, 16)), matrix("last", (17, 6))
    draws = matrix("uniforms", (payload["steps"], payload["batch_size"]))
    assert np.all((draws >= 0) & (draws < 1))
    for row in main["recipes"]:
        p = [main["samples"][k]["pair_weights"][row["id"]] for k in ids]
        _, curve = proxy._candidate(
            x, y, model, draws, val, np.repeat(p, payload["counts"])
        )
        assert curve == row["curve"]


def test_browser_insufficient_data():
    with pytest.raises(ValueError, match="浏览器配比实验"):
        proxy.browser_inputs([], {})

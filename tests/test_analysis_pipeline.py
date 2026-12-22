"""Exercise the analysis boundary with synthetic but schema-compatible UMI runs."""

from __future__ import annotations

import hashlib
import json

import pytest

from pyramid import analysis


def record(i=0, count=4):
    key = f"umi/test/{i}"
    digest = hashlib.sha256(key.encode()).hexdigest()
    row = dict(
        id=key,
        dataset="umi-a" if i % 3 else "umi-b",
        source_id=f"source/{i}",
        data_sha256=digest,
        kind="umi",
        status="pass",
        aligned=True,
        has_action=True,
        fps=20,
        n=count * 5 + 1,
        grade="B",
        published=True,
        task="Pick up the cup.",
    )
    seq = []
    for j in range(count):
        magnitude = (1 + i + j) * 0.001
        hands = {}
        for sign, side in [(-1, "left"), (1, "right")]:
            hands[side] = dict(
                valid=True,
                delta_xyz_m=[sign * magnitude, 0.0, 0.0],
                path_length_m=magnitude,
                rotation_vector_deg=[0.0, sign * j, 0.0],
                rotation_deg=float(j),
                primitives=["move"],
                gripper=dict(change="stable"),
            )
        seq.append(
            dict(
                id=f"m{j}",
                episode_id=key,
                source_id=row["source_id"],
                data_sha256=digest,
                start=j * 5,
                end=(j + 1) * 5,
                measurement=dict(
                    valid=True, reference_frame="episode_right_anchor", hands=hands
                ),
            )
        )
    row["tags"] = analysis.tags.classify(row, seq, [], [])
    row["skill"] = row["tags"]["skill"]
    return row, seq


@pytest.mark.parametrize(
    "change",
    [
        dict(kind="sim"),
        dict(kind="robot"),
        dict(kind="ego"),
        dict(status="review"),
        dict(status="fail"),
        dict(aligned=False),
        dict(has_action=False),
        dict(published=False),
        dict(n=20),
    ],
)
def test_eligibility_respects_source_gate_and_frame_limits(change):
    row, seq = record()
    assert analysis.eligible(row, seq)
    assert not analysis.eligible({**row, **change}, seq)


@pytest.mark.parametrize(
    "failure",
    [
        "gap",
        "negative",
        "short",
        "different_ids",
        "missing",
        "unknown_axes",
        "no_angle",
        "invalid_hand",
        "nonfinite",
    ],
)
def test_eligibility_requires_full_adjacent_motion(failure):
    row, seq = record()
    w = seq[0]
    m = w["measurement"]
    if failure == "gap":
        seq[1]["start"] += 1
    elif failure == "negative":
        w["start"] = -1
    elif failure == "short":
        seq = seq[:1]
    elif failure == "different_ids":
        w["episode_id"] += "-other"
    elif failure == "missing":
        m["hands"].pop("left")
    elif failure == "unknown_axes":
        m["reference_frame"] = "source_native"
    elif failure == "no_angle":
        m["hands"]["left"].pop("rotation_vector_deg")
    elif failure == "invalid_hand":
        m["hands"]["right"]["valid"] = False
    elif failure == "nonfinite":
        m["hands"]["right"]["delta_xyz_m"][0] = float("inf")
    assert not analysis.eligible(row, seq)


def draw_source(masses):
    windows = {}
    rows = []
    for i, p in enumerate(masses):
        r, seq = record(i, count=2 + i)
        r["score"] = dict(
            split="train", pairs=len(seq) - 1, probabilities={"recipe": p}
        )
        rows.append(r)
        windows[r["id"]] = seq
    return rows, windows


def test_draws_respect_split_local_frame_bounds_and_pair_probability():
    rows, windows = draw_source([0.25, 0.75, 0.0, 0.25, 0.75])
    rows[-1]["score"]["split"] = "test"
    rows[-2]["score"]["split"] = "validation"

    def draws(seed):
        return list(analysis.sample_draws(rows, windows, "recipe", seed, 256))

    picked = draws(4)
    assert len(picked) == 256 and picked == draws(4) and picked != draws(5)
    train = {r["id"]: r for r in rows[:2]}
    assert {x["episode_id"] for x in picked} == set(train)
    for draw in picked:
        key = draw["episode_id"]
        r = train[key]
        assert draw["data_sha256"] == r["data_sha256"]
        assert draw["recipe"] == "recipe" and draw["split"] == "train"
        assert draw["probability"] == pytest.approx(
            r["score"]["probabilities"]["recipe"] / (len(windows[key]) - 1)
        )
        start, boundary, end = draw["frames"]
        assert (boundary - start, end - boundary) == (5, 5)
        assert (draw["input"], draw["target"]) == (
            f"m{start // 5}",
            f"m{boundary // 5}",
        )
        assert end < r["n"]


@pytest.mark.parametrize(
    "masses",
    [
        [],
        [0.0, 0.0],
        [1.0, 0.1],
        [1.1, -0.1],
        [float("nan"), 0.5],
        [float("inf")],
    ],
)
def test_draws_refuse_invalid_probabilities(masses):
    rows, windows = draw_source(masses)
    with pytest.raises(ValueError):
        list(analysis.sample_draws(rows, windows, "recipe", 42, 5))


def test_draws_detect_changed_motion_after_fit():
    rows, windows = draw_source([1.0])
    windows[rows[0]["id"]][0]["measurement"]["valid"] = False
    with pytest.raises(ValueError):
        list(analysis.sample_draws(rows, windows, "recipe", 42, 1))


def identity():
    return dict(
        schema=analysis.SCHEMA,
        token="run-specific-id",
        summary_sha256="a" * 64,
        seed=42,
    )


@pytest.mark.parametrize(
    "changes",
    [
        dict(token="other"),
        dict(seed=43),
        dict(summary_sha256="b" * 64),
        dict(schema="frame-mass-v0"),
        dict(probabilities=[]),
    ],
)
def test_custom_must_match_batch_digest_seed_and_sampling_unit(tmp_path, changes):
    marker = identity()
    path = tmp_path / "recipe.json"
    custom = {**marker, "probabilities": {"a": 1.0}}
    path.write_text(json.dumps(custom))
    assert analysis.read_custom(None, marker, 42) is None
    assert analysis.read_custom(path, marker, 42) == custom["probabilities"]
    path.write_text(json.dumps({**custom, **changes}))
    with pytest.raises(ValueError):
        analysis.read_custom(path, marker, 42)


@pytest.mark.parametrize(
    "raw", ['"probabilities":{"a":0.0,"a":1}', '"seed":42,"probabilities":{"a":1}']
)
def test_duplicate_json_keys_are_not_silently_overwritten(tmp_path, raw):
    path = tmp_path / "weights.json"
    path.write_text(json.dumps(identity())[:-1] + "," + raw + "}")
    with pytest.raises(ValueError, match="重复"):
        analysis.read_custom(path, identity(), 42)


def test_fit_excludes_unpublished_and_exports_drawable_train_only_recipe(tmp_path):
    records = [record(i, 3 + i % 4) for i in range(14)]
    rows = [r for r, _ in records]
    windows = {r["id"]: s for r, s in records}
    rows[-1].update(published=False, status="review", grade="E")
    windows[rows[-1]["id"]] = []
    trajectories, proxy = analysis.fit(rows, windows, 42)
    assert rows[-1].keys().isdisjoint({"trajectory", "score", "cluster"})
    active = [r for r in rows if r.get("score", {}).get("split") == "train"]
    train_ids = {r["id"] for r in active}
    assert 0 < len(active) < len(rows) - 1
    assert len(active) == trajectories["meta"]["fit_count"]
    assert all(g["representative_id"] in train_ids for g in trajectories["clusters"])
    assert all(r["trajectory"]["cluster"] == r["cluster"] for r in rows[:-1])
    chosen = proxy["selected"]
    assert chosen == min(proxy["recipes"], key=lambda r: r["validation_loss"])["id"]
    data = dict(identity=identity(), rows=rows, trajectory=trajectories, proxy=proxy)
    analysis.artifacts(tmp_path, data, windows)
    draws = list(analysis.items(tmp_path / "draws.jsonl"))
    assert len(draws) == 4096 and {d["episode_id"] for d in draws} <= train_ids
    assert {
        e["episode_id"] for e in analysis.items(tmp_path / "train.jsonl")
    } == train_ids
    weights = analysis.read_custom(tmp_path / (chosen + ".json"), identity(), 42)
    assert weights.keys() == train_ids
    assert sum(weights.values()) == pytest.approx(1.0)
    assert weights == {r["id"]: r["score"]["probabilities"][chosen] for r in active}
    info = json.loads((tmp_path / "summary.json").read_bytes())
    assert info["files"]["draws.jsonl"] == analysis.digest(tmp_path / "draws.jsonl")
    assert "rows" not in info


def test_no_usable_episodes_does_not_generate_a_recipe():
    r, seq = record(count=1)
    traj, proxy = analysis.fit([r], {r["id"]: seq}, 42)
    assert proxy["selected"] is None and proxy["recipes"] == []
    assert traj["meta"]["count"] == 0 and "score" not in r

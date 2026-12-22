"""Small, offline next-window displacement experiment on verified UMI measurements.

The losses and gradients belong to this trajectory predictor, never a VLA.
Each example is an adjacent pair of motion windows in a single recording.
"""

import base64
from collections import Counter, defaultdict
import hashlib

import numpy as np


def split(rows, seed=42):
    """Group source aliases, then deterministically hold out two episode sets."""
    groups = {row["id"]: row.get("source_id") or row["id"] for row in rows}
    if len(groups) != len(rows):
        raise ValueError("Duplicate episode ID")
    keys = sorted(
        set(groups.values()),
        key=lambda key: hashlib.sha256(f"{seed}|{key}".encode()).digest(),
    )
    size = max(1, round(len(keys) * 0.1)) if len(keys) >= 3 else 0
    labels = {
        key: "test" if i < size else "validation" if i < 2 * size else "train"
        for i, key in enumerate(keys)
    }
    return {episode: labels[group] for episode, group in groups.items()}


def _displacement(window):
    m = window["measurement"]
    if not m.get("valid") or m.get("reference_frame") != "episode_right_anchor":
        return None
    hands = [m.get("hands", {}).get(side, {}) for side in ("left", "right")]
    if not all(h.get("valid") and h.get("delta_xyz_m") is not None for h in hands):
        return None
    delta = np.asarray([h["delta_xyz_m"] for h in hands], dtype=float)
    if delta.shape != (2, 3) or not np.isfinite(delta).all():
        return None
    return delta.reshape(6) * 100  # metres -> centimetres


def pair_indices(sequence):
    """Return indices into the supplied list; never bridge a gap, invalid row or episode."""
    valid = [w["start"] < w["end"] and _displacement(w) is not None for w in sequence]
    return [
        (i, i + 1)
        for i, (a, b) in enumerate(zip(sequence, sequence[1:]))
        if valid[i]
        and valid[i + 1]
        and b["start"] == a["end"]
        and b["episode_id"] == a["episode_id"]
    ]


_RECIPES = {
    "baseline": "逐窗均匀",
    "coverage": "覆盖均衡",
    "gradient": "梯度对齐",
    "combined": "覆盖与梯度",
}
_PHASES = ("train", "validation", "test")
_BATCH, _WARMUP, _STEPS, _CHECKPOINT = 128, 40, 200, 20
_HIDDEN = 16
_MAX_RATIO = 3.0


def _examples(sequence, fps):
    pairs = pair_indices(sequence)
    if not pairs:
        return None
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("Expected positive frame rate")
    # Deliberately omit gripper channels: device-specific units are not interchangeable.
    delta = [_displacement(w) for w in sequence]
    x = [
        np.r_[delta[i], (sequence[i]["end"] - sequence[i]["start"]) / fps]
        for i, _ in pairs
    ]
    y = [delta[j] for _, j in pairs]
    return np.stack(x), np.stack(y)


def _init(rng):
    # Biases are the last row of each weight matrix. Zero output bias in cm.
    return (
        np.vstack((rng.normal(size=(7, _HIDDEN)) / np.sqrt(7), np.zeros(_HIDDEN))),
        np.vstack((rng.normal(size=(_HIDDEN, 6)) / np.sqrt(_HIDDEN), np.zeros(6))),
    )


def _forward(x, y, weights):
    first, last = weights
    # Small fixed-size contractions, with the same NumPy evaluation order on CPU backends.
    hidden = np.tanh(np.einsum("ni,ij->nj", x, first[:-1]) + first[-1])
    residual = np.einsum("ni,ij->nj", hidden, last[:-1]) + last[-1] - y
    return hidden, residual


def _gradient(x, y, weights):
    """Analytic d(mean squared error in cm²)/d(theta), averaged over pairs and axes."""
    hidden, residual = _forward(x, y, weights)
    dy = (2 / residual.size) * residual
    dh = np.einsum("ni,ji->nj", dy, weights[1][:-1]) * (1 - hidden * hidden)
    return float(np.mean(residual**2)), (
        np.vstack((np.einsum("ni,nj->ij", x, dh), dh.sum(axis=0))),
        np.vstack((np.einsum("ni,nj->ij", hidden, dy), dy.sum(axis=0))),
    )


def _vector(blocks):
    return np.concatenate([m.ravel() for m in blocks])


def _cosine(a, b):
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom <= 1e-12:
        return None
    return float(np.clip(np.sum(a * b) / denom, -1, 1))


def _train(x, y, theta, draws, validation=None):
    """All candidate optimizers start with the same weights and fresh Adam moments."""
    theta = tuple(w.copy() for w in theta)
    m, v = [[np.zeros_like(w) for w in theta] for _ in range(2)]
    curve = []

    def record():
        if validation is not None:
            _, err = _forward(*validation, theta)
            curve.append(float(np.mean(err**2)))

    record()
    for step, ids in enumerate(draws, 1):
        _, gradients = _gradient(x[ids], y[ids], theta)
        for j, g in enumerate(gradients):
            m[j] = 0.9 * m[j] + 0.1 * g
            v[j] = 0.999 * v[j] + 0.001 * g**2
            mean = m[j] / (1 - 0.9**step)
            rms = np.sqrt(v[j] / (1 - 0.999**step))
            theta[j][:] -= 0.01 * mean / (rms + 1e-8)
        if step % _CHECKPOINT == 0 or step == len(draws):
            record()
    return theta, curve


def _capped_mass(base, gain):
    """Normalize with a cap relative to each episode's uniform-by-pair probability."""
    result = np.zeros_like(base, dtype=float)
    pending = np.arange(len(base))
    # If an item saturates, put the unspent mass back on unsaturated items.
    while len(pending):
        proposed = base[pending] * gain[pending]
        proposed *= (1 - result.sum()) / proposed.sum()
        limit = _MAX_RATIO * base[pending]
        done = proposed >= limit
        if not done.any():
            result[pending] = proposed
            break
        result[pending[done]] = limit[done]
        pending = pending[~done]
    return result


def _masses(rows, sizes, scores):
    base = sizes / sizes.sum()

    def share(field):
        masses = Counter()
        for row, p in zip(rows, base):
            masses[row[field]] += p
        return np.array([masses[row[field]] for row in rows])

    coverage = (share("skill") * share("cluster")) ** (-0.25)
    align = np.exp(1.25 * np.asarray([s if s is not None else 0.0 for s in scores]))
    return {
        "baseline": base,
        "coverage": _capped_mass(base, coverage),
        "gradient": _capped_mass(base, align),
        "combined": _capped_mass(base, coverage * align),
    }


def _matrix(rows, gradients, sizes, field):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row[field]].append(i)
    names = sorted(groups, key=lambda k: (-int(sizes[groups[k]].sum()), k))
    vecs = [
        np.average(gradients[groups[k]], weights=sizes[groups[k]], axis=0)
        for k in names
    ]
    return names, [[_cosine(x, y) for y in vecs] for x in vecs]


def _validation_by_skill(rows, counts, errors):
    sums, sizes = Counter(), Counter()
    start = 0
    for row, n in zip(rows, counts):
        skill = row["skill"]
        sums[skill] += float(errors[start : start + n].sum())
        sizes[skill] += int(n)
        start += n
    return [
        {"skill": skill, "pairs": n, "loss": sums[skill] / n}
        for skill, n in sorted(sizes.items(), key=lambda kv: -sums[kv[0]] / kv[1])
    ]


def _custom_mass(custom, train, counts):
    if not isinstance(custom, dict) or custom.keys() != {r["id"] for r in train}:
        raise ValueError("自定义采样概率的键须与有效训练片段 ID 完全一致")
    if any(
        isinstance(x, bool) or not isinstance(x, (int, float)) for x in custom.values()
    ):
        raise ValueError("采样概率须为数字")
    mass = np.asarray([custom[r["id"]] for r in train], dtype=float)
    if not np.isfinite(mass).all() or np.any((mass < 0) | (mass > 1)):
        raise ValueError("采样概率须为 [0,1] 内有限数")
    if abs(mass.sum() - 1) > 1e-9:
        raise ValueError("采样概率之和须为 1")
    mass /= mass.sum()
    limit = counts * (_MAX_RATIO / counts.sum())
    if np.any(mass > limit * (1 + 1e-12)):
        raise ValueError("每个窗对的采样概率不得超过均匀基线的 3 倍")
    return mass


def _sampling_seed(x, y, seed):
    rng = np.random.default_rng(seed)
    init = _init(rng)
    warm = rng.integers(0, len(x), size=(_WARMUP, _BATCH))
    reference, _ = _train(x, y, init, warm)
    # Inverse CDF sampling with identical uniform draws across candidates.
    return reference, rng.random((_STEPS, _BATCH))


def _candidate(x, y, reference, uniforms, validation, prob):
    cdf = prob.cumsum()
    cdf /= cdf[-1]
    indices = np.searchsorted(cdf, uniforms, side="right")
    return _train(x, y, reference, indices, validation)


def _repeat(x, y, validation, recipes, distributions, seed):
    """Keep the original sampling probabilities fixed, rerandomize model and draws."""
    losses = {r["id"]: [r["validation_loss"]] for r in recipes}
    for offset in range(1, 5):
        reference, uniforms = _sampling_seed(x, y, seed + offset)
        for key, prob in distributions.items():
            _, curve = _candidate(x, y, reference, uniforms, validation, prob)
            losses[key].append(curve[-1])
    scores = np.array(list(losses.values()))
    winners = scores.argmin(axis=0)  # ties favour the first candidate, as in evaluate()
    return dict(
        runs=scores.shape[1],
        recipes=[
            dict(
                id=key,
                mean=float(np.mean(curve)),
                std=float(np.std(curve)),
                wins=int((winners == i).sum()),
                losses=curve,
            )
            for i, (key, curve) in enumerate(losses.items())
        ],
    )


def evaluate(rows, windows, seed=42, custom=None):
    """Compare four bounded sampling policies and optionally one custom mixture.

    The test partition is scored after selection, only for the selected recipe
    and its control. No test/validation example receives a sampling weight.
    """
    return _experiment(rows, windows, seed, custom, mode="evaluate")


def robustness(rows, windows, seed=42, custom=None):
    """Repeat validation with five optimizer seeds, never reading any test target."""
    return _experiment(rows, windows, seed, custom, mode="repeat")


def browser_inputs(rows, windows, seed=42):
    """Pack training and validation tensors only, for offline browser comparison.

    Use the same eligible manifest as evaluate(). No held-out test window is read.
    All matrices are raw little-endian float64 bytes in row-major order.
    """
    return _experiment(rows, windows, seed, None, mode="browser")


def _pack_browser(train, counts, x, y, validation, reference, uniforms):
    def encode(matrix, shape):
        raw = np.asarray(matrix, dtype="<f8", order="C")
        if raw.shape != shape or not np.isfinite(raw).all():
            raise ValueError("代理实验输入维数或数值无效")
        return base64.b64encode(raw.tobytes(order="C")).decode("ascii")

    n, v = int(counts.sum()), len(validation[0])
    return dict(
        train_ids=[row["id"] for row in train],
        counts=counts.tolist(),
        x=encode(x, (n, 7)),
        y=encode(y, (n, 6)),
        vx=encode(validation[0], (v, 7)),
        vy=encode(validation[1], (v, 6)),
        first=encode(reference[0], (8, _HIDDEN)),
        last=encode(reference[1], (_HIDDEN + 1, 6)),
        uniforms=encode(uniforms, (_STEPS, _BATCH)),
        steps=_STEPS,
        batch_size=_BATCH,
        interval=_CHECKPOINT,
    )


def _experiment(rows, windows, seed, custom, *, mode):
    recipes = _RECIPES if custom is None else {**_RECIPES, "custom": "自定义"}
    rows = sorted(rows, key=lambda row: row["id"])
    partition = split(rows, seed)
    samples = {}
    splits = {k: {"episodes": 0, "pairs": 0, "datasets": {}} for k in _PHASES}
    grouped = {k: [] for k in _PHASES}
    by_id = {}
    seen_hash = {}
    for row in rows:
        episode = row["id"]
        if mode != "evaluate" and partition[episode] == "test":
            continue
        seq = windows.get(episode, [])
        if any(w["episode_id"] != episode for w in seq):
            raise ValueError("Measurement recording does not match manifest")
        if (
            row.get("kind", "umi") != "umi"
            or row.get("status", "pass") != "pass"
            or not row.get("aligned", True)
        ):
            raise ValueError("Only accepted, aligned UMI measurements are eligible")
        xy = _examples(seq, row["fps"]) if seq else None
        phase = partition[episode] if xy else "excluded"
        count = len(xy[0]) if xy else 0
        samples[episode] = dict(
            split=phase,
            pairs=count,
            loss=None,
            norm=None,
            cosine=None,
            probabilities=dict.fromkeys(recipes, 0.0),
            pair_weights=dict.fromkeys(recipes, 0.0),
        )
        if xy is None:
            continue
        for w in seq:
            sha = w.get("data_sha256")
            if sha and seen_hash.setdefault(sha, phase) != phase:
                raise ValueError("Duplicate recording across train/validation/test")
        by_id[episode] = xy
        grouped[phase].append(row)
        stats = splits[phase]
        stats["episodes"] += 1
        stats["pairs"] += count
        name = row["dataset"]
        stats["datasets"][name] = stats["datasets"].get(name, 0) + 1

    result = dict(
        status="insufficient",
        reason="训练、验证、测试集均需至少一个有效相邻窗对",
        seed=seed,
        model="MLP · 7 → 16 tanh → 6",
        target="前窗双手位移与时长预测下一窗双手 XYZ 净位移",
        unit="cm²",
        budget=dict(
            steps=_STEPS, batch_size=_BATCH, warmup=_WARMUP, interval=_CHECKPOINT
        ),
        splits=splits,
        samples=samples,
        skills=[],
        matrix=[],
        datasets=[],
        dataset_matrix=[],
        recipes=[],
        selected=None,
        test_loss=None,
        baseline_test_loss=None,
        validation_by_skill=[],
    )
    if not all(grouped[k] for k in _PHASES if mode == "evaluate" or k != "test"):
        if mode == "browser":
            raise ValueError("浏览器配比实验至少需要一组训练窗对和一组验证窗对")
        if custom is not None:
            raise ValueError(result["reason"])
        if mode == "repeat":
            return {"runs": 0, "recipes": []}
        return result

    def stack(phase):
        x, y = zip(*(by_id[row["id"]] for row in grouped[phase]))
        return np.concatenate(x), np.concatenate(y), np.asarray([len(z) for z in x])

    x, y, counts = stack("train")
    if custom is not None:
        custom = _custom_mass(custom, grouped["train"], counts)
    mu, sd = x.mean(0), x.std(0)
    # Drop constant training features in all partitions. Tiny centring errors
    # must not drive Adam updates on a wholly stationary recording.
    scale = np.divide(1.0, sd, where=sd >= 1e-8, out=np.zeros_like(sd))
    x = (x - mu) * scale
    validation_x, validation_y, val_counts = stack("validation")
    validation = ((validation_x - mu) * scale, validation_y)

    reference, uniforms = _sampling_seed(x, y, seed)
    train = grouped["train"]
    if mode == "browser":
        return _pack_browser(train, counts, x, y, validation, reference, uniforms)
    val_gradient = _vector(_gradient(*validation, reference)[1])
    gradients, scores = [], []
    start = 0
    for row, n in zip(train, counts):
        idx = slice(start, start + n)
        loss, blocks = _gradient(x[idx], y[idx], reference)
        g = _vector(blocks)
        angle = _cosine(g, val_gradient)
        gradients.append(g)
        scores.append(angle)
        samples[row["id"]].update(
            loss=loss, norm=float(np.linalg.norm(g)), cosine=angle
        )
        start += n

    gradients = np.stack(gradients)
    result["skills"], result["matrix"] = _matrix(train, gradients, counts, "skill")
    result["datasets"], result["dataset_matrix"] = _matrix(
        train, gradients, counts, "dataset"
    )

    candidates = {}
    distributions = {}
    mixtures = _masses(train, counts, scores)
    if custom is not None:
        mixtures["custom"] = custom
    for name, masses in mixtures.items():
        per_pair = masses / counts
        for row, mass, p in zip(train, masses, per_pair):
            entry = samples[row["id"]]
            entry["probabilities"][name] = float(mass)
            entry["pair_weights"][name] = float(p)
        prob = np.repeat(per_pair, counts)
        distributions[name] = prob
        theta, curve = _candidate(x, y, reference, uniforms, validation, prob)
        candidates[name] = theta
        result["recipes"].append(
            dict(
                id=name,
                label=recipes[name],
                validation_loss=curve[-1],
                curve=curve,
                ess=float(1.0 / np.sum(prob**2)),
            )
        )

    if mode == "repeat":
        return _repeat(x, y, validation, result["recipes"], distributions, seed)

    chosen = min(result["recipes"], key=lambda c: c["validation_loss"])["id"]
    validation_err = _forward(*validation, candidates[chosen])[1]
    test_x, test_y, _ = stack("test")

    def score(name):
        residual = _forward((test_x - mu) * scale, test_y, candidates[name])[1]
        return float(np.mean(residual**2))

    result.update(
        status="ok",
        reason="",
        selected=chosen,
        test_loss=score(chosen),
        baseline_test_loss=score("baseline"),
        validation_by_skill=_validation_by_skill(
            grouped["validation"], val_counts, (validation_err**2).mean(1)
        ),
    )
    return result

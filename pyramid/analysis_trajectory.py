"""Bimanual trajectory descriptors, clustering and review-only nearest neighbours.

Input windows contain motion measurements on half-open transition ranges [a,b).
Neither raw gripper readings nor language, source IDs, frame rate as a feature,
or success labels enter the descriptors. Fit statistics and cluster centres can
be restricted to training episodes. Nearest-neighbour search spans all records
for inspection, never for setting training probabilities.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.spatial.distance import cdist, pdist


BINS = 16
SIDES = ("left", "right")
# (relative block weight, minimum scale). The floors correspond to each block's
# physical units and prevent a nearly constant channel from amplifying noise.
BLOCKS = {
    "position_m": (0.30, 0.03),
    "velocity_mps": (0.20, 0.03),
    "body_rate_dps": (0.15, 4.0),
    "speed_mps": (0.10, 0.025),
    "turn_rate_dps": (0.05, 3.0),
    "summary": (0.20, 0.10),
}
MIN_SIMILARITY = 0.90


def _descriptor(row, windows):
    """Resample overlapping transition durations, never the window index."""
    key = row["id"]
    fps = float(row["fps"])
    if (
        not math.isfinite(fps)
        or fps <= 0
        or not windows
        or row.get("status", "pass") != "pass"
        or row.get("kind", "umi") != "umi"
        or not row.get("aligned", True)
    ):
        raise ValueError(f"{key} 需要已对齐、质检通过的 UMI 及非空运动测量")
    starts = []
    ends = []
    hand_values = []
    for w in windows:
        m = w["measurement"]
        a, b = w["start"], w["end"]
        if (
            w.get("episode_id", key) != key
            or not m.get("valid")
            or m.get("reference_frame") != "episode_right_anchor"
            or not all(isinstance(i, int) and not isinstance(i, bool) for i in (a, b))
            or a < 0
            or b <= a
            or b >= row.get("n", b + 1)
            or (ends and a != ends[-1])
        ):
            raise ValueError(f"{key} 窗口错配、无效或时间不连续")
        starts.append(a)
        ends.append(b)
        measured = []
        for side in SIDES:
            hand = m.get("hands", {}).get(side, {})
            if not hand.get("valid"):
                raise ValueError(f"{key} 缺少有效双手测量")
            d, rv = hand["delta_xyz_m"], hand["rotation_vector_deg"]
            if len(d) != 3 or len(rv) != 3:
                raise ValueError(f"{key} 位移和旋转向量应为三维")
            measured.append([*d, *rv, hand["path_length_m"], hand["rotation_deg"]])
        hand_values.append(measured)

    values = np.asarray(hand_values, dtype=float)
    if (
        not np.isfinite(values).all()
        or np.any(values[:, :, 6:] < 0)
        or np.any(np.linalg.norm(values[:, :, :3], axis=2) > values[:, :, 6] + 1.0e-5)
    ):
        raise ValueError(f"{key} 测量无效或路径短于净位移")

    duration = (ends[-1] - starts[0]) / fps
    edges = np.linspace(starts[0], ends[-1], BINS + 1)[:, None]
    overlap = np.minimum(edges[1:], ends) - np.maximum(edges[:-1], starts)
    fraction = np.maximum(overlap, 0.0) / np.subtract(ends, starts)
    # Assume uniform rates inside an observed window. Rotation vectors are
    # local angular-rate features, never interpreted as an absolute orientation.
    per_bin = np.einsum("ij,jkm->ikm", fraction, values)
    rates = per_bin / (duration / BINS)
    path, turn = values[:, :, 6].sum(axis=0), values[:, :, 7].sum(axis=0)
    speed = rates[:, :, 6]
    balance = path[0] / max(path.sum(), 1.0e-9)
    simultaneous = 2 * speed.min(axis=1).sum() / max(speed.sum(), 1.0e-9)
    blocks = {
        "position_m": np.cumsum(per_bin[:, :, :3], axis=0),
        "velocity_mps": rates[:, :, :3],
        "body_rate_dps": rates[:, :, 3:6],
        "speed_mps": speed,
        "turn_rate_dps": rates[:, :, 7],
        "summary": np.r_[
            np.log1p(duration),
            np.log1p(path),
            np.log1p(turn / 90.0),
            np.log1p(path / duration * 5),
            balance,
            simultaneous,
        ],
    }
    record = dict(
        duration_s=float(duration),
        path_m=float(path.sum()),
        rotation_deg=float(turn.sum()),
        speed_mps=speed.round(5).tolist(),
        left_share=float(balance),
        simultaneous=float(simultaneous),
    )
    return blocks, record


def _encode(features, fit):
    parts = []
    for name, (weight, lower) in BLOCKS.items():
        matrix = np.stack([f[name].ravel() for f in features])
        q1, centre, q3 = np.percentile(matrix[fit], [25, 50, 75], axis=0)
        scale = np.maximum((q3 - q1) / 1.349, lower)
        # Smooth compression avoids making distinct outliers exactly equal.
        final = np.arcsinh((matrix - centre) / scale)
        parts.append(final * math.sqrt(weight / matrix.shape[1]))
    return np.column_stack(parts)


def _project(x, fit):
    """Two-component training PCA used only for the plot."""
    z = x - x[fit].mean(axis=0)
    points = np.zeros((len(x), 2))
    ratio = np.zeros(2)
    if len(fit) > 1:
        _, s, v = np.linalg.svd(z[fit], full_matrices=False)
        # Eigenvector signs are otherwise implementation dependent.
        for i in range(min(2, len(s))):
            if s[i] < 1.0e-10:
                break
            points[:, i] = np.einsum("ij,j->i", z, v[i]) * np.sign(
                v[i, np.argmax(abs(v[i]))]
            )
            ratio[i] = s[i] ** 2 / np.sum(s**2)
    return points, ratio.tolist()


def _centres(train, rng):
    """Seeded k-means++ with multiple starts and no empty centres."""
    k = min(16, max(1, round(math.sqrt(len(train) / 6))), len(np.unique(train, axis=0)))
    if k == 1:
        return train.mean(axis=0, keepdims=True)
    best, loss = None, math.inf
    for _ in range(5):
        centres = [train[rng.integers(len(train))]]
        nearest = np.full(len(train), math.inf)
        while len(centres) < k:
            dist = cdist(train, centres[-1][None], "sqeuclidean").ravel()
            nearest = np.minimum(nearest, dist)
            if nearest.sum() < 1.0e-16:
                break
            centres.append(train[rng.choice(len(train), p=nearest / nearest.sum())])
        centres = np.asarray(centres)
        for _ in range(50):
            assigned = cdist(train, centres, "sqeuclidean").argmin(axis=1)
            update = np.stack(
                [train[assigned == j].mean(axis=0) for j in np.unique(assigned)]
            )
            if centres.shape == update.shape and np.allclose(
                update, centres, atol=1.0e-8, rtol=0
            ):
                centres = update
                break
            centres = update
        sq = cdist(train, centres, "sqeuclidean")
        cost = sq.min(axis=1).sum()
        if cost < loss:
            best, loss = centres[np.unique(sq.argmin(axis=1))], cost
    return best


def _summaries(x, fit, centres, ids, records):
    distances = cdist(x, centres)
    assigned = distances.argmin(axis=1)
    groups = []
    for k in range(len(centres)):
        members = fit[assigned[fit] == k]
        rep = members[distances[members, k].argmin()]

        def median(field):
            return float(np.median([records[i][field] for i in members]))

        summary = dict(
            representative_id=ids[rep],
            count=int((assigned == k).sum()),
            fit_count=len(members),
            duration_s=median("duration_s"),
            path_m=median("path_m"),
            rotation_deg=median("rotation_deg"),
            left_share=median("left_share"),
            simultaneous=median("simultaneous"),
        )
        groups.append((k, summary))
    groups.sort(key=lambda pair: (pair[1]["duration_s"], pair[1]["representative_id"]))
    summaries = []
    for number, (k, group) in enumerate(groups, 1):
        key = f"C{number:02d}"
        balance = group["left_share"]
        if group["path_m"] < 0.01:
            text = "低位移"
        elif balance > 0.6:
            text = "左手为主"
        elif balance < 0.4:
            text = "右手为主"
        elif group["simultaneous"] >= 0.72:
            text = "双手同动"
        else:
            text = "双手错时"
        group.update(
            id=key,
            label=f"{text} · {group['duration_s']:.1f} 秒 · {group['path_m']:.1f} 米",
        )
        summaries.append(group)
        for idx in np.flatnonzero(assigned == k):
            records[idx]["cluster"] = key
    return summaries


def _neighbours(x, fit, rows, records):
    # Cap memory for the reference-scale estimate and nearest-neighbour pass.
    subset = fit[np.linspace(0, len(fit) - 1, min(len(fit), 1024), dtype=int)]
    pair_dist = pdist(x[subset])
    reference = float(np.median(pair_dist)) if len(pair_dist) else 1.0
    if reference < 1.0e-9:
        reference = 1.0
    if len(rows) == 1:
        records[0].update(
            nearest_id=None, distance=None, similarity=None, duplicate_candidate=False
        )
        return [], reference
    nearest = np.zeros(len(x), dtype=int)
    for start in range(0, len(x), 128):
        dist = cdist(x[start : start + 128], x)
        idx = np.arange(len(dist))
        dist[idx, start + idx] = math.inf
        neighbour = dist.argmin(axis=1)
        nearest[start : start + len(dist)] = neighbour
        for i, j in enumerate(neighbour):
            d = float(dist[i, j])
            records[start + i].update(
                nearest_id=rows[j]["id"],
                distance=d,
                similarity=1.0 / (1.0 + (d / reference) ** 2),
                duplicate_candidate=False,
            )
    pairs = []
    for i, j in enumerate(nearest):
        if i >= j or nearest[j] != i:
            continue
        a, b = records[i], records[j]
        if (
            a["similarity"] < MIN_SIMILARITY
            or max(a["duration_s"], b["duration_s"])
            > 1.25 * min(a["duration_s"], b["duration_s"])
            or max(a["path_m"], b["path_m"])
            > 1.35 * min(a["path_m"], b["path_m"]) + 0.02
        ):
            continue
        a["duplicate_candidate"] = b["duplicate_candidate"] = True
        tag = rows[i].get("skill")
        pairs.append(
            dict(
                a=rows[i]["id"],
                b=rows[j]["id"],
                distance=a["distance"],
                similarity=a["similarity"],
                same_skill=bool(tag and tag != "未知" and tag == rows[j].get("skill")),
            )
        )
    return sorted(pairs, key=lambda pair: pair["distance"]), reference


def analyze(rows, windows, seed=42, fit_ids=None):
    """Cluster aligned episodes using only verified measured movement.

    fit_ids optionally restricts fitting. Statistical summaries (except count)
    and representatives are from the fit subset. Similarity scores are ranking
    heuristics, not probabilities or proof of duplicate source recordings.
    """
    rows = sorted(rows, key=lambda row: row["id"])
    ids = [row["id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("轨迹 ID 重复")
    selected = set(ids if fit_ids is None else fit_ids)
    if selected.difference(ids) or (ids and not selected):
        raise ValueError("拟合片段应为已知片段的非空子集")
    fit = np.asarray([i for i, key in enumerate(ids) if key in selected], dtype=int)
    meta = dict(
        fit_count=len(fit),
        count=len(ids),
        seed=int(seed),
        bins=BINS,
        explained_ratio=[0.0, 0.0],
        similarity_threshold=MIN_SIMILARITY,
        version="bimanual-window-v1",
        block_weights={k: v[0] for k, v in BLOCKS.items()},
    )
    if not ids:
        return dict(items={}, clusters=[], pairs=[], meta=meta)
    f, records = zip(*[_descriptor(row, windows.get(row["id"], [])) for row in rows])
    x = _encode(f, fit)
    plot, explained = _project(x, fit)
    centres = _centres(x[fit], np.random.default_rng(seed))
    groups = _summaries(x, fit, centres, ids, records)
    pairs, ref = _neighbours(x, fit, rows, records)
    for item, (px, py) in zip(records, plot):
        item.update(x=float(px), y=float(py))
    meta.update(
        explained_ratio=explained, reference_distance=ref, feature_count=x.shape[1]
    )
    return dict(items=dict(zip(ids, records)), clusters=groups, pairs=pairs, meta=meta)

"""Versioned data analysis for verified Pyramid annotations. Never mutates source units."""

from collections import defaultdict
from collections import Counter
from datetime import datetime
import json
import math
from pathlib import Path
import tempfile
import uuid

import numpy as np

from . import (
    analysis_proxy as proxy,
    analysis_tags as tags,
    analysis_trajectory as trajectory,
    domain_mixing,
)
from .annotation.driver import verify
from .storage import digest

PROJECT = Path(__file__).resolve().parents[1]
FRONT = PROJECT / "frontend"
DIMS = (
    "skill",
    "object",
    "scene",
    "context",
    "coordination",
    "motion",
    "direction",
    "gripper",
)
SCHEMA = "pyramid-motion-pairs-v1"


def encode(d):
    return json.dumps(d, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def items(path):
    with path.open(encoding="utf8") as f:
        for line in f:
            yield json.loads(line)


def write_lines(path, lines):
    with path.open("w", encoding="utf8") as f:
        for d in lines:
            f.write(encode(d) + "\n")


def read_published(root, marker):
    # This also recomputes per-episode grades and checks the source parquet files.
    verify(root, marker=marker)
    batch = root / "annotations/runs" / marker["token"]
    summary = json.loads((batch / "summary.json").read_bytes())
    if summary["token"] != marker["token"] or summary["batch"] != marker["batch"]:
        raise ValueError("标注批次不匹配")
    manifest = root / summary["manifest"]
    original = {r["id"]: r for r in items(manifest)}
    published = {r["id"] for r in items(batch / "accepted.jsonl")}

    def by_episode(name):
        out = defaultdict(list)
        for d in items(batch / (name + ".jsonl")):
            k = d["episode_id"]
            if k not in published or k not in original:
                raise ValueError("发布清单中混入隔离片段")
            out[k].append(d)
        for seq in out.values():
            seq.sort(key=lambda event: (event["start"], event["end"]))
        return out

    windows = by_episode("measurements")
    subtasks = by_episode("subtasks")
    motions = by_episode("motion_cot")
    episodes = []
    for a in summary["rows"]:
        k = a["id"]
        src = original[k]
        if a["source_status"] != src["status"] or (k in published) != (
            a["grade"] not in ("D", "E")
        ):
            raise ValueError("源质检或发布状态不一致")
        # Include separately attached, verified video evidence, absent from the initial manifest.
        record = json.loads((batch / a["path"] / "record.json").read_bytes())
        if any(
            x["data_sha256"] != record["data_sha256"]
            for x in windows[k] + subtasks[k] + motions[k]
        ):
            raise ValueError("标注和原始数据不对应")
        row = {
            name: src.get(name)
            for name in (
                "id",
                "task",
                "source_id",
                "dataset",
                "kind",
                "status",
                "fps",
                "n",
                "seconds",
                "aligned",
                "action_space",
                "hand_origin",
                "has_action",
                "valid_state_frames",
                "valid_action_frames",
                "license",
                "issues",
            )
        }
        row.update(
            grade=a["grade"],
            published=k in published,
            counts=a["counts"],
            reasons=a["issues"],
            video=bool(record["cameras"]),
            data_sha256=record["data_sha256"],
        )
        row["tags"] = tags.classify(row, windows[k], subtasks[k], motions[k])
        row.update({dim: row["tags"][dim] for dim in DIMS})
        episodes.append(row)
    if len({r["id"] for r in episodes}) != len(episodes):
        raise ValueError("标注批次有重复 ID")
    return summary, episodes, windows


def eligible(row, seq):
    if (
        row["status"] != "pass"
        or not row["published"]
        or row["kind"] != "umi"
        or not row["aligned"]
        or not row["has_action"]
        or len(seq) < 2
    ):
        return False
    # The feature extractor relies on a continuous, bimanual measurement interval.
    return len(proxy.pair_indices(seq)) == len(seq) - 1 and all(
        w["episode_id"] == row["id"]
        and 0 <= w["start"] < w["end"] < row["n"]
        and all(
            w["measurement"]["hands"][s].get("rotation_vector_deg") is not None
            for s in ("left", "right")
        )
        for w in seq
    )


def replays(root, token):
    from . import ego2robot

    gallery = []
    if not (root / ".work/ego2robot/current.json").exists():
        return gallery
    meta = ego2robot.current(root)
    if not meta or meta["batch"] != token:
        return gallery
    for clip in meta["clips"]:
        i = clip["index"]
        entry = {k: clip[k] for k in ("title", "index", "mode", "frames", "fps")}
        entry.update(token=meta["token"], qa=clip.get("qa"))
        if clip["mode"] == "overlay":
            detail = json.loads(
                ego2robot.file_for(root, meta["token"], f"{i}.json").read_bytes()
            )
            error = detail["signals"].get("observation.tracking_error")
            if error:
                entry["errors"] = [round(1000 * max(x), 3) for x in error]
                entry["warnings"] = sum(max(x) > 0.01 for x in error)
            entry["valid"] = detail["clip"]["provenance"]["validation"]
        gallery.append(entry)
    return gallery


def read_custom(path, marker, seed):
    if not path:
        return None

    def no_duplicate(pairs):
        out = dict(pairs)
        if len(out) != len(pairs):
            raise ValueError("配比中有重复 ID")
        return out

    obj = json.loads(Path(path).read_bytes(), object_pairs_hook=no_duplicate)
    if (
        not isinstance(obj, dict)
        or obj.get("schema") != SCHEMA
        or obj.get("summary_sha256") != marker["summary_sha256"]
        or obj.get("seed") != seed
        or obj.get("token") != marker["token"]
        or not isinstance(obj.get("probabilities"), dict)
    ):
        raise ValueError("配比文件与当前标注批次、种子或采样单位不匹配")
    return obj["probabilities"]


def fit(rows, windows, seed, custom=None):
    pool = [row for row in rows if eligible(row, windows[row["id"]])]
    partition = proxy.split(pool, seed)
    train = {k for k, v in partition.items() if v == "train"}
    traj = trajectory.analyze(pool, windows, seed=seed, fit_ids=train)
    vectors = traj.pop("items")
    for row in pool:
        row["trajectory"] = vectors[row["id"]]
        row["cluster"] = row["trajectory"]["cluster"]
    results = proxy.evaluate(
        pool, windows, seed=seed, **({"custom": custom} if custom is not None else {})
    )
    if results["status"] == "ok":
        results["stability"] = proxy.robustness(pool, windows, seed=seed, custom=custom)
    scores = results.pop("samples")
    for row in pool:
        row["score"] = scores[row["id"]]
    return traj, results


def diversity_metrics(rows, trajectory=None):
    """Return auditable discrete-label diversity statistics.

    The metric is calculated on episode-level labels after the same source and
    publication gates used by the analysis pool.  It is descriptive only.  It
    does not turn an inferred label into a physical event and it never affects
    sampling probabilities.
    """

    dimensions = ("dataset", "kind", "skill", "object", "scene", "context", "cluster")
    expected = {
        "skill": len(getattr(tags, "_SKILLS", {})),
        "object": len(getattr(tags, "_OBJECTS", {})),
        "scene": len(getattr(tags, "_SCENES", {})),
        "context": len(getattr(tags, "_CONTEXTS", {})),
    }

    def one(name):
        values = []
        for row in rows:
            value = row.get(name, tags.UNKNOWN)
            if value in (None, ""):
                value = tags.UNKNOWN
            values.append(str(value))
        counts = Counter(values)
        total = sum(counts.values())
        probs = [count / total for count in counts.values()] if total else []
        entropy = -sum(p * math.log(p) for p in probs if p > 0)
        category_count = len(counts)
        denominator = expected.get(name) or category_count
        missing = counts.get(tags.UNKNOWN, 0)
        known_category_count = category_count - int(tags.UNKNOWN in counts)
        return {
            "count": total,
            "category_count": category_count,
            "known_category_count": known_category_count,
            "missing_count": missing,
            "missing_share": float(missing / total) if total else 0.0,
            "counts": dict(sorted(counts.items(), key=lambda item: (-item[1], item[0]))),
            "entropy_nats": float(entropy),
            "normalized_entropy": float(entropy / math.log(denominator))
            if denominator > 1
            else 0.0,
            "effective_number": float(math.exp(entropy)),
            "top_share": float(max(probs, default=0.0)),
            "coverage": min(float(known_category_count / denominator), 1.0)
            if denominator
            else 0.0,
        }

    result = {
        "version": "pyramid-diversity-1.0",
        "unit": "episode",
        "scope": "analysis_rows",
        "dimensions": {name: one(name) for name in dimensions if name != "cluster"},
    }
    if trajectory and trajectory.get("clusters"):
        # Clusters are assigned only to eligible UMI episodes.  Keep this
        # separate from instruction labels so a missing semantic label remains
        # visible in the report.
        cluster_rows = [row for row in rows if row.get("cluster")]
        values = [str(row["cluster"]) for row in cluster_rows]
        counts = Counter(values)
        total = sum(counts.values())
        probs = [count / total for count in counts.values()] if total else []
        entropy = -sum(p * math.log(p) for p in probs if p > 0)
        denominator = len(trajectory["clusters"])
        result["dimensions"]["cluster"] = {
            "count": total,
            "category_count": len(counts),
            "known_category_count": len(counts),
            "missing_count": 0,
            "missing_share": 0.0,
            "counts": dict(sorted(counts.items(), key=lambda item: (-item[1], item[0]))),
            "entropy_nats": float(entropy),
            "normalized_entropy": float(entropy / math.log(denominator))
            if denominator > 1
            else 0.0,
            "effective_number": float(math.exp(entropy)),
            "top_share": float(max(probs, default=0.0)),
            "coverage": min(float(len(counts) / denominator), 1.0)
            if denominator
            else 0.0,
            "cluster_count": denominator,
            "eligible_count": len(cluster_rows),
        }
    return result


def sample_draws(rows, windows, recipe, seed, size):
    """With replacement. The training unit is a within-episode pair, never an entire frame."""
    train = [r for r in rows if r.get("score", {}).get("split") == "train"]
    probs = np.array([r["score"]["probabilities"][recipe] for r in train])
    if (
        not np.isfinite(probs).all()
        or (probs < 0).any()
        or abs(probs.sum() - 1) > 1.0e-8
    ):
        raise ValueError("训练抽样概率异常")
    rng = np.random.default_rng(seed)
    active = {}
    for i in rng.choice(len(train), size=size, p=probs):
        r = train[i]
        key = r["id"]
        seq = windows[key]
        if key not in active:
            if any(
                w["episode_id"] != key or w.get("data_sha256") != r["data_sha256"]
                for w in seq
            ):
                raise ValueError("采样窗口与源数据不匹配")
            active[key] = proxy.pair_indices(seq)
        pairs = active[key]
        if len(pairs) != r["score"]["pairs"]:
            raise ValueError("窗对数已改变")
        a, b = pairs[rng.integers(len(pairs))]
        yield dict(
            episode_id=key,
            data_sha256=r["data_sha256"],
            split="train",
            recipe=recipe,
            probability=float(probs[i] / len(pairs)),
            input=seq[a]["id"],
            target=seq[b]["id"],
            frames=[seq[a]["start"], seq[a]["end"], seq[b]["end"]],
        )


def artifacts(folder, data, windows):
    rows = data["rows"]
    write_lines(
        folder / "tags.jsonl",
        (
            dict(id=r["id"], published=r["published"], grade=r["grade"], **r["tags"])
            for r in rows
        ),
    )
    write_lines(
        folder / "windows.jsonl",
        (
            {
                **tags.window_tags(w),
                **{field: w[field] for field in ("episode_id", "id", "start", "end")},
            }
            for seq in windows.values()
            for w in seq
        ),
    )
    write_lines(
        folder / "trajectories.jsonl",
        (dict(id=r["id"], **r["trajectory"]) for r in rows if "trajectory" in r),
    )
    write_lines(
        folder / "scores.jsonl",
        (dict(id=r["id"], **r["score"]) for r in rows if "score" in r),
    )
    metrics = data.get("diversity")
    if metrics is None:
        metrics = diversity_metrics(rows, data.get("trajectory"))
    (folder / "diversity.json").write_text(encode(metrics))
    (folder / "domain_mix.json").write_text(
        encode(data.get("domain_mix", domain_mixing.plan({
            "schema": domain_mixing.SCHEMA,
            "domains": [],
        })))
    )
    result = data["proxy"]
    if result["selected"]:
        selected = result["selected"]
        train = [r for r in rows if r.get("score", {}).get("split") == "train"]
        for cfg in result["recipes"]:
            name = cfg["id"]
            weights = {r["id"]: r["score"]["probabilities"][name] for r in train}
            (folder / f"{name}.json").write_text(
                encode(dict(**data["identity"], recipe=name, probabilities=weights))
            )
        write_lines(
            folder / "train.jsonl",
            (
                dict(
                    episode_id=r["id"],
                    dataset=r["dataset"],
                    source_id=r["source_id"],
                    data_sha256=r["data_sha256"],
                    skill=r["skill"],
                    cluster=r["cluster"],
                    pairs=r["score"]["pairs"],
                    recipe=selected,
                    split="train",
                    probability=r["score"]["probabilities"][selected],
                    pair_probability=r["score"]["pair_weights"][selected],
                )
                for r in train
            ),
        )
        write_lines(
            folder / "draws.jsonl",
            sample_draws(rows, windows, selected, data["identity"]["seed"], 4096),
        )
    summary = {k: v for k, v in data.items() if k != "rows"}
    summary["files"] = {p.name: digest(p) for p in folder.iterdir() if p.is_file()}
    (folder / "summary.json").write_text(encode(summary))


def page(data):
    source = (FRONT / "analysis.html").read_text()
    for key in ("css", "js"):
        source = source.replace(
            "/*__" + key.upper() + "__*/", (FRONT / ("analysis." + key)).read_text()
        )
    source = source.replace("/*__TRIAL__*/", (FRONT / "analysis_trial.js").read_text())
    return source.replace("/*__DATA__*/", encode(data).replace("<", "\\u003c"))


def build(root, seed=42, custom_path=None, domain_metrics_path=None, progress=lambda msg: None):
    root = Path(root).resolve()
    if not 0 <= seed <= 2**32 - 1:
        raise ValueError("随机种子应为 32 位非负整数")
    pointer = root / "annotations/current.json"
    marker = json.loads(pointer.read_bytes())
    custom = read_custom(custom_path, marker, seed)
    progress("复验标注和源数据，生成指令与运动标签")
    summary, rows, windows = read_published(root, marker)
    progress("提取轨迹特征，按来源划分片段，训练并比较采样配方")
    traj, results = fit(rows, windows, seed, custom)
    diversity = diversity_metrics(rows, traj)
    if domain_metrics_path:
        payload = json.loads(Path(domain_metrics_path).read_text(encoding="utf8"))
        domain_mix = domain_mixing.plan(payload)
    else:
        domain_mix = domain_mixing.plan(
            {"schema": domain_mixing.SCHEMA, "domains": []}
        )
    uid = uuid.uuid4().hex[:16]
    data = dict(
        run=uid,
        created=datetime.now().astimezone().isoformat(timespec="seconds"),
        identity=dict(
            schema=SCHEMA,
            token=marker["token"],
            seed=seed,
            summary_sha256=marker["summary_sha256"],
        ),
        source=summary["source"],
        batch=summary["batch"],
        tag_version=tags.TAG_VERSION,
        measurements_sha256=summary["files"]["measurements.jsonl"],
        totals=summary["totals"],
        rows=rows,
        trajectory=traj,
        diversity=diversity,
        domain_mix=domain_mix,
        proxy=results,
        clips=replays(root, marker["token"]),
        models=[summary["model"], summary["judge"]],
        code={p.name: digest(p) for p in Path(__file__).parent.glob("analysis*.py")},
    )
    progress("导出训练窗对权重、标签、抽样记录和交互式工作台")
    out = root / "analysis"
    runs = out / "runs"
    if out.is_symlink() or runs.is_symlink():
        raise ValueError("分析目录不允许符号链接")
    runs.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as temp:
        temp = Path(temp)
        folder = temp / "artifacts"
        folder.mkdir()
        artifacts(folder, data, windows)
        if results["status"] == "ok":
            data["browser"] = proxy.browser_inputs(
                [r for r in rows if "score" in r], windows, seed=seed
            )
        (temp / "index.html").write_text(page(data))
        if json.loads(pointer.read_bytes()) != marker:
            raise RuntimeError("生成期间标注批次改变，请重新执行分析")
        folder.rename(runs / uid)
        (temp / "index.html").replace(out / "index.html")
    return data

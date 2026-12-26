"""Domain-level Remix planning from benchmark loss, success and gradients."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np


SCHEMA = "pyramid-domain-ratio-v1"
DEFAULT_STEPS = 8
DEFAULT_MAX_RATIO = 3.0


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _cosine(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape:
        return None
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return None if denom <= 1e-12 else float(np.clip(np.dot(a, b) / denom, -1, 1))


def _normalise(x):
    x = np.asarray(x, dtype=float)
    if len(x) == 0 or not np.isfinite(x).all() or np.any(x < 0) or x.sum() <= 0:
        return np.full(len(x), 1 / len(x)) if len(x) else x
    return x / x.sum()


def _request(reason, rejected=None):
    return {
        "target_layer": "entry_orchestration",
        "reason": "no_suitable_dataset",
        "message": "没有足够的域级证据，返回第一层补采、重新接入或重新质检。",
        "detail": reason,
        "rejected": rejected or [],
        "required_fields": ["domain", "loss", "gradient", "sample_count"],
    }


def _fallback_result(reason, rejected=None):
    request = _request(reason, rejected)
    return {
        "schema": SCHEMA,
        "status": "fallback_first_layer",
        "reason": reason,
        "rejected": rejected or [],
        "request": request,
        "fallback": request,
    }


def _eligible(raw, minimum_samples=8, minimum_quality=0.0):
    if not isinstance(raw, dict) or not isinstance(raw.get("domain"), str) or not raw["domain"]:
        return False, "invalid_domain"
    if raw.get("eligible", True) is False:
        return False, "ineligible"
    if not _number(raw.get("loss")) or float(raw["loss"]) < 0:
        return False, "invalid_loss"
    if not _number(raw.get("sample_count")) or float(raw["sample_count"]) < minimum_samples:
        return False, "invalid_sample_count"
    gradient = raw.get("gradient")
    if not isinstance(gradient, (list, tuple)) or not gradient or not all(_number(x) for x in gradient):
        return False, "missing_gradient"
    success = raw.get("success_rate")
    if success is not None and (not _number(success) or not 0 <= float(success) <= 1):
        return False, "invalid_success_rate"
    quality = raw.get("quality_pass_rate", 1.0)
    if not _number(quality) or not 0 <= float(quality) <= 1 or float(quality) < minimum_quality:
        return False, "quality_pass_rate_below_threshold"
    return True, ""


def _bounded(base, gain, maximum):
    base = _normalise(base)
    result = np.zeros_like(base)
    pending = np.arange(len(base))
    while len(pending):
        proposal = base[pending] * gain[pending]
        if proposal.sum() <= 0 or not np.isfinite(proposal).all():
            proposal = base[pending].copy()
        proposal *= (1 - result.sum()) / proposal.sum()
        limits = maximum * base[pending]
        saturated = proposal >= limits
        if not saturated.any():
            result[pending] = proposal
            break
        result[pending[saturated]] = limits[saturated]
        pending = pending[~saturated]
    return _normalise(result)


def plan(payload, *, steps=DEFAULT_STEPS, learning_rate=0.35, max_ratio=DEFAULT_MAX_RATIO):
    """Build a bounded domain-ratio plan and its autoregressive curve."""

    if not isinstance(payload, dict):
        return _fallback_result("invalid_payload")
    if payload.get("schema", SCHEMA) not in {SCHEMA, "pyramid-domain-mix-v1"}:
        return _fallback_result("schema_mismatch")
    raw = payload.get("domains")
    if not isinstance(raw, list) or not raw:
        return _fallback_result("no_domain_metrics")
    minimum_samples = payload.get("min_sample_count", 8)
    minimum_quality = payload.get("min_quality_pass_rate", 0.0)
    if not _number(minimum_samples) or minimum_samples < 1:
        raise ValueError("min_sample_count must be positive")
    if not _number(minimum_quality) or not 0 <= float(minimum_quality) <= 1:
        raise ValueError("min_quality_pass_rate must be between 0 and 1")
    clean, rejected = [], []
    for item in raw:
        ok, reason = _eligible(item, minimum_samples, minimum_quality)
        if not ok:
            rejected.append({"domain": item.get("domain") if isinstance(item, dict) else None, "reason": reason})
            continue
        clean.append({**item, "loss": float(item["loss"]), "sample_count": int(item["sample_count"]), "gradient": [float(x) for x in item["gradient"]]})
    if not clean:
        return _fallback_result("no_suitable_domain", rejected)
    dims = {len(x["gradient"]) for x in clean}
    benchmark = payload.get("benchmark_gradient")
    if not isinstance(benchmark, (list, tuple)) or not benchmark or not all(_number(x) for x in benchmark):
        return _fallback_result("missing_benchmark_gradient", rejected)
    if len(dims) != 1 or len(benchmark) != next(iter(dims)):
        return _fallback_result("gradient_dimension_mismatch", rejected)
    cos = [_cosine(x["gradient"], benchmark) for x in clean]
    if any(x is None for x in cos):
        return _fallback_result("zero_gradient", rejected)
    base = _normalise([x["sample_count"] for x in clean])
    losses = np.asarray([x["loss"] for x in clean], dtype=float)
    target_success = payload.get("success_target", payload.get("target_success_rate", 0.9))
    known_success = [x["success_rate"] for x in clean if x.get("success_rate") is not None]
    if target_success is None and known_success:
        target_success = max(known_success)
    if target_success is not None and (not _number(target_success) or not 0 <= float(target_success) <= 1):
        raise ValueError("success_target must be between 0 and 1")
    median = float(np.median(losses))
    loss_need = np.maximum((losses - median) / max(abs(median), 1e-9), 0)
    success_need = np.asarray([
        max(float(target_success) - x["success_rate"], 0) if target_success is not None and x.get("success_rate") is not None else 0
        for x in clean
    ])
    alignment = np.maximum(np.asarray(cos, dtype=float), 0.0)
    gain = np.exp(0.9 * alignment) * (1 + 0.75 * np.minimum(loss_need, 1) + 0.5 * success_need)
    recommended = _bounded(base, gain, max_ratio)
    rows = []
    for i, x in enumerate(clean):
        rows.append({
            "domain": x["domain"], "kind": x.get("kind", x["domain"]), "loss": x["loss"],
            "success_rate": x.get("success_rate"), "sample_count": x["sample_count"],
            "gradient_cosine": float(cos[i]), "gradient_signal": float(alignment[i]), "loss_need": float(loss_need[i]),
            "success_need": float(success_need[i]), "gain": float(gain[i]),
            "quality_pass_rate": float(x.get("quality_pass_rate", 1.0)),
            "action": (
                "inspect_conflict" if cos[i] < 0 else
                "increase" if recommended[i] > base[i] + 1e-12 else
                "decrease" if recommended[i] < base[i] - 1e-12 else "hold"
            ),
            "base_proportion": float(base[i]), "recommended_proportion": float(recommended[i]),
        })
    rows.sort(key=lambda x: (-x["recommended_proportion"], x["domain"]))
    def snapshot(step, proportions):
        return {"step": step, "proportions": {x["domain"]: float(p) for x, p in zip(clean, proportions)},
                "proxy_loss": float(np.dot(proportions, losses)),
                "proxy_success_rate": float(np.dot(proportions, [x.get("success_rate", 0) or 0 for x in clean])) if known_success else None,
                "gradient_alignment": float(np.dot(proportions, cos))}
    curve = [snapshot(0, base)]
    current = base.copy()
    for step in range(1, max(1, int(steps)) + 1):
        current = _normalise((1 - learning_rate) * current + learning_rate * recommended)
        curve.append(snapshot(step, current))
    return {"schema": SCHEMA, "status": "ok", "rejected": rejected,
            "base_proportions": {x["domain"]: float(p) for x, p in zip(clean, base)},
            "recommended_proportions": {x["domain"]: float(p) for x, p in zip(clean, recommended)},
            "ranked_domains": rows, "autoregressive_curve": curve,
            "curve": curve, "config": {"steps": steps, "learning_rate": learning_rate, "max_ratio": max_ratio, "success_target": target_success, "min_sample_count": minimum_samples, "min_quality_pass_rate": minimum_quality}}


def from_path(path, *, steps=DEFAULT_STEPS, **kwargs):
    return plan(json.loads(Path(path).read_text(encoding="utf8")), steps=steps, **kwargs)

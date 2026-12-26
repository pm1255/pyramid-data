"""Single-entry, four-layer platform workflow.

The public entry point is intentionally small. Every submitted batch must pass
the entry/orchestration layer, annotation/publication layer, conversion/QA
layer and domain annotation layer. The conversion/QA layer has a pre-annotation gate and a post-annotation
integrity gate because annotations can only run after a readable canonical unit
exists.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime
from pathlib import Path

from . import pipeline
from .storage import digest, save


PLATFORM_SCHEMA = "pyramid.platform.v1"
LAYER_ENTRY = "entry_orchestration"
LAYER_ANNOTATION = "annotation_publication"
LAYER_CONVERSION_QA = "conversion_quality"
LAYER_DOMAIN = "domain_annotation"


class PlatformRunError(RuntimeError):
    """Raised after a required layer could not complete."""

    def __init__(self, report):
        self.report = report
        super().__init__(report.get("error", "平台四层流程失败"))


def _token():
    now = datetime.now().astimezone()
    return now.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:8]


def _state(batch, *, annotation=None, verified=None):
    if annotation is not None and annotation.get("errors"):
        return "succeeded_with_quarantine"
    if batch.get("errors"):
        return "succeeded_with_quarantine"
    if batch.get("rows") and any(row.get("status") != "pass" for row in batch["rows"]):
        return "succeeded_with_quarantine"
    if annotation is not None and annotation.get("totals", {}).get("quarantine", 0):
        return "succeeded_with_quarantine"
    return "succeeded"


def _write(root, report):
    folder = root / "platform"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{report['run_id']}.json"
    save(path, report)
    save(root / "platform.json", report)
    return path


def run(
    jobs,
    output,
    qa_dir=None,
    *,
    config=None,
    only=None,
    limit=None,
    engines=None,
    progress=None,
):
    """Run the mandatory four-layer workflow.

    Layer 1 registers and orchestrates the batch. Layer 3 performs the
    conversion and source QA gate before annotation, then verifies the complete
    lineage after annotation. Layer 2 generates evidence-backed labels and
    Layer 4 records the domain-specific policy and modality status. A batch
    with quarantined records is successful with quarantine, while a skipped or
    failed layer raises ``PlatformRunError``.
    """

    from .annotation.config import Settings
    from .annotation.driver import annotate, verify

    root = Path(output).resolve()
    root.mkdir(parents=True, exist_ok=True)
    run_id = _token()
    cfg = config or Settings()
    report = {
        "schema": PLATFORM_SCHEMA,
        "run_id": run_id,
        "time": datetime.now().astimezone().isoformat(timespec="seconds"),
        "output": str(root),
        "ray": {"enabled": False, "backend": "local-threadpool"},
        "layers": {
            LAYER_ENTRY: {"status": "running", "name": "接入与编排"},
            LAYER_ANNOTATION: {"status": "pending", "name": "标注与发布"},
            LAYER_CONVERSION_QA: {
                "status": "pending",
                "name": "转换与质检",
                "phases": {"pre_annotation": "pending", "post_annotation": "pending"},
            },
            LAYER_DOMAIN: {"status": "pending", "name": "域标注与多模态监督"},
        },
    }

    try:
        jobs = list(jobs)
        if not jobs:
            raise ValueError("平台入口没有发现数据，流程未启动")
        report["layers"][LAYER_ENTRY].update(
            status="succeeded", inputs=[f"{kind}:{path}" for kind, path in jobs]
        )

        # Conversion and source QA are the first gate of the third product
        # layer. Keeping this phase explicit makes the UI show that every
        # annotation has a canonical, checked parent unit.
        batch = pipeline.run(jobs, root, qa_dir)
        report["conversion"] = {
            "token": batch["token"],
            "rows": len(batch["rows"]),
            "errors": batch["errors"],
            "audit": f"runs/{batch['token']}/audit.json",
        }
        report["layers"][LAYER_CONVERSION_QA]["phases"]["pre_annotation"] = _state(batch)
        if not batch["rows"]:
            raise ValueError("转换与源质检没有产出可标注片段")

        def annotation_progress(done, total, name):
            if progress:
                progress("annotation", done, total, name)

        annotation = annotate(
            root,
            cfg,
            "current",
            only=only,
            limit=limit,
            progress=annotation_progress,
            engines=engines,
        )
        report["annotation"] = {
            "token": annotation["token"],
            "rows": len(annotation["rows"]),
            "errors": annotation["errors"],
            "totals": annotation.get("totals", {}),
            "summary": f"annotations/runs/{annotation['token']}/summary.json",
        }
        report["layers"][LAYER_ANNOTATION]["status"] = (
            "succeeded_with_quarantine" if annotation["errors"] or annotation.get("totals", {}).get("quarantine") else "succeeded"
        )

        # The fourth layer is explicit in the report even though its routing is
        # performed while each annotation record is being built.
        from collections import Counter

        modes = Counter(row.get("annotation_mode") for row in annotation["rows"] if row.get("annotation_mode"))
        missing = Counter(field for row in annotation["rows"] for field in row.get("annotation_missing", []))
        domain_complete = len(modes) > 0 and len(annotation["rows"]) == sum(modes.values())
        report["domain_annotation"] = {
            "rows": len(annotation["rows"]),
            "modes": dict(modes),
            "missing_fields": dict(missing),
            "policies": {row["id"]: row.get("annotation_mode") for row in annotation["rows"]},
        }
        report["layers"][LAYER_DOMAIN]["status"] = (
            "succeeded" if domain_complete and not annotation["errors"] else "succeeded_with_quarantine"
        )

        # Final gate verifies source checksums, annotation checksums and the
        # immutable relationship between the two batches.
        verified = verify(root)
        report["verification"] = {"records": verified, "status": "passed"}
        report["layers"][LAYER_CONVERSION_QA]["phases"]["post_annotation"] = "succeeded"
        report["layers"][LAYER_CONVERSION_QA]["status"] = _state(
            batch, annotation=annotation, verified=verified
        )
        report["status"] = (
            "succeeded_with_quarantine"
            if any(layer["status"] == "succeeded_with_quarantine" for layer in report["layers"].values())
            else "succeeded"
        )
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {str(exc)[:500]}"
        for layer in report["layers"].values():
            if layer["status"] == "running":
                layer["status"] = "failed"
        _write(root, report)
        raise PlatformRunError(report) from exc

    report["code_sha256"] = {
        p.name: digest(p)
        for p in (Path(__file__), Path(__file__).with_name("pipeline.py"), Path(__file__).with_name("checks.py"))
    }
    report["config"] = cfg.public()
    report["artifact_root"] = str(root)
    report["manifest_sha256"] = digest(root / "runs" / report["conversion"]["token"] / "audit.json")
    _write(root, report)
    return report


def read(output):
    """Read the latest platform status without mutating any artifact."""

    path = Path(output).resolve() / "platform.json"
    if not path.is_file():
        return None
    return json.loads(path.read_bytes())

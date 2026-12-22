"""Check replay publication gates and media binding without a GPU or HTTP server."""

import hashlib
import json
import os
import re
import shutil
import subprocess
from urllib.parse import unquote

import pytest

from scripts import gpu_report as report


TOKEN = "20261222-112042-9a36c58"
SECRET = "REJECTED_PRIVATE_PROPOSAL"
INJECTION = '</script><script>alert("x")</script>'


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not isinstance(value, bytes):
        value = json.dumps(value, ensure_ascii=False).encode()
    path.write_bytes(value)
    return hashlib.sha256(value).hexdigest()


def batch(parent, *, isolated=False, rejected=False, export=True):
    root = parent / "workspace"
    base = root / "annotations/runs" / TOKEN
    eid = "umi/test/sample"
    row = dict(
        id=eid, path="units/" + eid, unit="runs/origin/units/" + eid,
        counts=dict(goals=1), source_status="review" if isolated else "pass",
        grade="E" if isolated else "A",
    )
    unit = root / row["unit"]
    folder = base / row["path"]
    external = parent / "evidence"
    native = "videos/observation.images.cam/chunk-000/file-000.mp4"
    other = "video/手部 视角.mp4"
    src = save(unit / "checksums.json", {native: save(unit / native, b"native")})
    qc = save(unit / "quality.json", dict(id=eid, status=row["source_status"]))
    evidence = dict(
        episode_id=eid, data_sha256="sample",
        cameras={"side": dict(file=other, sha256=save(external / other, b"side"))},
    )
    side = save(external / (eid + ".json"), evidence)
    artifacts = {"evidence.json": save(folder / "evidence.json", evidence)}
    task = dict(
        id="task", goal="抓取杯子", object="水杯", criterion="离桌",
        start=0, end=2, status="verified", publish=True, outcome="succeeded",
        proposal=SECRET, verification=SECRET, evidence_frames=[0, 2],
    )
    label = dict(
        status="verified", evidence_frames=[0, 2],
        description=dict(
            left="握持", right="未知", contact="visible", relation="手在杯子侧面",
            coordination="单手操作", effect="抬起杯子",
        ),
    )
    span = dict(
        id="m1", subtask_id="task", start=0, end=2, semantic=label,
        measurement=dict(valid=True, text="左手上移"), publish_measurement=True,
        publish_semantic=True,
    )
    if rejected:
        task.update(status="rejected", publish=False, issues=[SECRET])
        span.update(publish_semantic=False, rejection=SECRET)
    goal = dict(
        subtask_id="task", frame=2, publish=True,
        images={"cam": "goals/task/cam.jpg", "side": "goals/task/side.jpg"},
    )
    for name in goal["images"].values():
        artifacts[name] = save(folder / name, b"jpg")
    record = dict(
        source_status=row["source_status"], grade=row["grade"], episode_id=eid, task=INJECTION,
        kind="umi", frames=3, fps=30, cameras=["cam", "side"], source_checksums=src,
        quality_sha256=qc, sidecar_sha256=side, data_sha256="sample", inference=[SECRET],
        subtasks=[task], motions=[span], goals=[goal],
    )
    artifacts["record.json"] = save(folder / "record.json", record)
    row["checksums"] = save(folder / "checksums.json", artifacts)
    files = {}
    for name, value in (
        ("subtasks", task), ("motion_cot", span), ("measurements", span), ("goals", goal)
    ):
        item = dict(**value, episode_id=eid, path=row["path"], data_sha256="sample")
        files[name + ".jsonl"] = save(base / (name + ".jsonl"), item if export else b"")
    summary = dict(
        token=TOKEN, rows=[row, dict(counts=dict(goals=0))], files=files,
        time="2026-12-22T11:20:42", model="gen", judge="check", prompt_version="v1",
    )
    digest = save(base / "summary.json", summary)
    save(root / "annotations/current.json", dict(token=TOKEN, summary_sha256=digest))
    return root, unit / native, external / other, folder / goal["images"]["cam"]


def test_local_report_links_gates_and_escaping(tmp_path):
    root, native, other, goal = batch(tmp_path)
    marker = root / "annotations/current.json"
    before = marker.read_bytes()
    page = report.build(root)
    assert page == root / "gpu" / TOKEN / "index.html"
    html = page.read_text()
    assert INJECTION not in html and SECRET not in html
    assert "http://" not in html and "https://" not in html and "innerHTML" not in html
    data = json.loads(re.search(r'<script type="application/json" id="data">(.*?)</script>', html)[1])
    assert not data["preview"] and len(data["clips"]) == 1
    clip = data["clips"][0]
    assert clip["motions"][0]["action"]["effect"] == "抬起杯子"
    assert clip["motions"][0]["measure"] == "左手上移"
    assert clip["tasks"][0]["goal"] == "抓取杯子"
    for link, target in [
        (clip["videos"]["cam"], native), (clip["videos"]["side"], other),
        (clip["tasks"][0]["images"]["cam"], goal),
    ]:
        assert not os.path.isabs(link)
        assert (page.parent / unquote(link)).resolve() == target.resolve()
    assert list(page.parent.iterdir()) == [page]
    assert report.collect(root, TOKEN)["preview"]
    assert marker.read_bytes() == before
    with pytest.raises(ValueError, match="批次号"):
        report.build(root, "../../bad")


@pytest.mark.parametrize("case", ["isolated", "rejected", "not_exported"])
def test_never_embed_pending_or_isolated_labels(tmp_path, case):
    root, *_ = batch(
        tmp_path, isolated=case == "isolated", rejected=case == "rejected",
        export=case != "not_exported",
    )
    data = report.collect(root)
    body = json.dumps(data, ensure_ascii=False)
    assert not any(word in body for word in [SECRET, "抓取杯子", "握持", "抬起杯子", ".jpg"])
    m = data["clips"][0]["motions"][0]
    assert m.get("reason") and not m.get("action")
    assert bool(m.get("measure")) == (case == "rejected")


@pytest.mark.parametrize("file", ["native", "side", "image", "summary", "export"])
def test_tampered_source_or_export_cannot_build(tmp_path, file):
    root, native, side, image = batch(tmp_path)
    base = root / "annotations/runs" / TOKEN
    target = dict(native=native, side=side, image=image, summary=base / "summary.json",
                  export=base / "subtasks.jsonl")[file]
    target.write_bytes(b"changed")
    with pytest.raises(ValueError, match="摘要不符"):
        report.build(root)
    assert not (root / "gpu" / TOKEN).exists()


@pytest.mark.skipif(not shutil.which("node"), reason="JS syntax check requires local node")
def test_embedded_javascript_syntax():
    js = report.PAGE.split("<script>")[1].split("</script>")[0]
    subprocess.run(["node", "--check"], input=js, text=True, check=True)

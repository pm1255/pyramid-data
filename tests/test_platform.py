"""Mandatory four-layer platform workflow tests."""

import json
from pyramid.annotation.config import Settings
from pyramid.platform import run
from pyramid.storage import save
from scripts.demo_release import episode


def test_platform_runs_all_layers_and_writes_status(tmp_path):
    source = tmp_path / "input"
    source.mkdir()
    save(source / "sample.json", episode(0))
    output = tmp_path / "out"
    report = run([("umi", source)], output, config=Settings(mode="off"))

    assert report["status"] in ("succeeded", "succeeded_with_quarantine")
    assert set(report["layers"]) == {
        "entry_orchestration",
        "annotation_publication",
        "conversion_quality",
        "domain_annotation",
    }
    assert report["layers"]["entry_orchestration"]["status"] == "succeeded"
    assert report["layers"]["conversion_quality"]["phases"] == {
        "pre_annotation": "succeeded",
        "post_annotation": "succeeded",
    }
    assert report["layers"]["domain_annotation"]["status"] == "succeeded"
    assert report["domain_annotation"]["modes"]["umi_trajectory_annotation"] == 1
    assert report["verification"]["status"] == "passed"
    assert (output / "platform.json").is_file()
    saved = json.loads((output / "platform.json").read_bytes())
    assert saved["run_id"] == report["run_id"]
    assert (output / report["conversion"]["audit"]).is_file()


def test_platform_requires_an_input(tmp_path):
    from pyramid.platform import PlatformRunError

    try:
        run([], tmp_path, config=Settings(mode="off"))
    except PlatformRunError as exc:
        assert exc.report["status"] == "failed"
        assert "没有发现数据" in exc.report["error"]
    else:
        raise AssertionError("empty platform input must fail")

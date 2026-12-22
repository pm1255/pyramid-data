import json
from pathlib import Path

import pytest

from pyramid import merge, pipeline

SOURCE = Path(__file__).resolve().parents[1] / "sources"
pytestmark = pytest.mark.skipif(
    not (SOURCE / "hifi/sample.parquet").is_file(), reason="Optional native HiFi sample"
)


def test_verified_duplicates_and_paths(tmp_path, samples):
    jobs = [("hifi", SOURCE / "hifi")]
    pipeline.run(jobs, tmp_path / "hifi-part")
    pipeline.run(jobs + [("umi", samples.fast)], tmp_path)
    dest, stats = merge.merge(tmp_path)
    assert len(stats["duplicates"]) == 2
    assert stats["statuses"] == {"pass": 2, "review": 1}
    assert (dest / "index.html").exists()
    assert str(dest.relative_to(tmp_path)) in (tmp_path / "index.html").read_text()
    for line in (dest / "manifest.jsonl").read_text().splitlines():
        row = json.loads(line)
        assert (dest / row["data"]).exists() and (dest / row["quality"]).exists()
        if row["status"] == "pass":
            assert row["batch"].startswith("hifi-part/")
    audit = json.loads((dest / "audit.json").read_bytes())
    assert len(audit["rows"]) == 3
    assert all((dest / r["path"] / "quality.json").is_file() for r in audit["rows"])


def test_conflicting_matching_id_not_accepted(tmp_path):
    batch = pipeline.run([("hifi", SOURCE / "hifi")], tmp_path)
    a, b = batch["rows"]
    with pytest.raises(ValueError, match="时轴冲突"):
        merge.compare(tmp_path / a["path"], tmp_path / b["path"])

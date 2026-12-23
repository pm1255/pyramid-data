"""Generated fixtures for the public UMI catalog preparation command."""

import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import pytest

from pyramid import umi
from scripts import prepare_umi


def member(family, index, *, prefix="bundle/"):
    return f"{prefix}catalog_samples/hh_{family}/ab01234567/episode_{index:06d}/source.json"


def export(sample):
    row = json.loads(sample.read_bytes())
    row["unit"] = "/private/umi/" + row["unit"]
    info = row["info"]
    info["codebase_version"] = "v3.0"
    info["custom"]["gripper"] = {"unit": "m", "private": "omit-this"}
    info["custom"]["source"]["connection"] = "omit-this"
    info["custom"]["eef"]["local_note"] = "omit-this"
    row["data"]["camera_metadata"] = ["omit-this"]
    for key in row["data"]:
        info["features"].setdefault(key, {"shape": [1]})["private"] = "omit-this"
    return row


def archive(path, entries):
    with ZipFile(path, "w") as z:
        for name, item in entries:
            z.writestr(name, json.dumps(item))
    return path


def test_roundtrip_and_provenance(tmp_path, samples):
    entries = [
        (member("hy", 1), export(samples.hy)),
        (member("hifi", 0, prefix=""), export(samples.hi)),
        (member("fastumi", 2), export(samples.fast)),
        (member("fastumi", 3), export(samples.single)),
        ("../unrelated", "ignored"),
        (member("genrobot", 4), "ignored"),
    ]
    src = archive(tmp_path / "fixture.zip", entries)
    dest = tmp_path / "inputs" / "umi"
    result = prepare_umi.prepare(src, dest)
    assert result["archive_sha256"] == hashlib.sha256(src.read_bytes()).hexdigest()
    assert len(result["samples"]) == 4
    assert {e.dataset for e in umi.load(dest)} == {p.name for p in prepare_umi.PROFILES.values()}
    assert not (dest.parent / "unrelated").exists()
    for row in result["samples"]:
        file = dest / row["file"]
        raw = file.read_bytes()
        selected = json.loads(raw)
        source = dict(entries)[row["member"]]
        assert selected["data"][umi.STATE] == source["data"][umi.STATE]
        assert "camera_metadata" not in selected["data"]
        assert b"omit-this" not in raw and b"/private/" not in raw
        assert hashlib.sha256(raw).hexdigest() == row["sha256"]
        assert row["member_sha256"] == hashlib.sha256(json.dumps(source).encode()).hexdigest()
        assert row["upstream_license"] in {"CC-BY-4.0", "Apache-2.0"}
        assert row["url"].startswith(umi.HF)
    assert prepare_umi.prepare(src, dest, check=True) == result
    assert prepare_umi.prepare(src, tmp_path / "again") == result
    with pytest.raises(FileExistsError):
        prepare_umi.prepare(src, dest)
    changed = dest / result["samples"][0]["file"]
    changed.write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        prepare_umi.prepare(src, dest, check=True)
    assert changed.read_bytes() == b"changed"


@pytest.mark.parametrize(
    "problem",
    [
        "family",
        "already_aligned",
        "source",
        "episode",
        "unsafe",
        "private",
        "nonfinite",
        "bad_layout",
        "length",
        "synthetic",
        "duplicate",
        "duplicate_key",
    ],
)
def test_rejected_export_leaves_no_partial_outputs(samples, tmp_path, problem):
    row = export(samples.hy)
    path = member("hy", 1)
    extra = []
    if problem == "family":
        path = member("fastumi", 1)
    elif problem == "already_aligned":
        row["standardization"] = {}
    elif problem == "source":
        row["info"]["custom"]["source"]["dataset"] = "other"
    elif problem == "episode":
        path = member("hy", 3)
    elif problem == "unsafe":
        path = member("hy", 1, prefix="../")
    elif problem == "private":
        row["episode"]["tasks"] = ["open /home/example/file"]
    elif problem == "nonfinite":
        row["data"]["timestamp"][0] = float("inf")
    elif problem == "bad_layout":
        row["info"]["features"][umi.STATE]["names"][0] = "wrong"
    elif problem == "length":
        row["episode"]["length"] += 1
    elif problem == "synthetic":
        row["info"]["custom"]["source"]["synthetic"] = True
    elif problem == "duplicate":
        extra = [(member("hy", 1, prefix="second/"), row)]
    elif problem == "duplicate_key":
        extra = [(path.replace("ab01234567", "1111111111"), row)]
    entries = [(member("fastumi", 2), export(samples.fast)), (path, row), *extra]
    src = archive(tmp_path / "fixture.zip", entries)
    dest = tmp_path / "umi"
    with pytest.raises(ValueError):
        prepare_umi.prepare(src, dest)
    assert not dest.exists()


def test_empty_bounded_and_symlink(tmp_path, samples):
    dest = tmp_path / "umi"
    path = tmp_path / "fixture.zip"
    with pytest.raises(ValueError, match="No matching"):
        prepare_umi.prepare(archive(path, [("unrelated", {})]), dest)
    src = archive(path, [(member("hy", 1), export(samples.hy))])
    with pytest.raises(ValueError, match="size exceeds"):
        prepare_umi.prepare(src, dest, max_mib=0)
    dest.symlink_to(Path("elsewhere"))
    with pytest.raises(ValueError, match="symlink"):
        prepare_umi.prepare(src, dest)

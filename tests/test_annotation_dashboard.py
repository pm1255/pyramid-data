"""Offline dashboard hrefs, escaped data, and rendering large batches."""

from base64 import b64encode
from hashlib import sha256
import json
import re

import pytest

from pyramid.annotation.dashboard import write_detail, write_overview

ATTEMPT = '</script><img src=x onerror="alert(1)"><script>'
TOKEN = "20261222-012345-a12b345"
ID = "umi/HiFi-UMI-2K/native-0001"


def sample():
    return dict(
        episode_id=ID,
        grade="B",
        source_status="pass",
        task=ATTEMPT,
        frames=3,
        fps=10,
        cameras=["top"],
        counts=dict(motion=1, subtasks=0, semantic=0, measurements=1),
        goals=[dict(subtask_id="s1", images={"top": "goals/s1/top.jpg"}, frame=2)],
        subtasks=[
            dict(
                id="s1",
                goal=None,
                start=0,
                end=2,
                status="unavailable",
                outcome="unknown",
            )
        ],
        motions=[
            dict(
                id="m1",
                subtask_id="s1",
                start=0,
                end=2,
                start_s=0,
                end_s=0.2,
                measurement=dict(
                    valid=True,
                    hands={},
                    text=ATTEMPT,
                    reference_frame="episode_right_anchor",
                ),
                semantic=None,
                publish_measurement=True,
                publish_semantic=False,
            )
        ],
        events=[dict(frame=1, reason=ATTEMPT, score=0.7, source="motion")],
        tracking={
            "top": dict(
                backend="opencv",
                tracks=[
                    dict(
                        label=ATTEMPT,
                        id="obj_001",
                        coverage=1 / 3,
                        observations=[
                            dict(frame=1, mask="masks/obj_001/000001.png", area=4)
                        ],
                    )
                ],
            )
        },
        contacts=[dict(evidence="sensor", frame=1, side="left", object_id=ATTEMPT)],
        issues=[ATTEMPT],
    )


def read_page(folder):
    page = (folder / "index.html").read_text(encoding="utf-8")
    assert ATTEMPT not in page
    assert "&lt;/script&gt;" in page
    assert "innerHTML" not in page
    assert "fetch(" not in page
    match = re.search(r"<script>(.*?)</script>", page, re.S)
    assert match
    script_hash = b64encode(sha256(match[1].encode()).digest()).decode()
    assert f"script-src 'sha256-{script_hash}'" in page
    return page


def test_detail_has_local_evidence_and_inert_payload(tmp_path):
    write_detail(tmp_path, sample())
    html = read_page(tmp_path)
    assert 'href="../../../../index.html"' in html
    assert 'src="goals/s1/top.jpg"' in html
    assert "传感器接触" in html
    data = json.loads(
        re.search(
            r'<script type="application/json" id="data">(.*?)</script>', html, re.S
        )[1]
    )
    assert data["masks"] == [[[1, "objects/top/masks/obj_001/000001.png", 4]]]
    assert data["events"][0]["reason"] == ATTEMPT
    assert data["motions"][0]["measurement"]["text"] == ATTEMPT


@pytest.mark.parametrize("latest", [False, True])
def test_large_overview_links_and_additional_exports(tmp_path, latest):
    r = sample()
    rows = [
        dict(
            id=ID + str(i),
            path="units/" + ID + str(i),
            kind="umi",
            grade="B",
            task=ATTEMPT,
            source_status="pass",
            counts=r["counts"],
        )
        for i in range(1141)
    ]
    summary = dict(
        token=TOKEN,
        rows=rows,
        totals={"contacts": 2},
        files={"contacts.jsonl": "abc", "extra.jsonl": "xyz"},
        errors=[dict(id="robot/sim/failure", error=ATTEMPT)],
    )
    write_overview(tmp_path, summary, latest)
    html = read_page(tmp_path)
    prefix = f"runs/{TOKEN}/" if latest else ""
    for path in (
        "contacts.jsonl",
        "extra.jsonl",
        "summary.json",
        "units/" + ID + "1140/index.html",
    ):
        assert f'href="{prefix}{path}"' in html
    assert '<template id="records">' in html and html.count('data-grade="B"') == 1141
    assert 'id="query"' in html and 'id="kind"' in html and 'id="dataset"' in html


@pytest.mark.parametrize(
    "location",
    [
        "../bad.png",
        "/tmp/image.jpg",
        "javascript:bad",
        "https://example.com/img",
        "%2e%2e/bad",
        "bad\\name.jpg",
    ],
)
def test_unsafe_local_image_path_is_rejected(tmp_path, location):
    record = sample()
    record["goals"][0]["images"]["top"] = location
    with pytest.raises(ValueError, match="路径"):
        write_detail(tmp_path, record)

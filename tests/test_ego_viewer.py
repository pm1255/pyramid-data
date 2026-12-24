"""The public player must match the release at every source frame."""

from html.parser import HTMLParser
from pathlib import Path
import shutil
import subprocess
from urllib.parse import urlsplit

import pytest


DOCS = Path(__file__).resolve().parents[1] / "docs"


class Assets(HTMLParser):
    def __init__(self):
        super().__init__()
        self.local = set()

    def handle_starttag(self, tag, attrs):
        for key, value in attrs:
            if key in ("href", "src", "poster") and value:
                url = urlsplit(value)
                if url.path and not url.scheme and not url.netloc:
                    self.local.add(url.path)


def test_public_episode_links():
    for page in ("index.html", "method.html", "explorer.html", "ego.html"):
        links = Assets()
        links.feed((DOCS / page).read_text(encoding="utf-8"))
        if page != "ego.html":
            assert "ego.html" in links.local
            continue
        assert {
            "media/ego-905/package.zip",
            "media/ego-905/record.json",
            "media/ego-905/ontology.json",
            "media/ego-905/publication.json",
            "media/ego-905-review.mp4",
            "media/samples/ego.mp4",
        } <= links.local
        assert not [p for p in links.local if not (DOCS / p).is_file()]


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js needed for the browser model")
def test_browser_timeline_joins_every_log_and_mask_once():
    script = """
    const assert = require('node:assert/strict');
    global.window = global;
    require('./media/ego-905/data.js');
    require('./ego-model.js');
    const {record, ontology} = window.EGO905;
    const {tasks, windows, maskAt, at} = egoTimeline(record, ontology);
    assert.equal(tasks.length, 3);
    assert.equal(windows.length, 20);
    assert.deepEqual(tasks.filter(s => s.publish).map(s => s.id), ['s0002']);
    assert.deepEqual(windows.filter(m => m.publish_semantic).map(m => m.id),
                     ['m00009', 'm00010']);
    assert.equal(tasks.filter(s => s.canonical.release).length, 0);
    assert.equal(windows.filter(m => m.canonical.release).length, 0);
    assert.equal(windows.find(m => m.id === 'm00012').canonical.surface_form_zh, '关闭柜门');
    const calls = [...tasks, ...windows].flatMap(s => s.calls);
    assert.equal(calls.length, 81);
    assert.equal(new Set(calls).size, 81);
    assert.ok(record.inference.every(c => calls.includes(c)));
    assert.equal(windows.filter(m => m.retries === 1).length, 8);
    const verified = windows.filter(m =>
      m.calls.filter(c => c.stage === 'verify').at(-1).result.actions_supported[0]);
    assert.equal(verified.length, 15);
    assert.equal(verified.filter(m => !m.task.publish).length, 11);
    for (let frame = 0; frame < 353; frame++) {
      const m = at(frame);
      assert.ok(m.task.start <= m.start && m.end <= m.task.end);
      assert.ok(m.start <= frame && (frame < m.end || frame === 352));
      assert.equal(maskAt.has(frame), frame < 82);
      if (frame < 82) assert.equal(maskAt.get(frame).frame, frame);
    }
    assert.deepEqual([0,121,133,152,174,236,352].map(n => at(n).i+1),
                     [1,8,9,10,11,14,20]);
    assert.equal(at(-1), undefined);
    assert.equal(at(353), undefined);
    """
    subprocess.run(["node", "-e", script], cwd=DOCS, check=True)

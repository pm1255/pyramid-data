"""Keep the static analysis page usable without a running API."""

import json
from pathlib import Path
import re
import shutil
import subprocess

import pytest

from pyramid import analysis

FRONT = Path(__file__).parents[1] / "frontend"


def test_snapshot_escapes_untrusted_tasks():
    data = {"task": "</script><script>alert(1)</script>💡"}
    html = analysis.page(data)
    content = re.search(r'id="snapshot">(.*?)</script>', html).group(1)
    assert "<" not in content
    assert json.loads(content) == data
    assert "function runTrial(" in html
    assert "function localTrial(" in html
    assert "/*__" not in html


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js required")
def test_sampling_sliders_keep_probabilities_feasible():
    script = (FRONT / "analysis.js").read_text()
    code = script[
        script.index("function mixtureWeights(") : script.index("function payload(")
    ]
    subprocess.run(
        [
            "node",
            "-e",
            code
            + """
const assert = require('node:assert/strict');
const add=(xs,fn)=>xs.reduce((s,x,i)=>s+fn(x,i),0);
const samples=[.1,.2,.3,.4].map((baseline,i)=>({
  skill:i<2?'A':'B', cluster:i===0?1:2, dataset:i<2?'d0':'d1',
  score:{probabilities:{baseline}}
}));
const calc=m=>mixtureWeights(samples,'baseline',new Map(m));
assert.deepEqual(calc([]),[.1,.2,.3,.4]);
const p=calc([['skill|A',3],['dataset|d0',3],['cluster|1',3]]);
assert(Math.abs(p[0]-.3)<1e-12);
assert(Math.abs(p.reduce((a,b)=>a+b)-1)<1e-12);
assert(p.every((v,i)=>v>=0&&v<=3*samples[i].score.probabilities.baseline+1e-12));
assert.equal(calc([['skill|B',0]]),null);
assert.equal(calc([['skill|A',0],['skill|B',0]]),null);
assert.deepEqual(calc([['skill|A',0]]).slice(0,2),[0,0]);
""",
        ],
        check=True,
    )

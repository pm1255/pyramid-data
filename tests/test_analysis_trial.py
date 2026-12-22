"""Browser trial parity against the real Python trajectory proxy, without a DOM."""

import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from pyramid import analysis_proxy as proxy


NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(
    not NODE, reason="Node.js is required to check browser math"
)
SCRIPT = Path(__file__).resolve().parents[1] / "frontend" / "analysis_trial.js"


def browser(payload, js):
    driver = """const assert=require('node:assert/strict');
    const {data, probabilities}=JSON.parse(require('node:fs').readFileSync(0,'utf8'));
    """
    process = subprocess.run(
        [NODE, "-e", SCRIPT.read_text() + "\n" + driver + js],
        text=True,
        input=json.dumps(payload, allow_nan=False),
        capture_output=True,
        timeout=30,
        check=False,
    )
    assert not process.returncode, process.stderr
    return json.loads(process.stdout) if process.stdout else None


def experiment():
    rng = np.random.default_rng(4051)
    rows, windows = [], {}
    for i in range(21):
        key = f"片段/{i}"
        rows.append(
            dict(
                id=key,
                source_id=f"S-{i}",
                dataset=f"U-{i % 2}",
                skill=f"动作-{i % 3}",
                cluster=f"C{i % 5}",
                fps=25,
            )
        )
        seq = []
        for j in range(3 + i % 6):
            hands = {
                side: dict(valid=True, delta_xyz_m=rng.normal(size=3).tolist())
                for side in ("left", "right")
            }
            seq.append(
                dict(
                    episode_id=key,
                    start=10 * j,
                    end=10 * j + 10,
                    measurement=dict(
                        valid=True, reference_frame="episode_right_anchor", hands=hands
                    ),
                )
            )
        windows[key] = seq
    return rows, windows


def test_full_browser_trial_reproduces_adam_and_every_candidate_curve():
    rows, windows = experiment()
    seed = 193
    data = proxy.browser_inputs(list(reversed(rows)), windows, seed=seed)
    # An intentional zero tests skipped CDF entries. Custom editing must
    # preserve the experimental budget and never reuse previous Adam moments.
    p = np.asarray(data["counts"], dtype=float)
    p[0] = 0
    weights = dict(zip(data["train_ids"], p / p.sum(), strict=True))
    ref = proxy.evaluate(rows, windows, seed=seed, custom=weights)
    all_probs = {
        recipe["id"]: {
            i: ref["samples"][i]["probabilities"][recipe["id"]]
            for i in reversed(data["train_ids"])
        }
        for recipe in ref["recipes"]
    }
    assert set(all_probs) == {"baseline", "coverage", "gradient", "combined", "custom"}
    actual = browser(
        dict(data=data, probabilities=all_probs),
        """
      const snapshot = JSON.stringify(data);
      const result = {};
      for (const [name, p] of Object.entries(probabilities)) {
          result[name] = runTrial(data, p);
      }
      assert.deepEqual(runTrial(data,probabilities.baseline),result.baseline);
      assert.equal(JSON.stringify(data),snapshot);
      process.stdout.write(JSON.stringify(result));
    """,
    )
    for recipe in ref["recipes"]:
        trial = actual[recipe["id"]]
        assert set(trial) == {"curve", "validation_loss"}
        assert trial["validation_loss"] == trial["curve"][-1]
        np.testing.assert_allclose(
            trial["curve"], recipe["curve"], rtol=1e-10, atol=1e-10
        )


def test_cdf_exact_boundaries_skip_zero_mass_and_record_final_short_step(monkeypatch):
    monkeypatch.setattr(proxy, "_STEPS", 3)
    monkeypatch.setattr(proxy, "_BATCH", 4)
    monkeypatch.setattr(proxy, "_CHECKPOINT", 2)
    rng = np.random.default_rng(2)
    x, y = rng.normal(size=(4, 7)), rng.normal(size=(4, 6))
    theta = proxy._init(rng)
    vx, vy = rng.normal(size=(7, 7)), rng.normal(size=(7, 6))
    uniforms = np.tile(np.array([0.0, 0.25, 0.5, 0.75]), (3, 1))
    data = proxy._pack_browser(
        [{"id": k} for k in ("a", "b", "c")],
        np.array([1, 1, 2]),
        x,
        y,
        (vx, vy),
        theta,
        uniforms,
    )
    actual = browser(
        dict(data=data, probabilities={"a": 0.0, "b": 0.5, "c": 0.5}),
        "process.stdout.write(JSON.stringify(runTrial(data,probabilities)))",
    )
    _, curve = proxy._train(x, y, theta, np.tile([1, 1, 2, 3], (3, 1)), (vx, vy))
    np.testing.assert_allclose(actual["curve"], curve, atol=1e-11, rtol=1e-11)
    assert len(actual["curve"]) == 3


def test_browser_rejects_outdated_probabilities_and_damaged_tensors():
    rows, windows = experiment()
    data = proxy.browser_inputs(rows, windows)
    counts = np.array(data["counts"])
    probs = dict(zip(data["train_ids"], counts / counts.sum(), strict=True))
    browser(
        dict(data=data, probabilities=probs),
        """
      const ids = data.train_ids;
      const k = ids[0];
      const bad = (d={}, p=probabilities) => assert.throws(()=>runTrial({...data,...d},p));
      const renamed = {...probabilities,other:probabilities[k]};
      delete renamed[k];
      bad({}, renamed);
      bad({}, Object.fromEntries(ids.map((id,i)=>[id,i===0?1:0])));
      for (const value of [-.5,1.01,NaN,Infinity,null,true,'0.1',0]) {
        bad({}, {...probabilities,[k]:value});
      }
      bad({train_ids:ids.map((id,i)=>i===1?ids[0]:id)});
      bad({counts:[0,...data.counts.slice(1)]});
      bad({steps:0});
      bad({interval:.2});
      bad({x:data.y});
      bad({vy:''});
      bad({last:data.first});
      bad({uniforms:data.uniforms.slice(8)});
      const fake=Buffer.from(data.uniforms,'base64');
      fake.writeDoubleLE(1);
      bad({uniforms:fake.toString('base64')});
      fake.writeDoubleLE(NaN);
      bad({uniforms:fake.toString('base64')});
    """,
    )

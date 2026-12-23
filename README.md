<h1 align="center"><img src="docs/mark.svg" width="40" alt=""> Pyramid</h1>
<p align="center"><strong>An open toolkit for embodied data curation</strong></p>
<p align="center">
  <a href="https://pm1255.github.io/pyramid-data/">Project Page</a> ·
  <a href="guides/quickstart.md">Quickstart</a> ·
  <a href="guides/method.md">Method</a> ·
  <a href="guides/data-sources.md">Data sources</a> ·
  <a href="docs/recipes.csv">Results CSV</a> ·
  <a href="README.zh-CN.md">简体中文</a>
</p>

A gripper closes. Did it pick up the cup? The trajectory tells us how far the fingers moved. A camera might show the cup lifting. A tactile sensor can establish contact. Training across these sources requires knowing which claims each recording supports.

**Pyramid** converts heterogeneous recordings into traceable episodes, checks the saved files, verifies annotations field by field and tests how sampling changes a motion predictor. You can follow a training weight back to its motion windows, source recording and quality report.

## Measured examples

[Datasets](https://pm1255.github.io/pyramid-data/?lang=en#datasets) · [Quality charts](https://pm1255.github.io/pyramid-data/?lang=en#quality) · [Annotation timeline](https://pm1255.github.io/pyramid-data/?lang=en#annotation) · [Eight label dimensions](https://pm1255.github.io/pyramid-data/?lang=en#tags) · [Embodiment transfer](https://pm1255.github.io/pyramid-data/?lang=en#embodiment) · [Sampling by episode](https://pm1255.github.io/pyramid-data/?lang=en#trace)

| Type | Dataset | Episodes | Passed | Review | What we checked |
|---|---|---:|---:|---:|---|
| UMI | HiFi-UMI-2K | 1,127 | 1,127 | 0 | Recovery of the two hand poses |
| UMI | Hy-Embodied-0.5-VLA-Data | 3 | 3 | 0 | Tool axes and shared origin |
| UMI | FastUMI-100K | 6 | 0 | 6 | Missing calibration evidence |
| First-person | EgoTouch | 2 | 2 | 0 | Decoding and camera timing |
| Simulation | ALOHA Sim Transfer Cube | 1 | 0 | 1 | Gripper out of range in 178 of 400 frames |
| Robot | real_so101_record_v1 | 2 | 0 | 2 | Unconfirmed joint units |
| **Total** | **486,731 frames** | **1,141** | **1,132** | **9** | **0 failures** |

Counts cover the deduplicated study sample. Each source has an [interactive diagnostic](https://pm1255.github.io/pyramid-data/?lang=en#quality) and a [source credit](guides/data-sources.md).

### Taking a food container out of a microwave

1. **Convert and check.** Both hands in HiFi recording A share the right-hand frame at sample zero. Over 453 frames, the largest position error after recovering the original coordinates was 0.037 µm.
2. **Annotate.** One of five candidate subtasks passed verification. The container leaves the microwave during F184–275. At F184–200, the right hand moves a net 2.08 cm as the gripper closes. The motion model refers to a space under a table, a discrepancy highlighted on the timeline.
3. **Label.** The episode’s most frequent direction is +X. That short window points along −Z. Keeping both time scales helps find different motions within one skill. Gripper closure alone cannot confirm contact or a successful grasp.
4. **Sample and evaluate.** A and B share a skill and cluster C08. Their gradient cosines are 0.340 and 0.561, giving individual window pairs 0.869× and 1.145× the uniform probability under the combined recipe. [Held-out error](https://pm1255.github.io/pyramid-data/?lang=en#results) did not improve.

### From a head camera to two simulated Panda arms

[![Frame zero of the comparison video. Camera footage on the left and simulated arms on the right. Click to play.](docs/media/humanola-004-frame0.jpg)](https://pm1255.github.io/pyramid-data/?lang=en&v=ego-video#embodiment)

[Play synchronized video](https://pm1255.github.io/pyramid-data/?lang=en&v=ego-video#embodiment) · [Open MP4](https://pm1255.github.io/pyramid-data/media/humanola-004-comparison.mp4) · [RGB pipeline](scripts/run_rgb_robot.py) · [Retargeting](pyramid/e2r_motion.py) · [Rendering](scripts/e2r_rgb_render.py) · [Verify the clip](scripts/verify_replay.py)

On the left, a head camera records a person slicing carrots in [Humanola](https://huggingface.co/datasets/humanola-inc/egocentric-sample) episode 004. On the right, we estimate the hand movements from those RGB frames, fill the background, solve inverse kinematics and render two Panda arms. Click the first frame above to step through the result or enlarge either view.

We resized frames 0–249 from the left camera and encoded them alongside the simulation for 8.33 seconds. The source is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See the [processing record and credits](guides/data-sources.md#humanola-replay). Peak simulated tool tracking error was 14.54 mm. Tool contact and task success are unverified. The experiment used no physical robot and has zero training weight.

## Try it on a CPU

Use Python 3.12 on Linux or macOS. After dependency installation the demo runs offline.

```sh
git clone https://github.com/pm1255/pyramid-data.git
cd pyramid-data
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m scripts.demo_release
python -m scripts.verify_tags demo-output
```

Open `demo-output/analysis/index.html`. In **数据配比** (sampling), adjust a skill weight and click **浏览器试训** (train in browser) to compare validation curves. The report interface is in Chinese.

The [demo](guides/quickstart.md) generates 13 synthetic bimanual trajectories. A deliberately injected jump sends one to review. With visual inference disabled, the other 12 contribute motion measurements. Inspect the conversion and QA in `demo-output/index.html` and the annotations in `demo-output/annotations/index.html`. Use `--output demo-output-2` for a fresh run.

## From recordings to sampling decisions

[Explore the pipeline](https://pm1255.github.io/pyramid-data/?lang=en#pipeline) · [Browse all eight tag dimensions](https://pm1255.github.io/pyramid-data/?lang=en#tags)

```mermaid
flowchart TD
    A[Robot · simulation · UMI · first-person video] --> B[Convert, align and read back]
    A -. Optional video replay .-> R[Ego2Robot · isolated from training]
    B --> C{Source checks}
    C -->|Review or fail| D[Diagnostics]
    C -->|Pass| E[Segment time-aligned events]
    E --> F[Measure motion and gripper changes]
    E --> G[Verify subtasks and nested Motion CoT]
    F --> I[Check each field and export supported labels]
    G --> I
    B -->|All instructions| J[Four text and four motion dimensions]
    I -->|Accepted measurements| J
    I -->|Eligible UMI pairs| K[Split by source identity]
    K --> L[Fit trajectory clusters and compute gradients]
    J -->|Primary skill| M[Compare four sampling recipes]
    L --> M
    M --> N[Select on validation and report held-out error]
    N -. Inspect coverage gaps .-> O[Plan the next collection or experiment]
```

**Conversion and QA.** Each episode has a LeRobot v3-style directory with Parquet tables, timing, metadata, checksums and available video. [Checks](pyramid/checks.py) cover timing and integrity across sources. Video checks include decoding and synchronization. Robot and simulation checks include joint units, command freezes and gripper limits. Supported bimanual UMI poses share a [reversible frame](pyramid/frames.py) anchored at the first valid right-hand pose. Uncertain axes trigger review.

**Automatic annotation.** The [driver](pyramid/annotation/driver.py) uses motion, gripper and visual events to place boundaries without manual frame labeling. A visual model proposes a subtask goal, object, completion criterion and outcome. A separate request verifies the proposal. Within supported subtasks, **Motion CoT** describes each hand's action, coordination and intended change. The verifier checks timing, visible evidence and consistency with measured motion. Numeric measurements remain usable without video. Contact labels require sensor or simulator evidence.

**Discrete labels.** [The tagger](pyramid/analysis_tags.py) extracts **skill, object, explicit scene and environmental context** from instructions. Published motion windows supply **motion type, hand activity, dominant direction and gripper change**. A microwave suggests cooking equipment, but the room stays unknown unless the text names it. Verified subtasks and Motion CoT keep their evidence frames separately.

**Sampling.** A small [proxy network](pyramid/analysis_proxy.py) predicts both hands' next displacement. At a common warm-up checkpoint, Pyramid computes each training episode's loss gradient and its cosine with the validation gradient. Negative cosines flag local disagreement for inspection. Of the eight labels, only the primary skill directly affects the built-in coverage weight. The combined recipe also uses trajectory-cluster frequency and gradient alignment. Each adjacent window pair receives at most three times its uniform probability.

## What we observed

The exploratory study used [six sources](guides/data-sources.md). This release includes aggregate results, the synthetic demo and the separate Humanola comparison clip. Recordings from the six study datasets and model weights remain separate.

- Of **1,141 episodes** across 486,731 frames, **1,132** passed source QA and 1,131 had at least one accepted annotation field.
- The pipeline measured **26,271 motion windows**. Eight episodes had video evidence. Two passed semantic verification, yielding two subtasks and three Motion CoT records. These counts measure coverage. Semantic accuracy remains unevaluated.
- Instructions matched 20 skill and 47 object categories. The 1,130 eligible UMI trajectories formed 12 clusters. Of 904 training episodes, 22 had negative gradient cosine.

| Sampling recipe | Validation MSE ↓ | Test MSE ↓ |
| --- | ---: | ---: |
| Uniform window pairs | 35.1548 | **35.4241** |
| Coverage | 35.0126 | — |
| Gradient alignment | 34.9523 | — |
| Combined | **34.8895** | 35.4429 |

Errors are per-axis displacement MSE in cm² at seed 42. Each recipe received 200 updates after warm-up. Only the uniform baseline and validation winner were evaluated on the test split.

**The combined recipe won four of five validation runs, but its test error was slightly higher.** Validation influenced weighting and selection. Both holdouts contained only HiFi trajectories. The experiment does not establish gains in robot success or cross-device transfer. See the [method and limitations](guides/method.md) and [full curves](docs/recipes.csv).

## Citation and license

Cite the toolkit using [CITATION.cff](CITATION.cff) and include the commit you used. Please credit the [upstream projects and datasets](guides/data-sources.md) separately.

Pyramid's original code and documentation use the [MIT License](LICENSE). External data, models and assets retain their own terms.

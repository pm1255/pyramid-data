<h1 align="center"><img src="docs/mark.svg" width="40" alt=""> Pyramid</h1>
<p align="center"><strong>An open toolkit for embodied data curation</strong></p>
<p align="center">
  <a href="https://pm1255.github.io/pyramid-data/">Project Page</a> ·
  <a href="https://pm1255.github.io/pyramid-data/method.html?lang=en">Technical article</a> ·
  <a href="https://pm1255.github.io/pyramid-data/explorer.html?lang=en">Explorer</a> ·
  <a href="guides/user-guide.md">User guide</a> ·
  <a href="guides/reference/README.md">Linux manual (中文)</a> ·
  <a href="guides/quickstart.md">Quickstart</a> ·
  <a href="guides/method.md">Method</a> ·
  <a href="guides/data-sources.md">Data sources</a> ·
  <a href="docs/recipes.csv">Results CSV</a> ·
  <a href="README.zh-CN.md">简体中文</a>
</p>

A gripper closes. Did it pick up the cup? The trajectory tells us how far the fingers moved. A camera might show the cup lifting. A tactile sensor can establish contact. Training across these sources requires knowing which claims each recording supports.

**Pyramid** converts heterogeneous recordings into traceable episodes, checks the saved files, verifies annotations field by field and tests how sampling changes a motion predictor. You can follow a training weight back to its motion windows, source recording and quality report.

If you are bringing your own data, start with the [user guide](guides/user-guide.md). It lists the exact input paths, parameters, processing layers, output contract and publication rules. Depth, boxes, SAM masks, skeletons and tactile signals are explicit modalities. The platform keeps them missing when the source does not provide evidence.

The [platform diagram and module index](https://pm1255.github.io/pyramid-data/?lang=en#pipeline) trace data through four local workspaces. Data and QA, automatic annotation and sampling share an episode index. Ego2Robot generates and checks simulated replays separately. The public site displays measured results. Use the [Linux service](guides/quickstart.md) to process your own data.

The runtime has four mandatory layers. Intake and orchestration register the batch. Conversion and source QA establish the canonical parent. Semantic annotation publishes evidence-gated fields. Domain annotation then routes robot, UMI, simulation and Ego episodes to their modality-specific policies. Every batch writes `platform.json` with four layer states. Sampling and Remix remain an independent experiment workflow.

## Release and reproducibility

- [Eleven format checks](guides/format-checks.md) run by default with no separate QA installation. The 1,139 historical motion records all passed both format inspectors. [Fault-injection tests](tests/test_contract.py) cover malformed inputs separately.
- [UMI catalog import](guides/umi-preparation.md), [RGB depth and arm diagnostics](guides/experiments.md) and the [four-GPU annotation workflow](guides/reference/gpu-annotation.md) include source code and setup instructions.
- The original code is MIT licensed. Supply model weights, upstream packages and full data separately. Recreating the 12 intermediate UMI examples requires their source archive. Native HiFi data and the generated demo work independently of that archive.

## Measured examples

[Datasets](https://pm1255.github.io/pyramid-data/explorer.html?lang=en#datasets) · [Quality charts](https://pm1255.github.io/pyramid-data/explorer.html?lang=en#quality) · [Annotation timeline](https://pm1255.github.io/pyramid-data/explorer.html?lang=en#annotation) · [Eight label dimensions](https://pm1255.github.io/pyramid-data/explorer.html?lang=en#tags) · [Embodiment transfer](https://pm1255.github.io/pyramid-data/?lang=en#embodiment) · [Sampling by episode](https://pm1255.github.io/pyramid-data/explorer.html?lang=en#trace)

| Type | Dataset | Episodes | Passed | Review | What we checked |
|---|---|---:|---:|---:|---|
| UMI | HiFi-UMI-2K | 1,127 | 1,127 | 0 | Recovery of the two hand poses |
| UMI | Hy-Embodied-0.5-VLA-Data | 3 | 3 | 0 | Tool axes and shared origin |
| UMI | FastUMI-100K | 6 | 0 | 6 | Missing calibration evidence |
| First-person | EgoTouch | 2 | 2 | 0 | Decoding and camera timing |
| Simulation | ALOHA Sim Transfer Cube | 1 | 0 | 1 | Gripper out of range in 178 of 400 frames |
| Robot | real_so101_record_v1 | 2 | 0 | 2 | Unconfirmed joint units |
| **Total** | **486,731 frames** | **1,141** | **1,132** | **9** | **0 failures** |

Counts cover the deduplicated study sample. Each source has an [interactive diagnostic](https://pm1255.github.io/pyramid-data/explorer.html?lang=en#quality) and a [source credit](guides/data-sources.md).

### What did the camera see inside the cabinet?

[![EgoTouch 905 at frame 144. Select to replay all 353 frames with their annotations.](docs/media/ego-905-review.jpg)](https://pm1255.github.io/pyramid-data/ego.html?lang=en)

[Inspect all 20 motion windows](https://pm1255.github.io/pyramid-data/ego.html?lang=en) · [Annotated film](https://pm1255.github.io/pyramid-data/media/ego-905-review.mp4) · [Video and all labels](https://pm1255.github.io/pyramid-data/media/ego-905/package.zip) · [Field exports](docs/media/ego-905/publication.json) · [Rebuild on Linux](guides/ego-review.md)

The instruction asks the wearer to put items in a cabinet. The canonical ontology separates three candidate actions: open the cabinet door, move miscellaneous items into the cabinet, and place the items in the cabinet. RGB supports only a local door-closing observation. Object identity, displacement and final placement remain ungrounded, so the canonical release flag is false. Two Motion CoT windows (F133–152 and F152–174) are retained as visual candidates and describe the left hand reaching in while the right stays still. The [full record](docs/media/ego-905/record.json) and [ontology export](docs/media/ego-905/ontology.json) include rejected proposals, evidence frames and retries. All 82 masks remain candidates. Contact is a visual judgment with no sensor evidence in this run.

### Taking a food container out of a microwave

1. **Convert and check.** Both hands in HiFi recording A share the right-hand frame at sample zero. Over 453 frames, the largest position error after recovering the original coordinates was 0.037 µm.
2. **Annotate.** One of five candidate subtasks passed verification. The container leaves the microwave during F184–275. At F184–200, the right hand moves a net 2.08 cm as the gripper closes. The motion model refers to a space under a table, a discrepancy highlighted on the timeline.
3. **Label.** The episode’s most frequent direction is +X. That short window points along −Z. Keeping both time scales helps find different motions within one skill. Gripper closure alone cannot confirm contact or a successful grasp.
4. **Sample and evaluate.** A and B share a skill and cluster C08. Their gradient cosines are 0.340 and 0.561, giving individual window pairs 0.869× and 1.145× the uniform probability under the combined recipe. [Held-out error](https://pm1255.github.io/pyramid-data/explorer.html?lang=en#results) did not improve.

### Three pairs of arms from one head camera

[![Clockwise from top left, camera footage, Panda, KUKA iiwa 14 and UR5e. Click for synchronized playback.](docs/media/humanola-004-arms.jpg)](https://pm1255.github.io/pyramid-data/?lang=en#embodiment)

[Compare tracking errors](https://pm1255.github.io/pyramid-data/?lang=en#embodiment) · [Four-view MP4](docs/media/humanola-004-arms.mp4) · [RGB pipeline](scripts/run_rgb_robot.py) · [IK and rendering](scripts/e2r_rgb_render.py) · [Reproduction guide](guides/arm-study.md)

The upper left shows scaled, transcoded frames 0–249 of the left camera in [Humanola, Inc. episode 004](https://huggingface.co/datasets/humanola-inc/egocentric-sample), under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We estimated hand targets from this RGB clip, masked the hands, filled the background and composited each MuJoCo pair onto the same scene. All views span 8.33 seconds.

At F91, a limit on the iiwa joint step left a 24.86 mm residual. We measure simulated tool position against inferred targets. Physical execution, knife contact and cutting success remain unverified. This separate experiment carries zero training weight.

### Inspect source recordings and sampling weights

[Eight dataset clips](https://pm1255.github.io/pyramid-data/?lang=en#cases) link to specific source frames. Compare [four source checks and annotations](docs/media/samples/README.md) with [four rejected annotation cases](docs/media/cases/README.md). The SO-101 camera was linked after the joint check. Three HiFi clips retain measured motion after semantic rejection. EgoTouch 1096 has no motion measurements to retain.

[Three more RGB-to-Panda replays](https://pm1255.github.io/pyramid-data/?lang=en#transfers) cover a shirt, a cereal box and a sink. For the sink, only 70 of 120 states passed. Inspect the [source frames, tracking residuals and intermediate collisions](docs/media/transfer/README.md).

The [trajectory plot](https://pm1255.github.io/pyramid-data/?lang=en#atlas) projects 1,130 bimanual tracks onto two dimensions. Filter by primary skill and inspect cluster, split and gradient alignment. The [exporter](scripts/export_map.py) retains rounded statistics and controlled labels.

## Run on a Linux server

Use Linux, Bash and Python 3.12. After dependency installation the CPU demo runs offline.

```sh
git clone https://github.com/pm1255/pyramid-data.git
cd pyramid-data
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m scripts.demo_release
python -m scripts.verify_tags demo-output
python -m pyramid serve --output demo-output --config configs/offline.json
```

On a Linux server, start the complete four-layer service with one command. The script checks dependencies, processes `sources/` and `inbox/`, starts the local visual workbench and forces all four layers.

```sh
bash scripts/start_linux.sh
```

For a one-shot batch without the server, use:

```sh
python -m pyramid platform --input umi sources/umi --input ego sources/ego --output workspace
```

The workbench shows the status of intake/orchestration, conversion/QA, semantic annotation/publication and domain annotation. Ray is an optional future executor. The default deployment uses the local thread pool to keep the Linux setup small and reproducible.

In a second terminal on your laptop, replace `gpu-server` with your SSH host alias and run `ssh -N -L 127.0.0.1:8741:127.0.0.1:8741 gpu-server`. Open [Pyramid](http://127.0.0.1:8741/). The service listens on loopback. See [Linux CI](https://github.com/pm1255/pyramid-data/actions/workflows/linux.yml) for the latest checks.

In the analysis workspace, open **数据配比** (sampling), adjust a skill weight and click **浏览器试训** (train in browser) to compare validation curves. The report interface is in Chinese.

The [demo](guides/quickstart.md) generates 13 synthetic bimanual trajectories. A deliberately injected jump sends one to review. With visual inference disabled, the other 12 contribute motion measurements. Inspect the conversion and QA in `demo-output/index.html` and the annotations in `demo-output/annotations/index.html`. Use `--output demo-output-2` for a fresh run.

## From recordings to sampling decisions

[Explore the pipeline](https://pm1255.github.io/pyramid-data/?lang=en#pipeline) · [Browse all eight tag dimensions](https://pm1255.github.io/pyramid-data/explorer.html?lang=en#tags)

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

**Automatic annotation.** The [driver](pyramid/annotation/driver.py) uses motion, gripper and visual events to place boundaries without manual frame labeling. A visual model proposes a subtask goal, object, completion criterion and outcome. A separate request verifies the proposal. Within supported subtasks, **Motion CoT** describes each hand's action, coordination and intended change. The verifier checks timing, visible evidence and consistency with measured motion. Numeric measurements remain usable without video. Contact labels require sensor or simulator evidence. The [fourth-layer domain policies](guides/reference/annotation-domains.md) then route robot, UMI, simulation and Ego records. Simulation reads exported state directly and Ego keeps unavailable hand, skeleton and depth sidecars explicit.

**Discrete labels.** [The tagger](pyramid/analysis_tags.py) extracts **skill, object, explicit scene and environmental context** from instructions. Published motion windows supply **motion type, hand activity, dominant direction and gripper change**. A microwave suggests cooking equipment, but the room stays unknown unless the text names it. Verified subtasks and Motion CoT keep their evidence frames separately.

**Sampling.** A small [proxy network](pyramid/analysis_proxy.py) predicts both hands' next displacement. At a common warm-up checkpoint, Pyramid computes each training episode's loss gradient and its cosine with the validation gradient. Negative cosines flag local disagreement for inspection. Of the eight labels, only the primary skill directly affects the built-in coverage weight. The combined recipe also uses trajectory-cluster frequency and gradient alignment. Each adjacent window pair receives at most three times its uniform probability.

## What we observed

The exploratory study used [six sources](guides/data-sources.md). The release includes diagnostics, eight licensed video examples, the synthetic demo and a separate Humanola replay study. Full datasets and model weights remain separate.

- Of **1,141 episodes** across 486,731 frames, **1,132** passed source QA and 1,131 had at least one accepted annotation field.
- The pipeline measured **26,271 motion windows**. Eight episodes had video evidence. Two episodes had at least one locally supported semantic record, yielding two task-level records and three Motion CoT candidates. These counts measure coverage, not canonical object-level release. Semantic accuracy remains unevaluated.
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

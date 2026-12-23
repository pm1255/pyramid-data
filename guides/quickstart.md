# Try Pyramid on generated motion

Run the conversion, quality checks, automatic measurements and sampling experiments on a CPU. After installing the dependencies, you can disconnect from the network. The demo generates all its inputs locally and needs no GPU, model weights, API keys or dataset downloads.

## Run from the repository root

Use Python 3.12 on Linux. The annotation stage uses POSIX file locks. The [developer manual](reference/README.md) includes per-source imports, GPU setup and replay experiments.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m scripts.demo_release
```

The command creates `demo-output/` and prints three local page addresses. It refuses to write into an existing directory. To repeat the run, pass a fresh path such as `python -m scripts.demo_release --output demo-output-2`. Keep the generated folders together so report links continue to work.

## Serve the platform over SSH

After generating the demo, start the four workspaces from the same repository root.

```sh
python -m pyramid serve --output demo-output --config configs/offline.json
```

In a second terminal on your own computer, forward the same port. Replace `gpu-server` with your SSH alias. Keep this terminal open while viewing [the dashboard](http://127.0.0.1:8741/). When changing the port, use the new number for `--port`, both forwarding ports and the browser URL. The server validates Host and Origin.

```sh
ssh -N -L 127.0.0.1:8741:127.0.0.1:8741 gpu-server
```

The service provides data and QA, annotation, analysis and sampling, and a separate Ego2Robot workspace. The offline demo exercises the motion path. For visual inference or robot replay, supply video and configure the [vision models](../scripts/vision-models.json) or the [replay environment](arm-study.md). Stop the service with Ctrl+C.

## Inspect the results

Open the pages in the forwarded dashboard. The report interface uses Chinese labels.

| File under `demo-output/` | What to look for |
| --- | --- |
| `index.html` | Inspect the right-hand anchor and the two trajectories. Under **质检记录** (quality checks), find the episode ending in `ep000012`. A single injected 35 cm jump triggers a review. Twelve episodes pass. |
| `annotations/index.html` | Inspect **运动测量** (motion measurements). The demo has no video or contact sensor. Verified visual subtasks, Motion CoT and sensor contacts stay empty. |
| `analysis/index.html` | Explore **离散标签** (discrete labels) and **样本梯度** (sample gradients). Select **数据配比** (sampling), adjust a skill weight and press **浏览器试训** (train in browser) to compare validation curves. |

The [generator](../scripts/demo_release.py) writes JSON under `synthetic-input/` in the Hy-compatible pose layout. The adapter labels every episode `Synthetic-UMI`. The trajectories, gripper signals and task descriptions are generated examples. The skill names come from the task descriptions and do not establish that a task succeeded.

The pipeline writes Parquet files, reads them back, checks the coordinate transform and removes the flagged episode from the training pool. The proxy model predicts the next motion window's displacement for both hands. Its split contains ten training episodes, one validation episode and one test episode. These small numbers make this a functional check. See the [method and study](method.md) for the separate experiment on source datasets.

See [format checks](format-checks.md) to inspect an individual motion unit. For an end-to-end server check, run `bash scripts/check_server.sh` in the activated environment with curl, Node.js and Bash available. It runs pytest, builds a temporary demo, verifies annotations and tags and requests all four pages over loopback. Set `PYRAMID_CHECK_PORT` if port 18741 is in use.

## Verify the run

```sh
python -m pyramid verify-annotations --output demo-output
python -m scripts.verify_tags demo-output
python -m pytest -q tests/test_demo_release.py
```

The first command checks the published measurements against the converted files. The [second command](../scripts/verify_tags.py) recomputes every episode and window label from the saved evidence and compares the resulting records with both exported JSONL files. If the workspace contains multiple runs, add `--run RUN_ID` to choose the analysis directory. This checks reproducibility. Scoring the accuracy of semantic descriptions would require an independent reference. The tests build a new temporary batch with network connections blocked, check pose recovery, verify that the flagged episode receives no training weight and confirm that existing output directories are left untouched.

Use `demo-output/analysis/runs/<run-id>/summary.json` for the four sampling curves and `train.jsonl` in the same folder for episode probabilities. To compare a custom recipe, choose **下载配比** (download recipe) and supply the downloaded JSON from the same run. Transfer it to the server and adjust the path if needed.

```sh
python -m pyramid analyze --output demo-output --recipe /data/pyramid-recipe.json
```

This last command refreshes the analysis page and keeps previous results in their own run directories.

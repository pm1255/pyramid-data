# Data sources and acknowledgements

The [method report](method.md) describes an exploratory run on a small, uneven selection of recordings. The release includes eight licensed excerpts across [source checks](../docs/media/samples/README.md) and [rejected annotations](../docs/media/cases/README.md), [annotation frames and masks](../docs/media/annotation/README.md), aggregate results and selected derived diagnostics. The SO-101 front view was retrieved after the original joint-only check. An [interactive map](https://pm1255.github.io/pyramid-data/?lang=en#atlas) displays quantized projections of the 1,130 eligible bimanual trajectories, their skill, split, cluster and sampling diagnostics. Run `python -m scripts.export_map path/to/analysis/runs/RUN --check` against the study to verify the figures. The separate [three-arm comparison](arm-study.md) and original Panda pair use one Humanola clip. [Three further Humanola excerpts](../docs/media/transfer/README.md) document Panda tracking on different activities, including a failed replay. Complete datasets, source trajectory files, model weights and third-party checkouts remain separate. The [quickstart](quickstart.md) generates its own synthetic inputs.

## What went into the study

Counts refer to unique episodes after merging overlapping HiFi inputs. The last column counts episodes passing the source checks. It measures the fit of these particular inputs to the current adapters and rules.

| Data provider and source | Input used | Episodes | Passed |
| --- | --- | ---: | ---: |
| Simple World Lab / Simple AI · [HiFi-UMI-2K](https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K) | Bimanual trajectories, with video attached for five episodes | 1,127 | 1,127 |
| Tencent · [Hy-Embodied-0.5-VLA-Data](https://huggingface.co/datasets/tencent/Hy-Embodied-0.5-VLA-Data) | Derived UMI trajectory exports, registered tool axes | 3 | 3 |
| IPEC · [FastUMI-100K](https://huggingface.co/datasets/IPEC-COMMUNITY/FastUMI_100k_lerobot) | Derived one- and two-hand exports, insufficient evidence for alignment | 6 | 0 |
| TouchAnything · [EgoTouch](https://huggingface.co/datasets/zhenyuxie-zhzh/EgoTouch_hdf5), [LeRobot conversion by easyminnn](https://huggingface.co/datasets/easyminnn/egotouch-lerobot) | Chest camera video and task text only | 2 | 2 |
| LeRobot · [ALOHA Sim Transfer Cube Human](https://huggingface.co/datasets/lerobot/aloha_sim_transfer_cube_human) | Simulated joints and video, gripper readings flagged | 1 | 0 |
| yangxinye · [real_so101_record_v1](https://huggingface.co/datasets/yangxinye/real_so101_record_v1) | Physical robot joint traces, units unconfirmed | 2 | 0 |
| **Total** | **486,731 frames** | **1,141** | **1,132** |

The [HiFi extraction script](../scripts/fetch_hifi.py) identifies a source shard by content and extracts a small subset. The [video](../scripts/fetch_hifi_video.py), [EgoTouch](../scripts/fetch_ego.py), [simulation](../scripts/fetch_sim.py) and [robot](../scripts/fetch_robot.py) scripts specify their own source revisions. The Hy and FastUMI exports came through an intermediate conversion. A public dataset name alone cannot establish equivalence to those exports. The sample download scripts do not recreate the full study.

## Software and models

- The layout draws on [LeRobot](https://github.com/huggingface/lerobot). Pyramid implements its own profile checks, annotation gates and sampling experiment.
- The semantic run used [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL). The optional boundary detector uses [VAGA](https://github.com/hu-zijing/VAGA) and [VAGA-ABD](https://huggingface.co/zj-hu/VAGA-ABD). The optional neural tracker pairs [Grounding DINO Tiny](https://huggingface.co/IDEA-Research/grounding-dino-tiny) with [SAM 2.1 Hiera Tiny](https://huggingface.co/facebook/sam2.1-hiera-tiny). The [model manifest](../scripts/vision-models.json) identifies the boundary, detection and tracking assets.
- A separate replay experiment used the [Humanola Egocentric Sample](https://huggingface.co/datasets/humanola-inc/egocentric-sample), [MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker), [Ego2Robot](https://github.com/www-Ye/ego2robot_blog) and [MuJoCo](https://github.com/google-deepmind/mujoco).

## Humanola replay

[Play the comparison](https://pm1255.github.io/pyramid-data/explorer.html?lang=en#embodiment) · [Comparison MP4](../docs/media/humanola-004-comparison.mp4) · [Frame zero](../docs/media/humanola-004-frame0.jpg)

**Source.** Humanola, Inc., [Egocentric Hand-Pose Dataset — Sample Delivery](https://huggingface.co/datasets/humanola-inc/egocentric-sample), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We sampled [episode 004, left head camera](https://huggingface.co/datasets/humanola-inc/egocentric-sample/blob/3c6e782911b4e82a56b288f6830d3a43bdb85d49/videos/chunk-000/observation.images.main_stereo_left/episode_000004.mp4), frames 0–249 inclusive at 30 Hz. The full recording has 2,904 frames. The task is slicing carrots. Attribution and the modification notes below apply to the comparison clip and its JPEG preview.

**Edits and provenance.** [Pyramid’s RGB pipeline](../scripts/run_rgb_robot.py) takes only the camera MP4 as input. The left half downscales the original 1920 × 1200 RGB frames to 768 × 480. For the right half, we estimated camera and hand motion, masked the person’s hands, filled the background and composited simulated arms. We stacked corresponding frames horizontally and encoded silent H.264 at 1536 × 480. The poster is decoded from frame 0 of that exact file. The independent replay uses the [Panda model](https://github.com/www-Ye/ego2robot_blog/tree/244a4ee02f02b2e93e94a81f27963597e0815ce6/ego2robot/robot/xml/panda) distributed with Ego2Robot ([model license](https://github.com/www-Ye/ego2robot_blog/blob/244a4ee02f02b2e93e94a81f27963597e0815ce6/ego2robot/robot/xml/panda/LICENSE)). This release includes the rendered result. The external model files remain upstream.

**Interpretation.** The error chart compares the simulated tool positions to their inferred targets. Camera geometry is estimated and filled areas can contain artifacts. The replay offers no physical execution, contact or task-success evidence. It has zero training weight and is outside the six-source study counts.

The published comparison has SHA-256 `f6f9be05294d044f1e1c00d6ead9facc92f37c666afa58202bd172b324512b5d`. The [verification script](../scripts/verify_replay.py) checks the published video offline. With the source excerpt and the corresponding render from this run, it can also compare each half to the reference frames.

```sh
python -m scripts.verify_replay
python -m scripts.verify_replay --ego evidence/hands/demo.mp4 --robot rgb-run/video_overlay_Panda_bimanual.mp4
```

## Research context

The separation of task goals and short-horizon motion descriptions draws on [π₁](https://www.pi.website/blog/pi1) and [EgoLAP](https://ego-lap.github.io/). [HALO](https://github.com/qshou-coder/HALO) and [RoboInter](https://github.com/Sage-PhysicalAI/RoboInter) informed the design of action and interaction records. [Spirit v1.8](https://www.spirit-ai.com/research/spirit-v1-8#section-2) motivated studying coverage and gradient agreement together. The proxy model, coefficients and results reported here belong to Pyramid.

## Before sharing outputs

Review the upstream terms and attribution instructions for each dataset, model, code revision and asset you use. Keep provenance and transformation records with derived material. Local dashboards can embed task text, frames, trajectories and training features. Inspect those files before distributing them. The project license covers the project's own work and grants no additional rights to external assets.

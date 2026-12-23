# Data sources and acknowledgements

The [method report](method.md) describes an exploratory run on a small, uneven selection of recordings. The release provides code, aggregate results, and a small set of derived diagnostics. The timeline uses frame indices, summaries of model outputs, and rounded net displacements. The replay uses quantized two-dimensional projections and tracking errors. Source recordings, derived episode exports, checkpoints and external project checkouts remain separate. The [quickstart](quickstart.md) generates its own synthetic inputs.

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
- A separate replay experiment used the [Humanola Egocentric Sample](https://huggingface.co/datasets/humanola-inc/egocentric-sample), [MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker), [Ego2Robot](https://github.com/www-Ye/ego2robot_blog) and [MuJoCo](https://github.com/google-deepmind/mujoco). The [replay figure](../docs/replay.svg) and the [interactive replay](https://pm1255.github.io/pyramid-data/?lang=en#embodiment) use a modified representation of Humanola’s Egocentric Hand-Pose Dataset — Sample Delivery ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). We used only RGB, estimated the camera and hand geometry, and redrew the hands and MuJoCo arms at different scales. Its rendered trajectories carry zero training weight and are outside the study counts.

## Research context

The separation of task goals and short-horizon motion descriptions draws on [π₁](https://www.pi.website/blog/pi1) and [EgoLAP](https://ego-lap.github.io/). [HALO](https://github.com/qshou-coder/HALO) and [RoboInter](https://github.com/Sage-PhysicalAI/RoboInter) informed the design of action and interaction records. [Spirit v1.8](https://www.spirit-ai.com/research/spirit-v1-8#section-2) motivated studying coverage and gradient agreement together. The proxy model, coefficients and results reported here belong to Pyramid.

## Before sharing outputs

Review the upstream terms and attribution instructions for each dataset, model, code revision and asset you use. Keep provenance and transformation records with derived material. Local dashboards can embed task text, frames, trajectories and training features. Inspect those files before distributing them. The project license covers the project's own work and grants no additional rights to external assets.

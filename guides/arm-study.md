# One camera take, three pairs of arms

[Play the replay](https://pm1255.github.io/pyramid-data/?lang=en#embodiment) · [中文主页](https://pm1255.github.io/pyramid-data/?lang=zh#embodiment) · [MP4](../docs/media/humanola-004-arms.mp4) · [Per-frame measurements](../docs/media/humanola-004-arms.json)

At frame 91 the iiwa solver requested a **39.45° joint change in 1/30 s**. We limited that step to 14°. The left tool stayed within 0.005 mm of its estimated target. The right tool missed by **24.86 mm**. This event is easy to miss in a summary of the 95th percentile.

![One camera frame at top left, Panda at top right, UR5e at bottom left and iiwa 14 at bottom right](../docs/media/humanola-004-arms.jpg)

**Source and edits.** Humanola, Inc., [Egocentric Hand-Pose Dataset — Sample Delivery, episode 004](https://huggingface.co/datasets/humanola-inc/egocentric-sample/blob/3c6e782911b4e82a56b288f6830d3a43bdb85d49/videos/chunk-000/observation.images.main_stereo_left/episode_000004.mp4), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The top left shows the first 250 frames from the left head camera, downscaled from 1920 × 1200. The three remaining views overlay simulated meshes on a reconstructed background. We encoded the four views as a silent 1536 × 960 H.264 video at 30 fps and decoded its first frame for the poster. See [source details](data-sources.md#humanola-replay).

## What is measured?

The [renderer](../scripts/e2r_rgb_render.py) compares each simulated tool site with the estimated hand target in the same coordinate frame. For each source frame, we keep the larger of the two Euclidean distances in millimetres. The table summarizes those 250 numbers. Joint counts and opening limits are per arm.

| MuJoCo model | Arm joints | Gripper joints | Max opening | Base spacing | P95 | Peak | Frames over 10 mm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Franka Panda | 7 | 2 | 80 mm | 0.98 m | 5.24 mm | 14.54 mm at F32 | 9 |
| Universal Robots UR5e | 6 | 8 | 85 mm | 1.06 m | 0.26 mm | 0.30 mm at F130 | 0 |
| KUKA LBR iiwa 14 | 7 | 6 | 85 mm | 1.20 m | 0.30 mm | 24.86 mm at F91 | 7 |

These are **inverse kinematics residuals within one simulation**. The camera geometry and target poses are estimates. Mounts were selected on the same sequence. We cannot infer which arm is better at cutting food, the real position error or whether the gripper could hold the knife. The three trials share one recording and have zero training weight. They are outside the six-source corpus.

## How the replay is built

1. [Detect hands](../scripts/e2r_rgb_hands.py) with MediaPipe. [Register frames and reconstruct the background](../scripts/e2r_rgb_clean.py) using SIFT, foreground masks, a median atlas and spatial filling. The tabletop profile depends on the scene. Filled pixels can hide part of a tool or moving object.
2. [Estimate scale and pose](../scripts/e2r_rgb_actions.py) from the projected hand landmarks, local hand model and an assumed 94° horizontal field of view. Both sides share the estimated camera path. All three runs read the same target file, original frame indices and clean plate. The estimated finger aperture is clipped to each model's range. The linkage calibration determines its joint coordinates.
3. Search 40 base configurations for Panda and UR5e, plus eight wider candidates for iiwa. Score 24 frames using pose residuals, contact counts and a joint change penalty when frames are consecutive. Recheck the best six configurations on all 250 frames, then fix both bases for the take. **An earlier iiwa search** penalized only contacts between arms and stopped at 1.06 m base spacing. The wrist folded the gripper base into link 5 on 164 frames despite passing the position threshold. Including self-contact in the score and allowing 1.20 m spacing removed these detected contacts.
4. Solve both arms together in MuJoCo with Mink. Limit joint steps and project cross-arm contacts using the local contact Jacobians. At F32 the first Panda solution had two cross-arm contacts. The correction removed both and left 14.54 mm and 12.35 mm of left and right position error. Render the actual MJCF meshes with a depth buffer and 2 × 2 supersampling.
5. Replay stored arm and finger coordinates in a fresh MuJoCo state and compare the forward kinematics. Each model passed 250 states and 249 adjacent transitions with limits of 50 mm position error, 10° orientation error and 15° arm joint change. No self-contact or cross-arm contact appeared in the final stored states or at nine interior samples in each interval (2,241 per model). This finite check excludes scene objects and provides no continuous collision guarantee. The 10 mm marker on the page is an inspection aid.

## Check the published files offline

With the [platform environment](quickstart.md) active, the tests decode every timestamp, compare the camera and Panda row against the earlier paired video and recompute peak, P95 and alert frames from the released measurements.

```sh
python -m pytest -q tests/test_export_arms.py tests/test_verify_replay.py
```

## Rebuild the comparison

Run from the repository root with Python 3.12, a C compiler, Git, curl and FFmpeg with libx264. The commands below create isolated environments and download the source, model weights and pinned Ego2Robot code. The platform and three specialized environments use separate dependencies. Exact encoded bytes can vary with the toolchain.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock
for env in hands vision e2r
do
    python3.12 -m venv ".venv-$env"
    ".venv-$env/bin/python" -m pip install -r "requirements-$env.lock"
done
git clone https://github.com/www-Ye/ego2robot_blog.git third_party/ego2robot_blog
git -C third_party/ego2robot_blog checkout 244a4ee02f02b2e93e94a81f27963597e0815ce6
.venv/bin/python -m scripts.fetch_e2r_hands
.venv/bin/python -m scripts.fetch_vision
curl -fsSL https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task -o .models/hand_landmarker.task
```

The fetcher also saves publisher tracking for a separate reference check. The command below uses only `demo.mp4`. Keep the work directory to reuse the exact same target and background hashes.

```sh
.venv/bin/python -m scripts.run_rgb_robot --movie evidence/hands/demo.mp4 \
  --work evidence/rgb-work --output evidence/Panda
for arm in UR5e IIWA
do
    PYTHONPATH="$PWD/third_party/ego2robot_blog" .venv-e2r/bin/python \
      -m scripts.e2r_rgb_render --robot "$arm" --supersample \
      --input evidence/rgb-work/input.npz \
      --background evidence/rgb-work/clean/clean.mp4 --output "evidence/$arm"
done
.venv/bin/python -m scripts.export_arms --work evidence/rgb-work \
  --panda evidence/Panda --ur5e evidence/UR5e --iiwa evidence/IIWA \
  --output evidence/montage
```

The [exporter](../scripts/export_arms.py) requires the original Humanola excerpt digest, checks frame indices and timestamps, compares targets with each run and rejects sampled model contacts. It stacks the verified two-view video over the UR5e and iiwa outputs. The JSON contains per-frame errors in left/right order and hashes of the inputs and outputs.

## Robot models and credits

The external [Ego2Robot checkout](https://github.com/www-Ye/ego2robot_blog/tree/244a4ee02f02b2e93e94a81f27963597e0815ce6) supplies the MJCF models and gripper calibrations. The model files stay upstream. These links identify the terms for the corresponding models.

- [Panda, Apache 2.0](https://github.com/www-Ye/ego2robot_blog/blob/244a4ee02f02b2e93e94a81f27963597e0815ce6/ego2robot/robot/xml/panda/LICENSE)
- [UR5e, ROS Industrial Consortium](https://github.com/www-Ye/ego2robot_blog/blob/244a4ee02f02b2e93e94a81f27963597e0815ce6/ego2robot/robot/xml/universal_robots_ur5e/LICENSE) and [Robotiq 2F-85, ROS-Industrial](https://github.com/www-Ye/ego2robot_blog/blob/244a4ee02f02b2e93e94a81f27963597e0815ce6/ego2robot/robot/xml/universal_robots_ur5e/robotiq_2f85/LICENSE)
- [KUKA LBR iiwa 14, Drake contributors](https://github.com/www-Ye/ego2robot_blog/blob/244a4ee02f02b2e93e94a81f27963597e0815ce6/ego2robot/robot/xml/kuka_iiwa/LICENSE)

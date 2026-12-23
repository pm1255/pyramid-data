# Where the replay loses the motion

Three head-camera excerpts from **Humanola, Inc.**, [Egocentric Hand-Pose Dataset — Sample Delivery](https://huggingface.co/datasets/humanola-inc/egocentric-sample/tree/3c6e782911b4e82a56b288f6830d3a43bdb85d49), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The links identify each source file. Pyramid trimmed and downscaled the left head-camera stream, estimated the hand and camera motion, masked the hands, filled missing pixels and rendered dual Panda meshes on the right. Each silent 1536 × 480 H.264 video preserves the original 30 Hz cadence. The JPEGs show frame zero of their corresponding video. The [model credits and setup](../../../guides/arm-study.md) apply to all three simulations.

| Activity visible in the excerpt | Source frames, inclusive | States passing | Adjacent steps passing | P95 | Worst frame in clip |
| --- | --- | ---: | ---: | ---: | --- |
| [Arrange a folded shirt](001.mp4) | [001](https://huggingface.co/datasets/humanola-inc/egocentric-sample/blob/3c6e782911b4e82a56b288f6830d3a43bdb85d49/videos/chunk-000/observation.images.main_stereo_left/episode_000001.mp4) · 1065–1184 | 120/120 | 119/119 | 0.27 mm | F94 · 0.30 mm |
| [Open a cereal box](006.mp4) | [006](https://huggingface.co/datasets/humanola-inc/egocentric-sample/blob/3c6e782911b4e82a56b288f6830d3a43bdb85d49/videos/chunk-000/observation.images.main_stereo_left/episode_000006.mp4) · 465–614 | 150/150 | 149/149 | 2.42 mm | F131 · 6.67 mm |
| [Scrub a container in the sink](007.mp4) | [007](https://huggingface.co/datasets/humanola-inc/egocentric-sample/blob/3c6e782911b4e82a56b288f6830d3a43bdb85d49/videos/chunk-000/observation.images.main_stereo_left/episode_000007.mp4) · 1845–1964 | 70/120 | 66/119 | 210.17 mm | F59 · 358.84 mm |

**The sink replay fails.** At 1.97 seconds, source frame 1904, the optimizer requested a 102.63° change at one joint. The 14° step cap left the simulated left tool 358.84 mm from its target. Across the clip, 20 states exceeded 50 mm and 49 exceeded 10° of orientation error. These sets overlap. No sampled video frame had cross-arm contact, yet nine linear interpolation checks per interval found cross-arm contact at 28 of 1,071 intermediate samples across five intervals. The adjacent-step count checks the two endpoint states and arm joint changes up to 15°. Interpolated contacts are reported separately.

The [measurements](metrics.json) include hashes, zero-based source intervals with exclusive stops, local frame indices and left/right Euclidean distances from simulated tool sites to estimated targets. P95 and peak take the worse hand per frame. We selected continuous spans in which MediaPipe detected both hands. Performance on these excerpts cannot estimate overall success. The camera and scene depth are approximate. The person mask can remove parts of moving objects or leave parts of the person behind. The scene has no object dynamics or calibrated contact geometry. Every replay has zero sampling weight.

## Rebuild

Use the environments, pinned Ego2Robot checkout and detector weights from the [three-arm guide](../../../guides/arm-study.md#rebuild-the-comparison). Save the three linked source MP4s as `001.mp4`, `006.mp4` and `007.mp4` under `evidence/transfers`. The [exporter](../../../scripts/export_transfer.py) checks the full video hashes, verifies decoded excerpt identity and slices full-take detections without interpolating across gaps.

```sh
root=evidence/transfers
for id in 001 006 007
do
    run="$root/$id"
    .venv-hands/bin/python -m scripts.e2r_rgb_hands --input "$run.mp4" \
      --model .models/hand_landmarker.task --output "$run.npz"
    .venv/bin/python -m scripts.export_transfer "$root" --prepare "$id"
    option=""
    if [ "$id" != 006 ]
    then
        option=--skip-shirt
    fi
    .venv-vision/bin/python -m scripts.e2r_rgb_clean --profile humanola $option \
      --movie "$run/rgb.mp4" --hands "$run/hands.npz" --output "$run/clean"
    PYTHONPATH="$PWD/third_party/ego2robot_blog" .venv-e2r/bin/python \
      -m scripts.e2r_rgb_actions --hands "$run/hands.npz" --clean "$run/clean" --output "$run"
    PYTHONPATH="$PWD/third_party/ego2robot_blog" .venv-e2r/bin/python \
      -m scripts.e2r_rgb_render --input "$run/input.npz" --background "$run/clean/clean.mp4" \
      --robot Panda --supersample --output "$run/Panda"
done
.venv/bin/python -m scripts.export_transfer "$root" --export "$root/web"
.venv/bin/python -m pytest -q tests/test_export_transfer.py
```

The original tabletop profile uses a white shirt as a torso cue. In episode 001 it detected the laundry on the bed. In episode 007 a detection fell over the sink and another keyframe lacked any shirt detection. For these two takes, `--skip-shirt` disables only that extra rectangle mask. The hand and wrist masks remain active. Different detector builds, numerical libraries or encoders can change outputs. The tests check the published files offline.

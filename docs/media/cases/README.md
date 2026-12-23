# What the annotation gate withheld

All four recordings passed the source checks. The semantic verifier rejected all 15 proposed subtasks and admitted no Motion CoT fields. The three HiFi recordings still supplied measured motion. For EgoTouch the study used video and task text only, so there were no measurements to keep. These decisions describe supervision available in this run. They cannot establish whether a person succeeded at a task.

| Clip | Full episode | Excerpt, inclusive | Poster | Measured windows | Rejected proposals | Gradient cosine | Joint recipe, ppm per pair |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: |
| [Roll a towel](towel.mp4) · HiFi 200 | 437 frames | F210–436 | [F351](towel.jpg) | 27 | 4 | −0.3748 | 21.2108 |
| [Pick up a food container](box.mp4) · HiFi 400 | 273 frames | F93–272 | [F192](box.jpg) | 18 | 3 | +0.3018 | 50.1453 |
| [Close a detergent drawer](drawer.mp4) · HiFi 600 | 464 frames | F93–463 | [F235](drawer.jpg) | 33 | 5 | +0.2719 | 47.3717 |
| [Use a microwave](microwave.mp4) · EgoTouch 1096 | 328 frames | F0–212 | [F90](microwave.jpg) | 0 | 3 | — | — |

Statistics cover each full episode, including time outside the excerpt. [cases.json](cases.json) gives source and output hashes, frame offsets, rejection boundaries and sampling evidence. Frame numbers are zero-based. Web time `t` maps to `start + floor(t × fps)` before the exclusive `stop`. Adjacent annotation intervals share their endpoint state.

## Reading the evidence

- **Towel** · Both hands were active in 25 of 27 measured windows. The object tracker returned no valid towel track. The episode's proxy gradient opposed the validation gradient, so the joint recipe reduced probability from the uniform 49.7438 ppm per adjacent window pair.
- **Container** · The verifier withheld the grasp proposed for F93–185. By F192 the container is visibly lifted. This is a reason to inspect adjacent frames when auditing a rejected proposal. The right hand led in 7 of 18 windows, the most frequent coordination label.
- **Drawer** · At F93–183 the verifier could not establish drawer displacement. The trajectory still supports measured left-hand dominance in 18 of 33 windows. A moving gripper alone cannot establish object displacement.
- **Microwave** · At F0–114 the model proposed removing the door handle. The video shows a door opening, with no evidence that the handle detached. The pipeline quarantined the episode's annotations. The episode has no proxy gradient or sampling probability.

The labels `B` and `D` are annotation grades. `tracks` counts candidate object tracks. `active_windows` counts windows matching the episode's modal coordination label. `pair_ppm` lists probabilities per million in uniform, coverage, gradient and combined order. The [method report](../../../guides/method.md) describes the proxy and its limits.

## Sources and modifications

**HiFi-UMI-2K** · Simple World Lab / Simple AI and contributors. [Dataset and credits](https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/blob/a53b7b5784afdd50b2fda9195c9f724ef75ffdaf/README.md) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). All three clips come from the [head_main camera shard](https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/blob/a53b7b5784afdd50b2fda9195c9f724ef75ffdaf/chunk-0000/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4), 640 × 512 at 25 Hz. The full episodes start at 3,343.28 s, 6,313.16 s and 9,459.08 s respectively. Their source hashes refer to the episode remuxes produced by [fetch_hifi_video.py](../../../scripts/fetch_hifi_video.py).

**EgoTouch** · © 2026 TouchAnything contributors. [Original dataset](https://huggingface.co/datasets/zhenyuxie-zhzh/EgoTouch_hdf5) · [LeRobot conversion by easyminnn](https://huggingface.co/datasets/easyminnn/egotouch-lerobot/blob/4d1b2671674b14a7df346724c4533666ca3ad69b/README.md) · [MIT notice](../samples/LICENSE-EGOTOUCH.txt). [Episode 1096](https://huggingface.co/datasets/easyminnn/egotouch-lerobot/blob/4d1b2671674b14a7df346724c4533666ca3ad69b/videos/chunk-001/observation.images.main/episode_001096.mp4) was recorded at 640 × 480 and 30 Hz. [fetch_ego.py](../../../scripts/fetch_ego.py) verifies the original MP4.

Pyramid trimmed the videos at the specified frame boundaries, reset the playback clock, encoded silent H.264 and extracted each JPEG from its corresponding web clip. The original framing, frame order, dimensions and rate were retained. All 991 decoded web frames were compared with the matching source frames. Every timestamp agreed after the offset was applied. Minimum per-frame luma PSNR was 33.9 dB across the four lossy encodes.

## Reproducing the release

With FFmpeg 9.0.2, set `input` to the episode file and take `start`, `stop`, `poster` and `fps` from the JSON. Use CRF 23 for towel and container, 24 for drawer and 25 for microwave. Different encoder builds can change file hashes.

```sh
ffmpeg -i "$input" -map 0:v:0 -an -sn -dn -map_metadata -1 \
  -vf "trim=start_frame=$start:end_frame=$stop,setpts=PTS-STARTPTS" \
  -c:v libx264 -preset slow -crf "$crf" -pix_fmt yuv420p -g "$fps" \
  -fps_mode passthrough -movflags +faststart "$name.mp4"
ffmpeg -i "$name.mp4" -vf "select=eq(n\\,$((poster-start)))" \
  -frames:v 1 -q:v 2 -map_metadata -1 "$name.jpg"
```

From the repository root, run `python -m pytest tests/test_export_cases.py` for the offline checks. With the original study workspace, run `python -m scripts.export_cases WORKSPACE ANALYSIS_RUN --check` to verify the linked source manifest, annotation decisions, motion tags and proxy scores against the published JSON. The complete private study workspace stays outside this release.

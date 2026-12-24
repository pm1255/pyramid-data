# Two model records in the annotation run

Blue timeline intervals carry fields that passed the legacy model review. Gray intervals have no published semantics and can still have numeric measurements. The canonical ontology applies a second evidence gate, so the EgoTouch object-level actions remain candidates. The model decisions below are automatic and remain open to error.

| Evidence | HiFi-UMI-2K · episode 0 | EgoTouch · episode 905 |
| --- | --- | --- |
| Qwen3-VL-4B proposal frames | [184](hifi-184.jpg), 206, 229, 252, 275 | [121](ego-121.jpg), 149, 178, 207, 236 |
| Qwen3-VL-8B verification | 184, 202, 220, 238, 256, 275 | 121, 144, 167, 190, 213, 236 |
| Qwen3-VL-8B recheck | 184, 195, 217, 242, [264](hifi-264.jpg), 275 | 121, 135, 162, [195](ego-195.jpg), 222, 236 |
| Canonical subtask | F184–275 · remove container | F0–121 open door; F121–236 move items; F236–352 place items · all withheld |
| Motion CoT | F184–200 · released in legacy record | F133–152 and F152–174 · candidates only |
| Goal image | [F275](hifi-goal.jpg) | [F236](ego-goal.jpg) · source evidence only |
| OpenCV candidate mask | [F275](hifi-mask.png) · 168 pixels | [F0](ego-mask.png) · 3,630 pixels on [the original frame](ego-0.jpg) |

On HiFi, the proposal called the container reusable. The visual checks supported removing a container and left out the claim about reuse. The yellow region above the container illustrates why even a temporally continuous mask cannot establish object identity. The right gripper closed at F193 and F219. Neither event was confirmed as physical contact.

On EgoTouch, the visual checks supported the door closing. They do not establish that the requested items were put away. The blue candidate tracked a bottle on the floor. It had valid observations only on F0–81, leaving 271 frames without masks. The figure labels the earlier view separately. No contact event was published.

## Credits and processing

- **HiFi-UMI-2K** · Simple World Lab / Simple AI and contributors. [Dataset and credits](https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/blob/a53b7b5784afdd50b2fda9195c9f724ef75ffdaf/README.md) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Episode 0, first 453 frames of the [head_main shard](https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/blob/a53b7b5784afdd50b2fda9195c9f724ef75ffdaf/chunk-0000/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4), 25 Hz.
- **EgoTouch** · © 2026 TouchAnything contributors. [Original dataset](https://huggingface.co/datasets/zhenyuxie-zhzh/EgoTouch_hdf5) · [LeRobot conversion by easyminnn](https://huggingface.co/datasets/easyminnn/egotouch-lerobot/blob/4d1b2671674b14a7df346724c4533666ca3ad69b/README.md) · [MIT notice](../samples/LICENSE-EGOTOUCH.txt). [Episode 905](https://huggingface.co/datasets/easyminnn/egotouch-lerobot/blob/4d1b2671674b14a7df346724c4533666ca3ad69b/videos/chunk-000/observation.images.main/episode_000905.mp4), chest camera at 30 Hz.

Pyramid decoded the selected source frames to JPEG. The two goal JPEGs and two binary mask PNGs are byte-for-byte copies of the annotation run outputs. The browser zooms the last panel for inspection and superimposes the original mask and its recorded bounding box on the corresponding RGB frame. Both tracks remained unverified. Frame numbers are zero-based.

Run `python -m pytest tests/test_export_annotation_figure.py` for the offline checks. With the study workspace, run `python -m scripts.export_annotation_figure ANNOTATION_RUN --check` to verify the images, masks, model sampling frames and interval boundaries against the underlying records.

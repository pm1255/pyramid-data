# Four recordings from the study

Each web video starts at episode frame 0. Frame `i` appears at `i / Hz` seconds. These are the examples used by the [quality charts](../../corpus.js) and, for the two first-person cameras, the [annotation timeline](../../evidence-data.js). The SO-101 camera was retrieved later to illustrate its joint trace. That camera did not contribute to the original quality decision.

| Video | Source and camera | Frames | Hz | Image size | Poster |
| --- | --- | ---: | ---: | --- | --- |
| [HiFi A](hifi.mp4) | HiFi-UMI-2K · episode 0 · head_main | 453 | 25 | 640 × 512 | [F270](hifi.jpg) |
| [Ego B](ego.mp4) | EgoTouch · episode 905 · chest | 353 | 30 | 640 × 480 | [F194](ego.jpg) |
| [ALOHA](aloha.mp4) | Transfer Cube Human · episode 0 · simulation, top | 400 | 50 | 640 × 480 | [F269](aloha.jpg) |
| [SO-101](so101.mp4) | real_so101_record_v1 · episode 0 · front | 597 | 15 | 640 × 480 | [F264](so101.jpg) |

## Where to look

- **HiFi A** · The right hand reaches into the microwave. The retained subtask spans F184–275. The short motion label covers F184–200.
- **Ego B** · A gloved hand enters the locker. The canonical candidates span F0–121, F121–236 and F236–352. Visual Motion CoT proposals at F133–152 and F152–174 remain withheld because the camera and task text do not ground object identity or final placement.
- **ALOHA** · While the simulated arms exchange the red cube, the gripper check flags F58–181, F239–287 and F326–330. These inclusive ranges account for all 178 flagged frames. The check compares commanded and observed values with their declared range.
- **SO-101** · The physical arm places an orange cube on the grid. The longest run of unchanged joint commands spans F555 to F596, or 41 intervals at 15 Hz. This may be a normal pause. The source joint units also require confirmation.

## Credits, terms and changes

These credits and upstream licenses apply to the videos and corresponding posters. Pyramid selected one episode from each source, transcoded it to silent H.264 for browser playback, and extracted the indicated frames as JPEGs. The clips retain the source frame order, rate, resolution and framing. ALOHA is rendered by the original simulator. Pyramid added no graphics or generated imagery to these four recordings.

- **HiFi-UMI-2K** · Simple World Lab / Simple AI and contributors. [Dataset and credits](https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/blob/a53b7b5784afdd50b2fda9195c9f724ef75ffdaf/README.md) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The clip covers the first 18.12 s of [chunk 0000, part 0000, main head camera](https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/blob/a53b7b5784afdd50b2fda9195c9f724ef75ffdaf/chunk-0000/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4). The [extractor](../../../scripts/fetch_hifi_video.py) verifies the episode index, time span, packet timestamps and decoded frames. The same credit and license apply to the [alignment data](../../alignment-data.js). For episode 0, [export_alignment.py](../../../scripts/export_alignment.py) samples 31 window boundaries, reconstructs both hands in the source frame with the stored inverse transform and rounds both sets of coordinates to 0.01 mm.
- **EgoTouch** · © 2026 TouchAnything contributors. [Original dataset](https://huggingface.co/datasets/zhenyuxie-zhzh/EgoTouch_hdf5) · [LeRobot conversion by easyminnn](https://huggingface.co/datasets/easyminnn/egotouch-lerobot/blob/4d1b2671674b14a7df346724c4533666ca3ad69b/README.md) · [MIT](LICENSE-EGOTOUCH.txt). We used [episode 905](https://huggingface.co/datasets/easyminnn/egotouch-lerobot/blob/4d1b2671674b14a7df346724c4533666ca3ad69b/videos/chunk-000/observation.images.main/episode_000905.mp4), checked by [fetch_ego.py](../../../scripts/fetch_ego.py).
- **ALOHA Sim Transfer Cube Human** · Tony Zhao, Vikash Kumar, Sergey Levine and Chelsea Finn, [Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware](https://tonyzhaozh.github.io/aloha/). [LeRobot dataset](https://huggingface.co/datasets/lerobot/aloha_sim_transfer_cube_human/blob/8f81f044cbc65d9c1efbe5a302e8f9f4c16a86ed/README.md) · [MIT](LICENSE-ALOHA.txt) · [ACT project notice](https://github.com/tonyzhaozh/act/blob/main/LICENSE). We used [episode 0](https://huggingface.co/datasets/lerobot/aloha_sim_transfer_cube_human/blob/8f81f044cbc65d9c1efbe5a302e8f9f4c16a86ed/videos/chunk-000/observation.images.top/episode_000000.mp4), checked by [fetch_sim.py](../../../scripts/fetch_sim.py).
- **real_so101_record_v1** · yangxinye. [Dataset](https://huggingface.co/datasets/yangxinye/real_so101_record_v1/blob/849b10956137a72fa86f2accbb85ec0f4d585d51/README.md) · [Apache 2.0](LICENSE-SO101.txt). The upstream card describes an SO101/SO100-style follower arm. The [episode index](https://huggingface.co/datasets/yangxinye/real_so101_record_v1/blob/849b10956137a72fa86f2accbb85ec0f4d585d51/meta/episodes/chunk-000/file-000.parquet) places episode 0 in the first 39.8 s of the [front camera shard](https://huggingface.co/datasets/yangxinye/real_so101_record_v1/blob/849b10956137a72fa86f2accbb85ec0f4d585d51/videos/observation.images.cam_front/chunk-000/file-000.mp4). The SHA-256 of that shard is `f3a0f1ccaacfd3a15a258001259bf4bb1711cc548e8748b0357a5fbc4d93a664`. [fetch_robot.py](../../../scripts/fetch_robot.py) verifies the corresponding trajectory and metadata.

## Reproducing the extracts

Use the linked source videos as inputs. For HiFi the episode-only remux produced by the extractor also works. Use the table above for `frames`, `hz` and `poster`. The encode used FFmpeg 9.0.2 with libx264 and CRF 22 for HiFi, EgoTouch and ALOHA, and CRF 26 for SO-101. The SO-101 file also carries an attribution and modification notice. Encoder builds and metadata may change file hashes.

```sh
ffmpeg -i "$input" -map 0:v:0 -an -sn -dn -map_metadata -1 -frames:v "$frames" \
  -c:v libx264 -preset slow -crf "$crf" -pix_fmt yuv420p -g "$hz" \
  -fps_mode passthrough -movflags +faststart "$name.mp4"
ffmpeg -i "$name.mp4" -vf "select=eq(n\\,$poster)" -frames:v 1 -q:v 2 \
  -map_metadata -1 "$name.jpg"
```

We compared every decoded web frame to the corresponding source frame. All 1,803 presentation timestamps matched exactly. The lowest per-frame luma PSNR values were 39.6 dB for HiFi, 37.2 dB for EgoTouch, 43.4 dB for ALOHA and 33.6 dB for SO-101. The compressed previews are for inspection. Recompute measurements on the source data.

Run `shasum -a 256 -c SHA256SUMS` in this directory to verify the published files.

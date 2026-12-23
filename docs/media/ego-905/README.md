# EgoTouch 905 · 一条第一视角视频的完整自动标注

[下载视频与标注包](https://pm1255.github.io/pyramid-data/media/ego-905/package.zip) · [完整记录](record.json) · [逐字段导出](publication.json) · [八维标签](tags.json) · [源质检](quality.json)

EgoTouch 胸前相机，640 × 480，30 Hz，353 帧，约 11.77 秒。原指令为 `Home/put misc items into cabinet`。本次只使用视频和任务文字。**指令描述放置物品，模型核验只保留了收手与柜门关闭。不能据此认定物品已放入柜中。**

帧号从 0 开始。相邻区间共享端点帧，视频时间为帧号除以 30。打开压缩包内的 `ego.mp4` 即可对照全片播放。

| 原片区间 | 候选子任务 | 自动核验与目标帧 |
| --- | --- | --- |
| F0–121 | 放回物品 | 未证实放置，隔离 [F121](goals/s0001/cam_aux_0.jpg) |
| F121–236 | 收手，完成条件为柜门关闭 | 模型判定通过，保留 [F236](goals/s0002/cam_aux_0.jpg) |
| F236–352 | 放回物品 | 未证实放置，隔离 [F352](goals/s0003/cam_aux_0.jpg) |

20 个短窗中，F133–152 和 F152–174 保留了 Motion CoT。两段都记录了“左手伸入，右手保持静止”。这些是模型的视觉描述，仍可能判断错误。视觉接触字段不能代替传感器接触事件。没有可用手部或关节轨迹，实测运动和接触事件均为空，四个运动标签保留为未知。本片不参与双手位移预测的训练和抽样。

## 文件说明

- `record.json` 原样保留最终自动标注记录。含 91 个事件、21 个边界、3 个子任务、20 个短窗、3 个子目标、1 个候选跟踪、核验依据与 81 条推理记录。它们包括 68 条结构化模型结果和 13 条重试反馈，其中 8 个短窗实际进入第二次尝试。不能把全部推理候选当作正式训练标签。
- `checksums.json` 为标注程序输出的原始 SHA-256 清单，覆盖完整记录、3 张目标图和 82 张二值掩码。
- `publication.json` 汇集该片段在六个输出文件中的记录。前五组 `subtasks`、`motion_cot`、`goals`、`measurements`、`contacts` 分别有 1、2、1、0、0 条。最后的 `spatial_candidates` 只有一条诊断候选，`publish=false`。每行的 `path` 改为包根目录 `.`，其余字段与输出相同。
- `goals` 中的图像路径相对于包根。跟踪观察的掩码路径相对于 `objects/cam_aux_0/`。颜色跟踪只覆盖 F0–81 的蓝色区域，其余 271 帧没有掩码，未插值。该区域不是通过核验的目标物。
- `tags.json` 是分析程序的该条记录。四个指令维度、四个运动维度与通过核验的语义单独保存。`quality.json` 是视频解码、时钟及任务字段等源检查结果。源质检通过与标注等级 A 都不保证每个字段通过。
- 压缩包中有 353 帧的 H.264 浏览副本 `ego.mp4`、许可和 `SHA256SUMS`。在解压目录运行 `sha256sum -c SHA256SUMS` 检查文件完整性。JSON 可直接读取，无需模型或服务。

## Source and reproduction

EgoTouch © 2026 TouchAnything contributors, [original dataset](https://huggingface.co/datasets/zhenyuxie-zhzh/EgoTouch_hdf5), [LeRobot conversion by easyminnn](https://huggingface.co/datasets/easyminnn/egotouch-lerobot/blob/4d1b2671674b14a7df346724c4533666ca3ad69b/README.md), [upstream episode 905](https://huggingface.co/datasets/easyminnn/egotouch-lerobot/blob/4d1b2671674b14a7df346724c4533666ca3ad69b/videos/chunk-000/observation.images.main/episode_000905.mp4), [MIT license](https://github.com/pm1255/pyramid-data/blob/main/docs/media/samples/LICENSE-EGOTOUCH.txt). Pyramid transcoded the full stream to silent H.264 at the original frame rate and resolution. Goal JPEGs and candidate PNG masks were copied from the study, which operated on the original video. The web encode preserves frame indices but its compressed pixel values can differ from the source. Download the upstream file for pixel-level reproduction. Its SHA-256 is `554c9d1caa9c1af123f377bc75d729f401d22ac10a10c8fe847a848dba300943`.

Pyramid's original code and documentation use the [MIT license](https://github.com/pm1255/pyramid-data/blob/main/LICENSE). The [exporter](https://github.com/pm1255/pyramid-data/blob/main/scripts/export_ego_episode.py) is restricted to the reviewed study. With that workspace available, verify the export without rewriting files.

```bash
python -m scripts.export_ego_episode /path/to/workspace --check
```

With only the public checkout, run `python -m pytest -q tests/test_export_ego_episode.py` to validate the episode, geometry, web clock and archive offline.

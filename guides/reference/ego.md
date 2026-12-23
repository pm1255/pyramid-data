# 第一视角视频接入

## 已接入的公开样本

[TouchAnything 团队的 EgoTouch](https://huggingface.co/datasets/zhenyuxie-zhzh/EgoTouch_hdf5) 记录了人手与物体交互。这里选取 [easyminnn 转换的 LeRobot 版本](https://huggingface.co/datasets/easyminnn/egotouch-lerobot/tree/4d1b2671674b14a7df346724c4533666ca3ad69b) 中两段完整的胸前 RGB 视频，保留原 MP4 和对应的任务名。两个数据页均标注 MIT 许可，见项目[原许可](https://github.com/Jianyi2004/TouchAnything/blob/main/LICENSE)和[随片段提供的文本](../../docs/media/samples/LICENSE-EGOTOUCH.txt)。使用时请保留许可及出处，研究引用可参考 [Zhou 等，TouchAnything，2026](https://arxiv.org/abs/2605.13083)。

| 片段 | 上游任务 | 原片帧数 | 原片时长 |
| --- | --- | ---: | ---: |
| [905](../../docs/media/samples/ego.mp4) | Home/put misc items into cabinet | 353 | 11.77 秒 |
| [1096，节选](../../docs/media/cases/microwave.mp4) | Home/use microwave | 328 | 10.93 秒 |

原视频均为 H.264、640 × 480、30 fps。每条记录的任务名、帧数与动作标记取自[固定版本的任务索引](https://huggingface.co/datasets/easyminnn/egotouch-lerobot/blob/4d1b2671674b14a7df346724c4533666ca3ad69b/meta/episodes.jsonl)。两个片段的上游标记均为 `has_action=false`。此处只取胸前视频和任务文本，不读取触觉、手部姿态或其他视角。相机记为 `cam_aux_0`，`camera_mount` 为 `chest`，输出没有机械臂状态和动作字段，也没有动作空间。关节运动学、指令响应和夹爪对齐检查均不适用。

## 核对与复现

从项目根目录运行。首条命令下载两段完整视频，第二条离线核对两个视频的 SHA-256 和同名 JSON，测试还会完整解码视频并检查时间轴。

```sh
.venv/bin/python -m scripts.fetch_ego
.venv/bin/python -m scripts.fetch_ego --verify-only
.venv/bin/python -m pytest -q tests/test_ego.py
```

若需重新取样，运行 `.venv/bin/python -m scripts.fetch_ego --output sources/ego-replay`。通过 `--mirror` 可使用 hf-mirror.com，脚本默认访问 Hugging Face。两种方式都固定同一个提交，并用 Git LFS 公布的文件 SHA-256 验证下载。现有文件不匹配时会报错并保留原文件。

## 读取自有 MP4

每个 MP4 表示独立的一段操作。传目录会递归查找全部 MP4，传文件只读该片段。目录中若存在多路相机，需事先选出目标视角。此入口不会将多路同步视频或拼接多段操作的长视频自动分组。

```python
from pathlib import Path
from pyramid.ego import load

for episode in load(Path("sources/ego")):
    print(episode.key, episode.task, len(episode.timestamps), episode.videos)
```

例如，`prepare.mp4` 可以单独读取，也可在旁边放置 `prepare.json`。

```json
{
  "dataset": "my_ego",
  "key": "prepare_001",
  "camera_mount": "head",
  "task": "将物品放入柜子",
  "fps": 30
}
```

- 没有任务文本时保留空字符串。没有授权信息时许可留空。可额外填写 `source`、`url`、`license`、`length` 和 `sha256`。声明帧数或文件摘要后，会在读取时核对。
- 默认逐帧读取 MP4 的显示时间。若已有独立传感器时钟，可以添加 `timestamps` 数组，每帧对应一个以秒为单位的有限数值。时间轴从首帧归零，保留原始间隔与起点 `time_origin_seconds`。额外声明的 `fps` 作为标称帧率使用，实测值保存在 `video_fps`。
- `camera_mount` 为 `chest` 时选择 `cam_aux_0`。其他情况用 `cam_head_0` 作为主视角槽位。没有填写安装位置时记录 `unspecified`，不据此推断外参。
- `dataset` 和 `key` 使用英文字母、数字、下划线、连字符和点，首字符须为英文字母、数字或下划线，最长 120 字符。同一数据集的 `key` 必须唯一。未指定时会从路径生成。

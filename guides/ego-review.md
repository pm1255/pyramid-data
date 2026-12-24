# EgoTouch 905 全片标注回放

[带中文标注的 MP4](../docs/media/ego-905-review.mp4) · [不带叠加的原片](../docs/media/samples/ego.mp4) · [完整标注记录](../docs/media/ego-905/record.json) · [数据文件包](../docs/media/ego-905/package.zip)

[![第 144 帧，手伸进柜子，右侧显示子任务及动作窗核验结果](../docs/media/ego-905-review.jpg)](../docs/media/ego-905-review.mp4)

胸前相机以 30 Hz 记录了 353 帧。暂停在第 144 帧（4.80 秒）可看到第 2 个子任务与第 9 个动作窗。右侧原始指令译自 `Home/put misc items into cabinet`。原始指令只描述采集目标，不能证明物品最后放进了柜子。

- 灰色区间表示原始模型候选，不能当作对象级动作发布。canonical ontology 把三段写成「打开柜门」「将杂物移动到柜内」「将杂物放置在柜内」，但 RGB 未确认物体身份、位移轨迹和最终落点，因此对象级字段保持 `release=false`。F133–152 和 F152–174 两个 Motion CoT 窗只作为视觉候选保留，F199–221 规范化为 `close(cabinet_door, cabinet)`，都无法据此确定物品实际位移。
- 黄色轮廓显示蓝色区域的 OpenCV 候选掩码。只有 F0–81 有效，其余 271 帧不补画。颜色相似不代表跟踪到了指令中的物体。
- 白线表示当前帧。标注记录中相邻区间共享边界帧，播放器在共享帧显示后一个区间，最后一帧 F352 归入末段。画面可见的接触属于视觉描述。本次输入只用视频和指令，没有引入手部轨迹或触觉事件。

## Linux 重建

在仓库根目录激活 [Python 3.12 环境](quickstart.md)，安装 Pillow 和系统提供的简体中文字体。示例使用 Noto Sans CJK 字体集合的 SC 字面，若使用独立的 OTF 文件，将 `--font-index` 设为 0。视频由 PyAV 的 libx264 编码器输出，生成预览图需要 FFmpeg。

```bash
python -m pip install 'Pillow>=10'
mkdir -p evidence
python -m scripts.render_ego_review \
    --font /usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc \
    --font-index 2 --output evidence/ego-905-review.mp4
ffmpeg -nostdin -n -loglevel error -i evidence/ego-905-review.mp4 \
    -vf "select='eq(n,144)'" -frames:v 1 -q:v 2 evidence/ego-905-review.jpg
python -m pytest -q tests/test_render_ego_review.py
```

[生成器](../scripts/render_ego_review.py)直接读取发布的原片、逐帧掩码与标注 JSON，不再调用模型。它拒绝覆盖已有文件。字体、缩放库和编码器版本可能改变像素与文件摘要。[回归测试](../tests/test_render_ego_review.py)对发布的视频逐帧核对原片亮度、时钟、时间轴游标及 F144 预览。

## 来源与许可

原视频 © 2026 TouchAnything contributors，按 [MIT](../docs/media/samples/LICENSE-EGOTOUCH.txt) 提供。取自 [EgoTouch](https://huggingface.co/datasets/zhenyuxie-zhzh/EgoTouch_hdf5) 的 [easyminnn LeRobot 转换版第 905 条](https://huggingface.co/datasets/easyminnn/egotouch-lerobot/blob/4d1b2671674b14a7df346724c4533666ca3ad69b/videos/chunk-000/observation.images.main/episode_000905.mp4)。Pyramid 将[网页视频](../docs/media/samples/README.md)等比缩放，按原时序叠加轮廓和文字说明，保留所有帧。海报从叠加版第 144 帧导出。再分发视频及海报请一并保留许可和署名。

# 单相机目标检测、分割与跟踪

`pyramid.annotation.tracking.track` 输入按时间排序、尺寸相同的 RGB 图像列表，每帧形状为 H × W × 3，类型为 uint8。每个相机和每次运行使用独立的输出目录。帧索引从 0 开始。所有返回结果都带 `status="candidate"`、`verified=false`，包括使用外部检测框的情形。目标身份、遮挡及误跟踪都可能影响结果，自动发布流程不把掩码当作已确认接触。

## 读取与调用

从项目根目录、在对应的 Python 环境中执行以下示例。一次读入 6 帧可缩短模型测试时间。完整片段可移除 `islice` 的限制。

```python
from pathlib import Path
from itertools import islice
import av
from pyramid.annotation.tracking import track

video = next(Path("sources/sim").rglob("*.mp4"))
with av.open(str(video)) as clip:
    frames = [f.to_ndarray(format="rgb24") for f in islice(clip.decode(video=0), 6)]

offline = track(frames, Path("workspace/demo-color"), backend="opencv")
grounded = track(frames, Path("workspace/demo-dino"), backend="grounded_sam2",
                 model_dir=Path(".models"), query="a red cube.")
```

返回的 `resolution` 是宽、高。每条轨迹的 `seed` 包含框、帧号、标签、来源和初始评分。每条观测包含帧号、掩码外接框、评分、前景像素数和相对输出目录的 PNG 路径。框取左上包含、右下不包含的像素坐标。PNG 是原分辨率单通道图，0 表示背景，255 表示前景。缺失掩码不补框、不插值。覆盖率仅表示检出帧比例。

可以为 `seeds` 传入多个目标，例如 `[{"frame": 2, "box": [353, 252, 374, 273], "label": "红色方块"}]`。一个框对应一个独立目标。模型模式有框时跳过检测，仅加载 SAM 2，从该帧向前后独立传播。没有框时 Grounding DINO 依次尝试开头、中间、结尾，取第一个检出目标的帧，框分数阈值 0.25，文字阈值 0.20，以 0.5 的交并比去重，最多保留四个候选。建议用简短英文名词，多个物体以句点分隔。后续新进入画面的目标需另给提示框。

## 模式与评分

- `opencv` 只依赖基础环境。无框时优先在采样帧中寻找紧凑、鲜艳的连通色块，找不到时用灰度中值背景提取变化区域。再以初始颜色为基准，在上一帧框附近重新分割，通过位移、尺度和重叠程度关联。连续八帧无法匹配就停止该方向的搜索。分数是初始评分与区域一致性的乘积。相近色块、复杂纹理、相机移动和遮挡会引起误判。此模式无法核对文本语义，可能跟到静止装饰或手臂。
- `grounded_sam2` 使用本地 [Grounding DINO Tiny](https://huggingface.co/IDEA-Research/grounding-dino-tiny) 和 [SAM 2.1 Hiera Tiny](https://huggingface.co/facebook/sam2.1-hiera-tiny)。逐帧执行 [SAM 2 视频推理](https://huggingface.co/docs/transformers/v4.57.3/en/model_doc/sam2_video)，按掩码 logits 大于 0 提取前景。评分为初始框评分乘以前景 sigmoid 的均值。手动输入框没有评分时权重取 1。两种模式的分数都在 0 到 1 之间，未经过概率校准，不应跨模式直接比较。
- `auto` 仅在提供 `model_dir` 且所需模型配置存在时走模型模式，否则使用 OpenCV。指定模型模式后缺少权重、配置或依赖会明确报错。推理仅读取本地文件，不上传视频。模型优先 CUDA，其他设备使用 CPU。

## 安装和验证

使用[可选模型安装说明](automatic-annotation.md#安装可选模型)创建独立环境和下载权重。下例的模型测试使用 ALOHA 第 0 条视频。无模型时可只执行第二行。

```sh
.venv/bin/python -m scripts.fetch_sim
.venv/bin/python -m pytest -q tests/test_annotation_tracking.py
TEST_GROUNDED_SAM2=1 HF_HUB_OFFLINE=1 .venv-vision/bin/python -m pytest -q tests/test_annotation_tracking.py::test_grounded_sam2_real
```

默认权重目录是 `.models/grounding-dino-tiny` 和 `.models/sam2.1-hiera-tiny`。保留各自的处理器、分词器、配置和 safetensors 文件。当前接口按 Transformers 4.57.3 验证，升级时需重新测试流式帧缓存处理。

研究样本中的 ALOHA 片段 0 的完整 400 帧测试中，OpenCV 每帧都检出了红色区域，400 个 PNG 合计约 627 KB。模型测试对同一片段前六帧从英文查询自动起框，首帧分数约 0.789，六帧掩码均覆盖方块中心。该检查只证明示例运行和局部定位，不提供掩码真值精度、长程身份稳定性或真实接触证明。

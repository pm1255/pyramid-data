# RGB 深度实验、片段筛选与机械臂诊断

以下命令均在 Linux 服务器的仓库根目录运行。工具读取本地文件，写入独立实验目录。深度分支单独估计场景与相机，已发布的 [三机型对照](arm-study.md) 使用原来的 RGB 动作管线。这些估计结果不进入训练池。

## 从实验脚本到公开入口

| 原实验 | 当前命令或实现 | 产物 |
| --- | --- | --- |
| 深度模型下载 | [fetch_vision --depth](../scripts/fetch_vision.py) | 校验过的本地模型文件 |
| RGB 深度与多视角估计 | [e2r_rgb_depth](../scripts/e2r_rgb_depth.py) | 逐帧深度、关键帧相机和来源记录 |
| spans.py | [hand_spans](../scripts/hand_spans.py) | 双手连续可见区间 |
| excerpt.py | [prepare_clip](../scripts/export_transfer.py) | 匹配的无损 RGB 片段和手部检测数组 |
| clean_fallback.py | [e2r_rgb_clean --auto-shirt](../scripts/e2r_rgb_clean.py) | 有条件地扩张的躯干掩码、背景与变换 |
| findmount.py | [arm_diagnostics --search](../scripts/arm_diagnostics.py) | 90 个基座组合的筛选结果 |
| inspect_arms.py | [arm_diagnostics --inspect](../scripts/arm_diagnostics.py) | 接触部件、最小距离与工具跟踪误差 |

## 1. 独立的 RGB 深度实验

用 Python 3.12、Git、curl 和带 libx264 的 FFmpeg。以下命令建立单独的 Python 环境。默认优先选择 CUDA，缺少可用 GPU 时使用 CPU。已有支持服务器驱动的 PyTorch 环境时，可以沿用匹配的 torch 和 torchvision。

```sh
python3.12 -m venv .venv-depth
.venv-depth/bin/python -m pip install 'torch>=2.4' 'torchvision>=0.19' \
    'transformers==4.57.3' 'einops>=0.8' 'safetensors>=0.4' \
    'opencv-python-headless>=4.10' 'numpy>=1.26' 'omegaconf>=2.3' 'addict==2.4.0'
mkdir -p third_party evidence
git clone https://github.com/ByteDance-Seed/Depth-Anything-3.git third_party/Depth-Anything-3
git -C third_party/Depth-Anything-3 checkout 3d835ec1a5802d64a8b8b15f817a1ab54809bfe4
.venv-depth/bin/python -m scripts.fetch_vision --depth
.venv-depth/bin/python -m scripts.fetch_vision --depth --verify-only
```

[模型清单](../scripts/rgb-depth-models.json) 固定了两个仓库的版本、文件长度和摘要。模型及第三方源码采用各自上游条款，单独下载。相机网络使用 [DA3-SMALL](https://huggingface.co/depth-anything/DA3-SMALL/tree/e08cab65ca0ec38e7826075418411ab90cab4da3) 与 [Depth Anything 3 源码](https://github.com/ByteDance-Seed/Depth-Anything-3/tree/3d835ec1a5802d64a8b8b15f817a1ab54809bfe4)。单帧深度使用 [Depth Anything V2 Metric Indoor Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf/tree/8078d68a9c75a972131914f6afd0c1723be0da7f)。

下载完成后可离线运行。最小示例截取 [HiFi A](../docs/media/samples/README.md) 前三帧。该录制来自 Simple World Lab / Simple AI，采用 CC BY 4.0 许可。

```sh
ffmpeg -v error -nostdin -n -i docs/media/samples/hifi.mp4 -frames:v 3 \
    -c:v libx264 -an evidence/depth-example.mp4
.venv-depth/bin/python -m scripts.e2r_rgb_depth \
    --movie evidence/depth-example.mp4 --output evidence/depth-example --device cpu
```

- `metric.npz` 中的 `depth` 按帧存储室内米制深度预测，保留模型分辨率。重复运行会核对视频摘要、画面尺寸、帧数、帧率、模型版本和数值有效性。
- `camera.npz` 最多取 26 个关键帧，含首尾帧。`keyframes` 为原片索引，`relative` 为相对深度，`K` 对应按 `--width` 缩放后的画面，`extrinsic` 是上游网络的外参估计。相机平移量的尺度未经标定，不能直接与米制深度相乘。
- `depth.json` 记录视频与模型版本、推理设备、时间轴及预测属性。脚本将短片完整解码进内存，适合恒帧率短片。长视频可先按时间段裁剪。正式实验用新的输出目录，保留各次推理结果。

## 2. 选择双手片段与清理背景

先按 [回放环境](arm-study.md#rebuild-the-comparison) 准备基础、手部、视觉与仿真环境。将 [Humanola 007](../docs/media/transfer/README.md) 原片保存到 `evidence/007.mp4`。原始视频来自 Humanola, Inc.，许可为 CC BY 4.0。下面的处理删除声音、截取画面和手部检测，最后用背景估计填充人物区域。

```sh
.venv-hands/bin/python -m scripts.e2r_rgb_hands --input evidence/007.mp4 \
    --model .models/hand_landmarker.task --output evidence/007.npz
.venv/bin/python -m scripts.hand_spans evidence/007.npz
.venv/bin/python -m scripts.hand_spans evidence/007.npz \
    --movie evidence/007.mp4 --frames 1845 1965 --output evidence/sink
.venv-vision/bin/python -m scripts.e2r_rgb_clean --profile humanola --auto-shirt \
    --movie evidence/sink/rgb.mp4 --hands evidence/sink/hands.npz --output evidence/sink/clean
```

筛选器按长度降序返回连续区间。截取要求 30 Hz、双手全程可见且视频摘要与检测结果匹配。帧号从 0 开始，右端点不计入。示例保留 F1845–1964 共 120 帧，编码后逐像素核对。若模型输出不同，先查连续区间，避免跨越检测空缺。用其他片段得到的数字不能直接与已发布结果比较。

`--auto-shirt` 只有在每个检测关键帧均出现触及画面高度 95% 的衣物框时才扩张躯干掩码。检测缺失时保留手和腕部掩码，关闭这一步扩张。清理画面可能同时遮盖操作物体。复现发布影片时沿用[三段固定片段的参数](../docs/media/transfer/README.md#rebuild)。

## 3. 比较不同基座与接触部件

完成[三机型实验](arm-study.md#rebuild-the-comparison)后，用同一份 `input.npz` 重放已保存的机械臂关节。参数 `--robot` 可选 `Panda`、`UR5e`、`IIWA`。程序最后一行输出 JSON。

```sh
export PYTHONPATH="$PWD/third_party/ego2robot_blog"
.venv-e2r/bin/python -m scripts.arm_diagnostics --robot IIWA \
    --input evidence/rgb-work/input.npz --inspect evidence/IIWA
.venv-e2r/bin/python -m scripts.arm_diagnostics --robot IIWA \
    --input evidence/rgb-work/input.npz --search
```

`--inspect` 核对输入文件与训练文件摘要，再按已保存的臂和夹爪关节复算 MuJoCo 接触。输出中的接触次数按接触点累加，同一帧可能有多个点。工具误差按每帧左右两侧较大的值统计。此命令只检查保存的状态。相邻状态间的插值接触另见渲染目录的 `quality.json`。

`--search` 保留早期探索使用的 15 组前伸与下移距离、6 档半间距。它要求双手在每帧都可见，先取最多 24 帧对 90 种布局打分，再逐帧检查排名前八的组合。每帧代价为位置误差除以 50 毫米、角度误差除以 10 度、两倍接触点数，以及请求关节步长除以 15 度再乘 0.15 的总和。综合分为均值加 P95 再加半个最大值。此诊断不会修改默认渲染器的基座选择。仿真模型未包含现实物体接触。

## 离线测试

[基础环境](quickstart.md) 即可执行下面的测试，无需安装深度模型和仿真环境。

```sh
.venv/bin/python -m pytest -q tests/test_rgb_experiments.py tests/test_export_transfer.py
```

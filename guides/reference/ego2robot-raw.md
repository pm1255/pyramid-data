# 将已发布的第一视角视频交给 Ego2Robot

[打包程序](../../pyramid/e2r_bundle.py)导出的输入包只包含已发布子任务的 RGB 视频、文字与来源记录。打包在本机离线完成，不调用视觉模型，不上传视频。原始相机内外参、米制深度、手部三维关节、接触数据和机器人动作均未提供。后续 GPU 重建和渲染需要单独运行。

## 生成输入包

在统一平台根目录执行。默认读取 `workspace` 的当前正式发布批次，可用 `--root` 指定另一个工作区。目标目录需为空或尚未创建。下例用的是主实验中的编号，先确认该片段至少有一个已放行的子任务。

```sh
.venv/bin/python -m pyramid.e2r_bundle \
  --episode ego/egotouch/ep000905 --output workspace/egotouch-905
```

程序接口为 `bundle(video, clip, output)`，从 `pyramid.e2r_bundle` 导入。`video` 是本地 MP4 路径，`clip` 是 `scripts.gpu_report.collect()["clips"]` 中的一项，`output` 为目标目录。函数复查正式批次、已发布子任务和视频摘要，返回与 `manifest.json` 相同的字典。隔离数据、未发布标签、预览批次和不匹配的视频无法导出。

每个已发布区间独立生成一个数字目录。帧号从零开始，区间含首尾帧。相邻任务若共享边界帧，该帧在两个独立视频中各出现一次。以原第 121 至 236 帧为例，本地编号为 0 至 115，共 116 帧。时间取对应帧的呈现时间。程序以 H.264 无损编码保存 YUV420P 图像并逐帧回读核对，不包含音频或其余视频帧。

| 包内文件 | 用途 |
| --- | --- |
| `manifest.json` | 原片段 ID、批次、源摘要、原始帧区间、证据帧映射、各文件 SHA-256 |
| `0/input.mp4` | 第一段的 RGB 视频，后续片段依次使用 1、2 等目录 |
| `0/subtask_processor/subtasks.json` | 已审核的原文目标和片段内闭区间，不生成同义改写或额外细分标注 |
| `0/info.json` | 为通用 LeRobot 导出器提供任务文本 |
| `raw.yaml` | 跳过在线切分的原始视频配置，保留全部视频帧 |

EgoTouch 视频来自 [easyminnn/egotouch-lerobot 的固定版本](https://huggingface.co/datasets/easyminnn/egotouch-lerobot/tree/4d1b2671674b14a7df346724c4533666ca3ad69b)，源项目为 [TouchAnything](https://github.com/Jianyi2004/TouchAnything)。[许可文本](../../docs/media/samples/LICENSE-EGOTOUCH.txt)随公开样例提供。胸前视频未带机器人控制信号。

## 在已配置的 GPU 环境运行

按 [Ego2Robot 作者说明](https://github.com/www-Ye/ego2robot_blog/blob/244a4ee02f02b2e93e94a81f27963597e0815ce6/README_zh.md) 配置同一提交的代码、Python 3.12、CUDA 版 PyTorch、ffmpeg 和 ffprobe。包内不含模型、权重或上游代码。准备好以下本地路径及相应依赖。

- `DA3_MODEL_ROOT` 下需有 `DA3NESTED-GIANT-LARGE`，用于深度、相机运动及内参估计。
- `ANYHAND_ROOT`、`WILOR_ROOT` 和相应权重用于手部重建。此配置关闭 Dyn-HaMR。
- `SAM3_CHECKPOINT` 指向 SAM 3 模型。设置 `PROPAINTER_ROOT` 并备齐 ProPainter、RAFT 和光流补全权重。
- 使用上游自带的 Panda 模型、MuJoCo 和可用的离屏渲染环境。上游原始视频依赖按其说明安装。

在作者仓库根目录执行以下命令。将 BUNDLE 改成本机输入包的绝对路径，RESULT 改成全新的输出目录。命令在当前服务器复制各数字目录的输入文件并运行 GPU 阶段。复用旧输出可能混入上次结果。

```sh
BUNDLE=/data/pyramid-data/workspace/egotouch-905
RESULT=/data/egotouch-905-result
export EGO2ROBOT_ALLOW_REMOTE_VLM=0
export HF_HUB_OFFLINE=1
export DATA_ROOT="$BUNDLE"
export PROCESSED_DATA_ROOT="$RESULT"
for demo in "$BUNDLE"/[0-9]*; do
  python scripts/run_pipeline.py --config "$BUNDLE/raw.yaml" \
    --demo-dir "$demo" --output-dir "$RESULT/$(basename "$demo")" \
    --mode depth_pose,hand,action,smoothing,arm_segmentation,hand_inpaint,robot_inpaint || exit 1
done
```

配置和命令均省略 `subtask` 阶段。不要运行上游的联网预切分脚本。HF 离线变量只约束 Hugging Face 客户端，如需完全隔离请使用无外网的运行环境。上游的 `depth_pose` 按目录读取 MP4，子任务文本供后续导出使用。通用 `scripts/convert_to_lerobot.py` 读取 `info.json` 中的 `text`。专用 `convert_acone_to_lerobot_subtask.py` 依赖 ACone 的固定模型和运动学，不能直接用于 Panda。

配置沿用原始视频流程的 `index_only`。胸前相机会运动，因此关闭 `known_intrinsics` 和 `use_calibration_base`，使用双 Panda 虚拟场景。请勿套用固定 ACone 装置的标定。估计的几何关系、抓取轨迹、逆运动学和渲染结果需要复核，尤其要检查手部缺失、尺度漂移、碰撞及跟踪误差。已发布状态仅适用于输入区间的视觉子任务。它无法证明重建精度、真实接触或实机可执行性。

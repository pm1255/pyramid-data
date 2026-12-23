# 单目 RGB 合成双臂 Panda 视频

[原片与双 Panda 对照](../../docs/media/humanola-004-comparison.mp4) · [三机型回放](../../docs/media/humanola-004-arms.mp4) · [逐帧记录](../../docs/media/humanola-004-arms.json) · [更多场景与失败分析](../../docs/media/transfer/README.md)

## 本次输入和范围

使用 [Humanola Egocentric Sample](https://huggingface.co/datasets/humanola-inc/egocentric-sample) 的第 4 段左目视频前 250 帧，作者 Humanola，按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 使用。原片为 1920 × 1200，合成片为 768 × 480，均为 30 fps，时长 8.33 秒。左右对照片为 1536 × 480。原始视频 SHA-256 为 `cfe572a7f9ad55b08f734b5a0f7dda585857ed01ca7d72f6efbc60cc593ed095`。网页序号按当前批次排列，重新导入后可搜索 humanola-rgb。

合成程序只读 RGB 和由它生成的中间文件。运动学预览另有一条片段，使用了发布方提供的二维和三维关节。两条记录通过原始视频的摘要建立播放关联。合成程序不读取该预览片段的骨架、深度、相机或动作。

1. MediaPipe Hand Landmarker 检出双手各 21 点，按手腕轨迹修正首 3 帧左右身份。250 帧全部有两只手。任一帧缺手则拒绝整段双臂合成。
2. Grounding DINO Tiny、腕带位置、手部关键点和颜色区域生成遮罩。用 SIFT 将静态背景对齐，取多帧中值，再补全所有视角都不可见的区域。遮罩覆盖画面约 18.6%，其中约 75.0% 的像素需要空间补全。刀具、胡萝卜和遮挡边缘可能有残影或缺失。
3. 假设水平视场 94°，相机正对近似水平的操作面。由手掌表观大小估计腕部深度，以二维配准估计相机平移、滚转和远近。单目尺度不唯一，桌面模型无法表达逐像素真实遮挡。世界坐标采用 x 前、y 左、z 上，末端姿态采用 xyzw。
4. [Qwen Ego2Robot 固定版本](https://github.com/www-Ye/ego2robot_blog/tree/244a4ee02f02b2e93e94a81f27963597e0815ce6) 的 ActionProcessor、SmoothingProcessor 将手部关键点转换为双臂目标和夹爪动作。使用作者的 Panda 模型、MuJoCo 逆运动学、RobotInpaintProcessor 与 TrainingDataSequence，另加首帧预热、固定底座搜索、关节步长限制与接触法线雅可比修正。保留平滑后的目标和夹爪指令。默认用 CPU 深度缓冲绘制机械臂网格。这里替换了官方方案的手部、深度和背景重建组件。
5. 整段留在隔离区，训练开关为 false。场景物体来自视频和补全结果，未建模物体动力学、工具受力、真实场景碰撞或真实相机标定。不得直接下发关节数据。

## 检查结果

| 项目 | 实测 |
| --- | --- |
| 原片、去手背景、机器人视频、左右对照片 | 逐帧解码各 250 帧，无跳帧，显示时间戳误差不超过 1 ms |
| 动作映射 | 250 个状态、249 对连续动作。最后一帧没有下一帧动作 |
| 离散仿真检查 | 位置偏差 ≤ 50 mm，角误差 ≤ 10°，单关节步长 ≤ 15°，无跨臂接触，250 帧通过 |
| 更细的碰撞复核 | 249 对相邻帧各取 9 个内部线性插值点，共 2,241 点，包含手指。该批次未检测到臂间接触及自碰 |
| 跟踪偏差 | 每帧取两臂较大值，P95 为 5.24 mm，最大 14.54 mm。源帧 28 至 36 的 9 帧超过网页 10 mm 提醒线 |
| 失败样例 | [EgoTouch 905](../../docs/media/samples/ego.mp4) F121–236，黑手套 116 帧无可靠双手检出，未生成动作或合成片 |

误差衡量仿真末端对推断目标的跟踪。离散帧及插值点的碰撞复核不保证连续运动安全。使用更严格的网页提醒线可定位执行偏差，该线不覆盖上游有效标记。工作台中的「下一个异常区间」可跳至 F28。独立的[实验性深度估计](../experiments.md)没有参与这项实测。

## 复跑

先按[多机型实验的环境说明](../arm-study.md#rebuild-the-comparison)准备平台、模型、上游代码、四个 Python 环境、FFmpeg 和 `evidence/hands/demo.mp4`。下面仅运行 Panda，无需下载运行缓存。工作目录和输出目录请使用新路径。

```sh
.venv/bin/python -m scripts.run_rgb_robot \
  --movie evidence/hands/demo.mp4 \
  --output workspace/rgb-replay --work workspace/rgb-intermediates
```

[运行入口](../../scripts/run_rgb_robot.py)分别使用 `.venv-hands`、`.venv-vision`、`.venv-e2r`，读取 `.models/hand_landmarker.task` 和 `.models/grounding-dino-tiny`。模型由 [MediaPipe](https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task) 和 [Grounding DINO](https://huggingface.co/IDEA-Research/grounding-dino-tiny) 提供。若自行保留了匹配的 `evidence/rgb-inference/humanola/hands.npz` 及 `evidence/rgb-inference/cache/humanola.json`，可加 `--cache` 跳过手部和检测框推断。脚本按 Humanola 桌面操作场景适配，要求恒定帧率、16∶10 构图、双手连续可见及可检出的腕带。其他场景需适配遮罩和几何模型。

结果中的 `rgb_source.json` 包含输入和合成视频摘要。将输出目录放进 `inbox/ego2robot/` 再执行 `.venv/bin/python -B -m pyramid.ego2robot` 即可刷新列表。只有已入库原片的摘要一致且源帧映射有效时才并排播放。所有输入输出均保存在本机。

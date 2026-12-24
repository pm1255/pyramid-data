# Ego2Robot 动作回放

[Ego2Robot 工作区代码](../../pyramid/ego2robot.py) · [RGB 合成](ego2robot-rgb.md) · [导入与隔离规则](ego2robot-import.md) · [三种机械臂对比](../arm-study.md)

在 Linux 服务器上[启动平台](README.md)，通过 SSH 转发访问服务，在顶部导航进入「Ego2Robot」。工作台依赖 HTTP 服务提供运动学和分段视频。选择「同步数据」前请准备输入文件及运动学环境。操作在服务器上完成，浏览器无需安装机器人仿真环境。

## 回放示例

| 输入 | 可检查的内容 |
|---|---|
| [单目 RGB 合成](../../docs/media/humanola-004-comparison.mp4) | 原片和双臂 Panda 视频同步对照。手部标注未参与该项推断。 |
| [切胡萝卜](../data-sources.md#humanola-replay) | 另一条流程用发布方的三维手部跟踪计算目标，图像骨架使用其二维关键点。 |
| [从微波炉取出餐盒](../../docs/media/samples/hifi.mp4) | 对照 HiFi-UMI 末端实测值、夹爪角度和已发布的测量。点击子任务或 Motion CoT 的区间可定位原片与三维画面。 |
| [将物品放入柜子](../../docs/media/samples/ego.mp4) | EgoTouch 没有三维手部轨迹。F0–352 只提供 RGB 候选，F121–236 的原始模型记录不能证明物体身份或最终落点，canonical release 保持为 0。下载 GPU 输入包时可检查帧映射、配置和来源。 |

示例来自不同的处理批次。自己运行时工作区只会列出实际导入和验证的记录。通过 JSON 中的 `clip.id` 识别原片，列表序号会随数据变化。空格播放或暂停，左右方向键逐帧移动，也可以点击曲线跳转。「下一个异常区间」定位橙色标记。左臂青绿色，右臂橙色。拖动三维图旋转，滚轮缩放，点击「轨迹」切换路径显示。

## 数据接入

1. 已有正式标注批次时，工作台读取 `workspace/annotations/current.json` 指向的结果。复用平台的源校验、已发布 JSONL 和视频哈希，只有有视频及目标证据的片段进入回放。仅包含数值的 UMI 轨迹仍可在主平台查看。仿真隔离样例只展示原片。
2. 已经完成人手重建的片段按关键点顺序放入下列目录。每个文件夹代表一个片段。使用 ViTRA 顺序时选 `inbox/ego2robot-vitra`，使用 EgoDex 的 MANO 21 点顺序时选 `inbox/ego2robot-egodex`。文件来自 [上游 HandSequence](https://github.com/www-Ye/ego2robot_blog/blob/244a4ee02f02b2e93e94a81f27963597e0815ce6/ego2robot/processors/ego2robot_data.py) 和相机外参。

```text
inbox/ego2robot-vitra/example/
  video_L.mp4
  cam_extrinsics.npz
  hand_processor/hand_data_left.npz
  hand_processor/hand_data_right.npz
```

两手都需包含从 0 连续递增的 `frame_indices`、全段有效的 `hand_detected` 和相机系米制 `kpts_3d[T,21,3]`。ViTRA 为腕、拇、食、中、无名、小，EgoDex 为腕、食、中、无名、小、拇。后者先重排。相机参数由 `R_w2c` 和 `t_w2c` 给出。共同恢复至世界系，再转入首帧相机静态参考系。−Y 仅作为画面上方。当前不插值缺手帧，不将未经像素校验的手部点叠到画面。

3. 上游渲染结束后，把同一片段的 `training_data_*.npz`、`video_overlay_*.mp4` 及原始帧映射放在 `inbox/ego2robot/片段名/`。查看 [导入与隔离规则](ego2robot-import.md)。平台支持回读合成视频、轨迹和有效掩码。当前验证使用上游数据类生成的测试文件，尚无完整上游 GPU 渲染实录用于比对。
4. 点击「同步数据」。页面使用受限的本机接口，重新读取数据并运行本地运动学计算，不会启动远程 GPU、联网调用大模型或上传视频。每次成功同步都会生成独立快照，位置为 `workspace/.work/ego2robot/<批次>/`。只有当前清单列出的文件可以通过浏览器读取。失败时原快照可继续使用。源数据和标注清单保持原样。

## 运行的算法

参考 [Ego2Robot 论文](https://arxiv.org/abs/2608.02580) 及[作者代码 244a4ee](https://github.com/www-Ye/ego2robot_blog/tree/244a4ee02f02b2e93e94a81f27963597e0815ce6)。运动学预览执行以下步骤。

- [e2r_motion.py](../../pyramid/e2r_motion.py) 调用上游 ActionProcessor 的抓取中心和夹爪坐标系方法，虚拟指尖由 0.7 食指和 0.3 中指加权，与拇指共同确定夹爪。接近闭合或方向退化时，上游可能沿用前一帧姿态。已有末端位姿的 UMI 跳过人手转换。
- 平移和开度调用 SmoothingProcessor 的 Savitzky–Golay 平滑，姿态用高斯加权 SLERP。图表显示输入抓距或 UMI 角度，速度使用平滑目标的位置差分。Panda 的人手目标宽度限于 0–80 mm。HiFi-UMI 缺少角度到开口宽度的标定，保留原始弧度，预览夹爪固定为 40 mm。
- [e2r_worker.py](../../pyramid/e2r_worker.py) 用作者的双臂 Panda 模型、MuJoCo 和 Mink 逐帧求解逆运动学。使用作者机器人的运动学分支，关闭服务端画面渲染，在浏览器通过 [WebGL](../../frontend/e2r_scene.js) 显示实际关节姿态和 MJCF 网格，低配置设备使用关节几何图。Panda 资源沿用[上游模型的许可](https://github.com/www-Ye/ego2robot_blog/blob/244a4ee02f02b2e93e94a81f27963597e0815ce6/ego2robot/robot/xml/panda/LICENSE)。
- 每个片段只使用一个共享刚体变换。虚拟安装参数在本批样例上选择，人手预览绕竖直轴偏转 −80° 并将包围盒中心平移至 (0.405, 0, 0.335) 米。UMI 依照平均指尖方向旋转至正前方，中心置于 (0.19, 0, 0.415) 米。两臂间距离和轨迹尺度保持原样。人手间横向基线或抓取方向退化时可能无法构建。
- 原始 RGB 可用[已放行区间的 GPU 输入包](ego2robot-raw.md)衔接上游完整模型。下表仅涵盖已有轨迹的运动学预览。Pyramid 另有[从纯视频估计动作、修复背景和重新渲染的实测](ego2robot-rgb.md)。

## 运动学预览的质检结果

首轮预览的 9 个片段包括 1 段 Humanola、5 段 HiFi-UMI、2 段 EgoTouch 和 1 段隔离的 ALOHA 仿真录像。6 段有三维输出，合计 2,181 帧。下表 P95 先取同一帧两臂中较大的位置误差，再按帧求第 95 百分位。每帧任一臂的位置跟踪偏差超过 10 mm 或朝向偏差超过 10° 计一次超限。阈值由本工作台选定。跨臂几何接触按帧计数，不能由此判定任务成功或物体接触。

| 片段 | 帧数 | 位置 P95（mm） | 位置峰值（mm） | 超限帧 | 双臂碰撞帧 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 切胡萝卜 | 250 | 0.252 | 0.294 | 0 | 23 |
| 从微波炉取出餐盒 | 453 | 1.143 | 2.246 | 0 | 199 |
| 更换并打开纸巾盒 | 304 | 33.777 | 88.721 | 20 | 0 |
| 卷起毛巾 | 437 | 0.290 | 33.505 | 8 | 0 |
| 拿起桌上的餐盒 | 273 | 1.044 | 1.061 | 0 | 0 |
| 推回洗涤剂抽屉 | 464 | 2.187 | 37.603 | 21 | 0 |

共 271 个不同告警帧。这里测量的是仿真末端与所设目标的距离。没有评估原始手部跟踪的绝对精度，场景中未放置真实物体碰撞模型，也未进行真机标定或动力学验证。所有导出均为 `trainable=false`。请勿直接将关节数据下发给机器人。

「导出数据」提供单条 JSON。轨迹按左、右排列，`pose` 与 `smooth_pose` 为源系下的 xyz 和 xyzw。`world_to_preview`、`tool_to_site` 用于重现几何映射，`target` 和 `actual` 位于虚拟场景，`joints` 为两臂各七关节弧度，`errors` 逐侧记录毫米与度，`contacts` 记录跨臂接触对数。回流合成视频的有效标志和关节保留在 `signals`。

## 准备运动学环境

以下命令需要 Git、FFmpeg、Python 3.12 和主平台环境。先[建立一个当前批次](automatic-annotation.md#在-linux-服务器上运行)。若已有对应版本的上游仓库和环境，跳过前四行。

```sh
git clone https://github.com/www-Ye/ego2robot_blog.git third_party/ego2robot_blog
git -C third_party/ego2robot_blog checkout --detach 244a4ee02f02b2e93e94a81f27963597e0815ce6
python3.12 -m venv .venv-e2r
.venv-e2r/bin/python -m pip install -r requirements-e2r.lock
.venv/bin/python -m scripts.fetch_e2r_hands
.venv/bin/python -B -m pyramid.ego2robot
.venv/bin/python -B -m pyramid serve --port 8741
```

已有样例可以用 `.venv/bin/python -m scripts.fetch_e2r_hands --verify-only` 复验。主环境测试运行 `.venv/bin/python -B -m pytest -q -W error`。专用依赖与上游对照测试运行以下命令。

```sh
PYTHONPATH=third_party/ego2robot_blog .venv-e2r/bin/python -B -m pytest -q tests/test_e2r_motion.py tests/test_e2r_worker.py tests/test_e2r_bundle.py
```

[Humanola, Egocentric Hand-Pose Dataset — Sample Delivery](https://huggingface.co/datasets/humanola-inc/egocentric-sample) 采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。本地示例截取第 4 号片段左目视频前 250 帧，提取双手原始世界坐标、像素关键点和相机参数，用于重定向与可视化。逐帧时间戳一致，三维重投影与发布方二维跟踪的中位偏差约 3.99 像素。获取脚本在 `evidence/hands/demo.json` 保存处理记录。见[数据来源和版本](../data-sources.md)与[获取脚本](../../scripts/fetch_e2r_hands.py)。

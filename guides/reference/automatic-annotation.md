# Pyramid 双层自动标注

[配置选项](../../pyramid/annotation/config.py) · [标注主程序](../../pyramid/annotation/driver.py) · [调研依据](annotation_research.md) · [四卡标注与断线恢复](gpu-annotation.md)

转换和源质检结束后，标注器从已落盘的片段读取原始时间轴、同步视频、有效位和坐标说明。标注与训练清单独立版本化，源片段保持只读。整个过程不需要人工精标、派单或逐条批准。

## 在 Linux 服务器上运行

先按[开发手册](README.md)在项目根目录创建环境。下例使用公开的仿真片段演示转换、质检和自动标注，关闭模型推理。这个样例的夹爪超出范围，预期在隔离清单中看到该片段。若需查看已放行的测量，请用[数值轨迹](umi.md#原生分片验收)或[合成演示](../quickstart.md)。

```bash
.venv/bin/python -m scripts.fetch_sim
.venv/bin/python -m pyramid run --input sim sources/sim --annotate --config configs/offline.json
.venv/bin/python -m pyramid verify-annotations
.venv/bin/python -m pyramid serve --annotate --config configs/offline.json
```

连接平台后，从「自动标注」选择数据批次。设置 `serve --annotate` 时，新导入会在重新转换和质检后启动后台标注。运行期间仍可浏览上一次结果。点击片段、切换运动窗口可同步定位源视频和候选掩码。导入和标注共用写入锁。

下面的命令可按需独立使用。选择带视觉模型的配置前，先准备相应模型和服务。合并去重需要工作区同时具有当前批次和 HiFi 分片批次。相同数据只需合并一次。

```bash
# 复用已有转换结果
.venv/bin/python -m pyramid annotate --source current --config configs/compact.json
.venv/bin/python -m pyramid merge
.venv/bin/python -m pyramid annotate --source merged --config configs/compact.json

# 按当前规则复核上次结果，生成新批次，无需模型服务
.venv/bin/python -m pyramid recheck-annotations
.venv/bin/python -m pyramid verify-annotations

# 全模型跟踪一条片段，需要已有同名的仿真数据
.venv-vision/bin/python -m pyramid annotate --config configs/full.json \
  --only sim/aloha_sim_transfer_cube_human/ep000000

# 在完整 HiFi 分片上仅运行轨迹与轻量视觉算子
.venv/bin/python -m pyramid annotate --source hifi-part --config configs/offline.json --limit 10
```

`--source` 可选 `current`、`hifi-part`、`merged`。用 `--only` 重复指定片段 ID，或用 `--limit` 限制条数。每次执行都会创建新标注批次，包括只跑一条的情况。需要长期引用结果时请使用看板的「固定批次」。在自定义工作区运行时给每条命令传相同的 `--output`。配置中的模型和证据目录相对于启动命令所在目录解析。

## 模式与模型

| 配置 | 语言标注与核验 | 候选边界 | 检测与跟踪 |
|---|---|---|---|
| [offline](../../configs/offline.json) | 关闭，未知字段留空 | 轨迹、光流、画面变化 | OpenCV |
| [desktop](../../configs/desktop.json) | 有本机模型时启用 | 加 VAGA-ABD | OpenCV |
| [compact](../../configs/compact.json) | 要求本机模型可用，受限动作词表 | 加 VAGA-ABD | OpenCV |
| [local](../../configs/local.json) | 要求本机模型可用，自由动词短语 | 加 VAGA-ABD | OpenCV |
| [full](../../configs/full.json) | 要求本机模型可用 | 加 VAGA-ABD | Grounding DINO + SAM 2.1 Video |

desktop、compact 和 full 配置每次最多看 5 个运动窗口，限制左右手动作为预设的动作原语，物体关系和期望变化保留自由文本。可用 `group_windows` 设置上下文窗口数（1 到 10），`action_vocabulary` 控制动作词表。优先使用受限词表时，少见动作可能被标为未知。

不提供配置时自动探测本机语言模型，并使用轻量视觉算子。显式配置 VAGA 或神经网络跟踪时，缺失必需的依赖、权重或主视角会留下失败记录。每条视频的累计解码上限为 3.2 亿像素，可通过 `max_pixels` 调整。视频在单条处理期间常驻内存。高分辨率长视频和多视角片段应根据内存缩短采集分段。

语言默认使用 [Qwen3-VL 2B Instruct](https://ollama.com/library/qwen3-vl:2b-instruct)，走 [Ollama 结构化输出](https://docs.ollama.com/capabilities/structured-outputs)。`endpoint` 可改为本地 OpenAI 兼容的 `http://127.0.0.1:端口/v1/chat/completions`。服务端须支持多图和 JSON Schema。禁止在配置中填写远程服务。默认生成和核验采用同一个模型的两次独立请求，核验时重新抽取更密的画面。它们可能有相同偏差，不能把通过率当准确率。需要不同验证器时分别设置 `judge_model` 和 `judge_endpoint`。模型输出额度耗尽、异常 JSON、字段缺失均按失败处理。

### 安装可选模型

基础环境足以运行 `offline`。使用 `compact`、`desktop`、`local`、`full` 前，给独立的 `.venv-vision` 安装与服务器匹配的 PyTorch、torchvision 及视觉依赖。在项目根目录执行。下列安装示例采用 pip 默认提供的 PyTorch 构建，使用特定 CUDA 构建时请替换第二行。

```bash
python3.12 -m venv .venv-vision
.venv-vision/bin/python -m pip install torch torchvision
.venv-vision/bin/python -m pip install -r requirements-gpu.txt
.venv/bin/python -m scripts.fetch_vision
.venv/bin/python -m scripts.fetch_vision --verify-only
```

使用上述四个配置的默认语言模型时，另行安装 Ollama，先在一个终端运行 [`bash scripts/local_vision.sh`](../../scripts/local_vision.sh)。在同一主机的另一个终端执行下列命令，检查服务返回的模型列表。需要 4B 生成与 8B 核验时，改走[四卡分段和标注](gpu-annotation.md)，无需 Ollama。

```bash
OLLAMA_HOST=127.0.0.1:11563 ollama pull qwen3-vl:2b-instruct
curl --noproxy '*' -fsS http://127.0.0.1:11563/api/tags
```

[下载脚本](../../scripts/fetch_vision.py)按[固定文件清单](../../scripts/vision-models.json)校验大小、权重 SHA-256 和配置文件 Git 对象摘要。Ollama 由本地服务管理权重。模型、证据、工作区不进入源码目录的版本跟踪。

## 标注和质检逻辑

1. **读取与校验**。每个片段先通过存储层回读和摘要检查，核对源清单、质检结果、片段 ID、帧数和视频 PTS。保留原始帧号与秒。运动段 `[start,end)` 覆盖 start 至 end−1 的动作，末端读数和子目标图取状态 end。
2. **P0 运动原语**。[motion.py](../../pyramid/annotation/motion.py)根据观测状态获得左右手或单臂位移、相对旋转、夹爪变化、停顿与转向。用可复算数值生成中文描述。HiFi 等已标定 UMI 使用首个有效右手位姿为锚点，原生轴未统一时不导出跨片段空间监督。关节量仅在单位已确认时发布。详见[运动阈值与边界](annotation-motion.md)。
3. **P0 时间切分**。将动作事件、光流、VAGA-ABD 和可用的传感器接触事件按真实时间融合。强制保留有效性断点。按 `window_seconds` 细分动作，默认约一秒。详见[视觉边界](annotation-vision.md)。
4. **P0 Subtask 与 Motion CoT**。[language.py](../../pyramid/annotation/language.py)每次最多看 10 个候选窗口，按连续阶段输出目标、物体、完成条件、实际结果。父任务内每次最多生成 5 个运动段的起始关系、左右手动作、意图、配合和视觉接触状态。数值取自轨迹。无视频时不根据任务指令补写操作过程。未核验子任务保留占位区间，方便追溯。
5. **P0 自动核验**。单独的视觉请求检查目标、动作方向、手别、接触和完成结果。冲突时只重跑有问题的运动窗口，保留父任务上下文。父目标若在一个分组中持续被否定，整个父任务的语义隔离。结果不确定时可保留目标，成功状态降为未知。默认最多重试两次，desktop 配置一次。[质量规则](../../pyramid/annotation/quality.py)另行检查时间包含、有效位、方向与原始端点，量化监督可独立放行。文本检查会拒绝循环复述、只写手别和双手均不可见的动作。连续已核验区间如果目标相同但给出的操作对象不同，保留阶段目标和证据帧，屏蔽对象、完成条件、结果和依赖该对象的动作语义。原始判断可在详情的「模型提议与核验记录」查看。
6. **P1 空间证据**。[检测与跟踪](annotation-tracking.md)按视角记录带帧号的框和掩码。OpenCV 提供色块或运动候选。增强配置使用文本引导的 Grounding DINO 起框、SAM 2.1 双向跟踪。掩码缺失时保留缺口。检测结果始终是候选。可在全模型配置里设 `query`，如 `a red cube. a container.`。
7. **P1 接触和抓取位姿**。[geometry.py](../../pyramid/annotation/geometry.py)使用有效夹爪闭合区间和同步的末端状态。支持外部工具尖端像素或带工具偏移的针孔投影。只有同一帧掩码上距投影不超过 6 像素的前景点可作为二维候选。触觉或仿真接触事件可独立确认接触。相同手别在闭合期间发生传感器接触且位姿有效时，另存候选抓取位姿，含米制位置、xyzw 四元数和弧度旋转向量。抓取成功仍需其他证据。
8. **P1 子目标图**。按视角保存各子任务末端的真实图像。仅有源质检通过、目标和完成结果均核验为成功时，目标图才进入训练清单。

这套实现借鉴 HALO、EgoLAP、VAGA、RoboInter 的标注思路。其中 VAGA 使用官方推理程序和权重。其他部分由本项目按现有数据契约实现。单个任务有可能跨越 10 段的上下文边界，较长示范可能被拆成多个子任务。视觉语义、接触和子目标图均为离线监督。训练时需避免把未来帧作为策略当前时刻的输入。

## 接入同步视频、标定和传感器

不需要修改原转换文件。在配置的 `evidence` 目录下按 `<kind>/<dataset>/<key>.json` 放置数据采集器生成的同步记录。缺失时跳过相关字段。以下仅说明文件结构，帧号、矩阵与数值是示例，不能直接用于真实设备。

```json
{
  "episode_id": "umi/example/demo01",
  "data_sha256": "替换为对应片段帧表的 SHA-256",
  "reference_frame": "episode_right_anchor",
  "cameras": {
    "main": {"file": "video/demo01.mp4", "sha256": "替换为同步视频的 SHA-256"}
  },
  "query": "a red cube.",
  "calibration": {
    "main": {
      "reference_frame": "episode_right_anchor",
      "resolution": [640, 480],
      "K": [[520,0,320],[0,520,240],[0,0,1]],
      "camera_from_reference": [[1,0,0,0],[0,1,0,0],[0,0,1,1],[0,0,0,1]],
      "tip_offsets_m": {"right":[0,0,0.08]}
    }
  },
  "contacts": [
    {"frame":37, "side":"right", "source":"tactile", "object_id":"cube", "point_m":[0.2,0.1,0.03]}
  ]
}
```

- `data_sha256` 取自转换片段的 `checksums.json` 中 `data/chunk-000/file-000.parquet`，或上次标注记录的同名字段。外部视频路径相对证据根目录，帧数须一致，PTS 误差限半帧。原有视频无需重复提供。
- 内参指已去畸变图像，分辨率为宽、高。外参是从参考系到相机系的右手刚体矩阵。当前外参只支持固定变换。移动相机可由采集端计算逐帧像素，用 `tip_pixels.main.right` 下以帧号字符串为键的 `[u,v]` 提供。只有关节信号时，可传 `eef_poses_m_xyzw.right` 等逐帧数组，每项为七个数或 null。相机、轨迹和工具的标定可信度来自采集端。
- `contacts` 仅接受 `tactile` 和 `simulator`。手别按数据为 `single` 或 `left`、`right`。三维接触点只能来自明确的 `point_m` 和参考系，不用二维像素反推深度。原始视频和外部证据应保留，便于重跑。

## 导出与复验

需要更新界面时运行 `.venv/bin/python -B -m pyramid verify-annotations --render-reports`，只重建网页，不再调用视觉模型。`recheck-annotations` 校验上一批源文件与产物，按现行规则重新判断可发布字段，继承生成模型版本和推理记录，另存父批次指针、复验耗时和规则代码摘要。它不会重新推理或补充缺失模态。每次标注写到 `workspace/annotations/runs/<token>/`。成功发布前在 `.work/` 中构建。源清单没变时可反复运行。不同输入、配置和模型版本以各批次的 `summary.json` 为准。详情文件 `units/<片段ID>/record.json` 含轨迹、证据、推理请求的模型与提示摘要、模型结构化答复及拒绝理由。详情里的候选不等于已发布标签。

| JSONL 文件 | 内容 |
|---|---|
| `all`、`accepted`、`quarantine` | 已生成记录、至少有一类有效监督的片段、源质检受限或无可用字段或处理错误的片段 |
| `measurements` | 通过原始轨迹复算的动作，含区间和定量中文描述 |
| `subtasks` | 通过目标核验的阶段及其完成状态，可为未知 |
| `motion_cot` | 父任务核验通过且当前动作通过的语义字段，按片段 ID 和运动 ID 与测量关联 |
| `goals` | 经成功判定放行的目标图，以批次目录、行内 path、images 中的相对路径依次拼接 |
| `contacts` | 源质检通过、状态有效的传感器接触，缺少三维接触点时不补造 |
| `spatial_candidates` | 诊断专用，含跟踪、闭合和抓取候选，均标为 publish=false，禁止当作确认接触 |

S 表示两层语义和运动测量完整，A 表示含可发布子任务，B 表示有运动测量，C 表示仅有传感器接触，D 表示证据不足，E 表示受源质检限制。分级代表可用字段，不表示准确率或成功率。禁止把 review 和 fail 的诊断标签拼进训练清单。命令行有片段级执行异常时返回 2，必需模型模式下有通过源质检的视频未能产生核验子任务时返回 1。

## 回归测试

```bash
.venv/bin/python -B -m pytest -q -W error
HF_HUB_OFFLINE=1 TEST_GROUNDED_SAM2=1 TEST_ANNOTATION_STACK=1 \
  .venv-vision/bin/python -B -m pytest -q tests/test_annotation_stack.py \
  tests/test_annotation_tracking.py::test_grounded_sam2_real
```

常规测试用合成数据检查转换回读、原始轨迹回算、时间轴、局部重跑、拒绝、离线降级、校验表损坏、相机几何和接口互斥。可选联测需要先执行 `python -m scripts.fetch_sim`，并准备对应的本地服务与权重，使用 ALOHA 短片段检查模型接口。它们都不替代有参考答案的数据集评测。

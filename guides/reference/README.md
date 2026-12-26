# Pyramid 开发手册

[项目主页](https://pm1255.github.io/pyramid-data/?lang=zh) · [技术博客](https://pm1255.github.io/pyramid-data/method.html?lang=zh) · [数据来源与许可](../data-sources.md) · [主实验方法](../method.md) · [English quickstart](../quickstart.md)

Pyramid 以片段 ID 和原始帧号连接四个工作区。转换后先回读磁盘文件，按类型检查。自动标注逐字段保留可核验的证据。分析模块按当前训练目标另选候选集。Ego2Robot 单独存放估计动作和回放，合成结果的默认训练权重为零。

## 在 Linux 服务器上试跑

从仓库根目录运行，示例使用 Bash、Python 3.12 及其 venv 模块。CPU 演示生成 13 条合成轨迹，其中一条有人为加入的位置突变。预期 12 条通过源质检，1 条待复核。安装依赖后不需要联网、GPU、模型或原始数据集。视频和视觉模型实验另需 FFmpeg、curl、Git 和相应权重。

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m scripts.demo_release
.venv/bin/python -m pyramid verify-annotations --output demo-output
.venv/bin/python -m pyramid serve --output demo-output --config configs/offline.json
```

在客户端用自己的 SSH 主机别名替换 `gpu-server`，另开终端执行 `ssh -N -L 127.0.0.1:8741:127.0.0.1:8741 gpu-server`，浏览器访问 `http://127.0.0.1:8741/`。服务仅监听服务器回环地址。若改端口，请同时修改 `--port`、转发两端和浏览器地址。演示目录必须为新目录。重新生成可用 `--output demo-output-2`，后续各条命令使用相同的输出路径。

处理实测数据时，下文默认输出根目录为 `workspace`。例子按输入分开写，运行新的 `pyramid run` 会切换当前批次。希望在同一批次处理多个来源时，先分别准备输入，再合并为一条命令。

```bash
.venv/bin/python -m scripts.fetch_ego
.venv/bin/python -m scripts.fetch_sim
.venv/bin/python -m scripts.fetch_robot
.venv/bin/python -m pyramid run --input ego sources/ego --input sim sources/sim \
    --input robot sources/robot --annotate --config configs/offline.json
.venv/bin/python -m pyramid verify-annotations
```

示例中的纯视频和受限关节记录可能没有可发布的动作字段。需要在真实轨迹上试训时，请按 [HiFi 分片验收](umi.md#原生分片验收)加入对齐的双手轨迹，合并并重新标注，再运行 [分析与采样](analysis.md)。研究样本还使用中间导出的 UMI 数值文件及额外视频，运行以上几条命令只会统计实际下载的输入。

## 从运行结果定位问题

[格式报告字段与复现实验](../format-checks.md) · [Linux 服务器集成测试](../../scripts/check_server.sh)

[格式检查](../../pyramid/contract.py)面向平台写出的单片段运动数据，逐组核对目录结构、元信息、帧表、统计量、任务表、片段表、任务引用、相机、关节与可选 URDF、视频和索引覆盖范围。缺少可选 URDF 时保留缺失状态。[分型质检](../../pyramid/checks.py)另外检查时间轴、运动和视频内容。纯 Ego 视频采用自身的字段检查，缺少关节或机器人动作不会触发运动格式错误。

从合成演示中取第一条已通过的记录，可以对照格式合规结果和完整质检结果。

```bash
unit=$(.venv/bin/python - <<'PY'
import json
from pathlib import Path

root = Path("demo-output")
run = root / "runs" / json.loads((root / "current.json").read_bytes())["token"]
with (run / "accepted.jsonl").open() as rows:
    print(run / json.loads(next(rows))["path"])
PY
)
.venv/bin/python -m pyramid contract --unit "$unit"
.venv/bin/python -m pyramid check --unit "$unit"
```

| 工作区 | 入口文件 | 先看什么 |
|---|---|---|
| 数据与质检 | `current.json`、`runs/<token>/manifest.jsonl` | 看源状态与 `path`。片段内查看 `quality.json`，运动数据另有 `contract.json`。 |
| 自动标注 | `annotations/current.json`、`annotations/runs/<token>/summary.json` | 检查错误、发布计数和父批次。用 `units/<id>/record.json` 对照拒绝原因与证据。 |
| 分析与配比 | `analysis/runs/<run>/summary.json` | 先核对训练池、分区和预算，再从 `draws.jsonl` 追到样本权重和运动窗口。 |
| Ego2Robot | `.work/ego2robot/current.json` | 查原视频映射、末端误差、接触和有效位。回放通过不等于真机可执行。 |

若要对照历史格式结论，可用[批量比对脚本](../../scripts/compare_contracts.py)。它只读取清单和片段文件，不写回原报告。下面的命令仅适用于已具备外部基准的工作区，请把 `BATCH` 设为真实批次目录。脚本优先读 `external-contract.json`，也兼容旧的外部 `contract.json`。只有内置报告的合成演示不满足条件，程序会拒绝自身结果与自身比对。

```bash
BATCH=workspace/runs/EXTERNAL_RUN
.venv/bin/python -m scripts.compare_contracts "$BATCH" --workspace workspace --full
```

`--full` 会额外重跑每条片段的分型质检，并对照清单里的源状态。研究批次的 1,139 条运动记录格式检查均通过。加入两条纯视频后，完整质检结果为 1,132 条通过、9 条复核，与历史清单逐条相符。由于历史格式报告中没有失败样本，还需用 [故障注入测试](../../tests/test_contract.py) 检验拦截能力。

平台也支持通过 `--qa-dir` 指向额外的受信任本地检查实现。该目录中的 Python 模块会在当前进程执行，请勿将数据目录作为插件路径。常规转换和内置检查不需要外部质检包。

## 按模块查阅

| 阶段 | 手册 |
|---|---|
| 数据接入 | [真机 SO-101](robot.md) · [仿真 ALOHA](sim.md) · [第一视角 Ego](ego.md) |
| UMI | [归档准备](../umi-preparation.md) · [统一坐标、逆变换和原生分片](umi.md) · [补齐 HiFi 主视角](hifi-video.md) |
| 标注架构 | [设计依据与字段示例](annotation_research.md) · [P0、P1 运行与发布规则](automatic-annotation.md) · [四类数据域标注](annotation-domains.md) |
| 标注算子 | [轨迹和动作原语](annotation-motion.md) · [边界融合与目标帧](annotation-vision.md) · [检测、分割和跟踪](annotation-tracking.md) |
| 视觉推理 | [Linux 四卡生成与复审](gpu-annotation.md) · [2B 对照实验](annotation-validation.md) |
| 本体转换 | [运动学预览](ego2robot.md) · [RGB 合成](ego2robot-rgb.md) · [上游输入包](ego2robot-raw.md) · [渲染结果导入](ego2robot-import.md) |
| 机器人实验 | [多机型对照](../arm-study.md) · [深度估计与诊断](../experiments.md) |
| 数据分析 | [工作台与配方](analysis.md) · [八维离散标签](analysis-tags.md) · [轨迹聚类与去重候选](analysis-trajectory.md) · [梯度、配比和留出实验](analysis-proxy.md) |

## 按使用者任务查阅

| 你要做什么 | 先看哪里 | 输入与主要参数 |
|---|---|---|
| 先确认支持哪些数据 | [使用者指南](../user-guide.md) · [数据来源](../data-sources.md) | `robot`、`umi`、`hifi`、`sim`、`ego`，通过 `--input ADAPTER PATH` 指定 |
| 接入自己的第一视角视频 | [Ego 适配器](ego.md) | MP4 + 可选同名 JSON，`camera_mount`、`task`、`fps`、`timestamps` |
| 接入 UMI 和统一坐标 | [UMI 适配器](umi.md) · [UMI 准备](../umi-preparation.md) | `manifest.json`、`source.json`，显式 profile、四元数顺序和单位 |
| 接入真机或仿真 | [真机](robot.md) · [仿真](sim.md) | LeRobot v3/v2.1 的 `meta/`、`data/`、视频和任务索引 |
| 增加深度、框、SAM 或骨架 | [监督信号与模态](modalities.md) | 显式 `unit`、`layout`、图像尺寸、时间戳和 `sha256` |
| 跑全流程并查看产物 | [使用者指南](../user-guide.md) | `--output`、`--annotate`、`--config`、`--only`、`--limit` |
| 复查一条样本 | [自动标注](automatic-annotation.md) | `verify-annotations`、`record.json`、`publication.json` |

[双臂交接的构造样例](examples/handover_example.json)和 [HiFi 轨迹的三段数值测量](examples/hifi_motion_draft.json)用于解释字段。两者都没有通过正式语义发布。后者来自 Simple World Lab / Simple AI 与贡献者的 [HiFi-UMI-2K](https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K)，按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 提取并舍入统计量。外部数据、上游代码和模型各自遵循原有使用条件。

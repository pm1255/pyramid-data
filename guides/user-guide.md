# 使用者指南

这份指南从一次真实处理任务出发说明 Pyramid 能接收什么、会产出什么，以及每一层怎样判断可以发布。它对应 Linux 服务器上的命令行入口。主页用于查看结果，指南用于复现处理。

## 先选择数据类型

每个输入目录只包含一种数据布局。一个批次可以用多个 `--input` 合并，片段 ID 会在批次内去重。

| 适配器 | 数据集类型 | 输入路径和必要文件 | 已转换信号 | 可运行层级 |
| --- | --- | --- | --- | --- |
| `umi` | UMI 手持双手或单手 | 归档目录中的 `manifest.json` 与 `*.json`，也可直接给一个 `source.json` 或 zip | EEF 位姿、夹爪、动作、有效帧、任务文本 | 格式、UMI 局部轴转换、源质检、运动测量、离散标签、配比 |
| `hifi` | HiFi-UMI-2K 原生分片 | `meta/info.json`、`meta/tasks.parquet`、`data/chunk-*/file-*.parquet` | 20 维双手 rot6d、夹爪、动作和有效标记 | rot6d→xyzw、格式、源质检、运动测量、离散标签、配比 |
| `robot` | LeRobot v3 真机 | `meta/info.json`、`meta/tasks.parquet`、`meta/episodes/*.parquet`、`data/chunk-*/file-*.parquet` | 关节位置、夹爪、动作、时间戳 | 格式、单位提示、源质检、运动测量、离散标签、配比 |
| `sim` | LeRobot v2.1 仿真 | `meta/info.json`、`meta/tasks.jsonl`、`meta/episodes.jsonl`、`data/chunk-*/episode_*.parquet`、对应视频 | 双臂关节、夹爪、动作、视频 | 格式、关节/夹爪质检、运动测量、离散标签、配比 |
| `ego` | 第一视角 RGB 视频 | 一个 MP4，旁边可有同名 JSON sidecar | 帧、时间戳、任务文本、视频元数据 | 视频格式/时钟、视觉边界、子任务、Motion CoT、候选掩码、离散指令标签 |

纯 Ego 视频没有机器人动作、深度、力传感器或真实手部轨迹。Pyramid 会明确写入缺失字段，不会用视觉猜测填充这些信号。深度、bounding box、SAM、人体骨架只有在输入目录确实提供并通过对应检查时才进入发布清单。当前默认 Ego 入口只生成视觉边界和候选掩码，候选掩码不等于经过身份核验的物体分割。

## 处理层级

每层都有自己的输入、检查和输出。下游只读取通过上游契约的字段。

| 层 | 作用 | 主要参数 | 发布结果 |
| --- | --- | --- | --- |
| 1. 接入与格式 | 读取明确布局，检查列名、shape、索引和摘要 | `--input ADAPTER PATH` | `runs/<run>/audit.json`、`manifest.jsonl`、`units/<id>/contract.json` |
| 2. 坐标与时间 | 统一 UMI 局部工具轴，保留原点证据，重建视频显示时间 | 由源 profile 决定，不能用维度猜测；`ego.json` 可提供 `timestamps` | `unit/data.parquet`、`quality.json` 中的 `frame` 和时钟信息 |
| 3. 源质检 | 回读磁盘，检查时间戳、有效帧、关节单位、夹爪范围、视频解码和任务引用 | `--qa-dir` 只用于受信任的外部检查，默认内置检查已足够 | `quality.json`、`accepted.jsonl`、`quarantine.jsonl` |
| 4. 自动标注 | 先提议子任务，再在子任务内部提议动作语义，换帧独立复核 | `--annotate --config configs/offline.json`，可用 `--only` 和 `--limit` 缩小范围 | `annotations/runs/<run>/units/<id>/record.json` |
| 5. 离散标签 | 从任务文本提取意图维度，从通过核验的运动窗提取运动维度 | `python -m scripts.verify_tags OUTPUT` | `tags.jsonl` 和每片段标签记录 |
| 6. 轨迹分析与配比 | 聚类、梯度余弦、覆盖权重和留出测试 | `--seed 42`、`--recipe RECIPE.json` | `analysis/runs/<run>/summary.json`、`draws.jsonl` |
| 7. 本体转换 | 将 Ego 估计的手部目标映射到指定仿真机械臂，单独质检 | 使用 `guides/reference/ego2robot*.md` 的设置，默认训练权重为零 | `.work/ego2robot/<run>/`、回放和误差报告 |

自动标注不产生人工精标。每个字段必须能追溯到原始帧、轨迹或传感器事件。缺少证据时保留提议和拒绝原因，字段不会进入正式发布流。

## 从零启动

```bash
git clone https://github.com/pm1255/pyramid-data.git
cd pyramid-data
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt

# 先跑离线演示，确认环境和四个工作区
.venv/bin/python -m scripts.demo_release --output demo-output
.venv/bin/python -m pyramid serve --output demo-output --config configs/offline.json
```

处理自己的数据时，先让每个适配器单独读取，再合并为同一批次。`PATH` 必须指向本地文件或目录，程序不会替用户下载上游数据。

```bash
# UMI 归档和 Ego 视频可以在一个批次中处理
.venv/bin/python -m pyramid run \
  --input umi /data/umi/hifi-export \
  --input ego /data/ego/905 \
  --input robot /data/so101 \
  --input sim /data/aloha-sim \
  --output /data/pyramid/workspace \
  --annotate --config configs/offline.json

# 只标注一条片段，适合先检查模型输出
.venv/bin/python -m pyramid annotate \
  --output /data/pyramid/workspace \
  --source current --only ego/egotouch/ep000905 --limit 1 \
  --config configs/offline.json

# 回读转换结果和标注结果
.venv/bin/python -m pyramid verify-annotations --output /data/pyramid/workspace
.venv/bin/python -m scripts.verify_tags /data/pyramid/workspace
.venv/bin/python -m pyramid analyze --output /data/pyramid/workspace --seed 42
```

常用参数集中在命令行中，配置文件只放模型和标注阈值。

| 参数 | 默认值 | 用途 |
| --- | --- | --- |
| `--output` | `workspace` | 版本化批次的输出根目录 |
| `--config` | 无 | 标注模型、帧数和复核策略配置 |
| `--source` | `current` | 标注当前批次、合并批次或 HiFi 分片 |
| `--only` | 全部 | 只处理指定片段 ID，可重复使用 |
| `--limit` | 无 | 限制片段数量 |
| `--seed` | `42` | 分析和配比的可复现随机种子 |
| `--recipe` | 无 | 使用工作台导出的配比 JSON |
| `--qa-dir` | 无 | 额外的本地质检模块目录，普通使用不需要 |
| `--port` | `8741` | Linux 服务监听端口 |

## Ego 视频 sidecar

`ego` 适配器递归读取目录下的 MP4。每条视频旁边可以有同名 JSON，用来提供任务文本和时钟，程序不会从文件名推断任务。

```json
{
  "dataset": "my_ego",
  "key": "cabinet_001",
  "source": "my-camera-export",
  "license": "CC-BY-4.0",
  "camera_mount": "chest",
  "task": "将物品放入柜子",
  "fps": 30,
  "length": 353,
  "timestamps": [0.0, 0.0333333333]
}
```

`timestamps` 必须覆盖每一帧，示例只展示前两项。声明 `length` 或 `sha256` 后程序会强制核对。`camera_mount=chest` 映射到 `cam_aux_0`，其他安装位置映射到 `cam_head_0`。视频输入不会自动产生手部姿态、深度或动作控制量。

## 输出目录

```text
workspace/
├── current.json
├── runs/<conversion-run>/
│   ├── audit.json
│   ├── manifest.jsonl / accepted.jsonl / quarantine.jsonl
│   └── units/<episode-id>/
│       ├── contract.json       # 格式契约
│       ├── quality.json        # 源质检和证据
│       ├── data.parquet        # 统一数值表
│       ├── videos/             # 可用视频引用或预览
│       └── meta.json
├── annotations/runs/<annotation-run>/
│   ├── summary.json
│   └── units/<episode-id>/record.json
├── analysis/runs/<analysis-run>/
│   ├── summary.json
│   ├── tags.jsonl
│   └── draws.jsonl
└── .work/ego2robot/<run>/      # 独立的仿真转换和回放
```

训练代码应该读取 `accepted.jsonl` 和 `publication.json` 中标记为 `publish=true` 的字段。`quarantine.jsonl`、候选掩码、未通过的 Motion CoT 和仿真回放保留用于审计，不应直接加入训练集。

## 处理完成后的验收

```bash
.venv/bin/python -m pytest -q
bash scripts/check_server.sh
```

这两条命令分别检查核心契约、适配器、标注验证和页面服务。数据规模、模型权重和可用显卡不会被演示结果代替。运行自己的批次时，应把 `audit.json`、`quality.json`、标注发布清单和来源许可证一起归档。


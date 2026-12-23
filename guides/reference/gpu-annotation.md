# 四卡视频标注运行说明

[研究样本](../method.md)采用离线 VAGA-ABD 划分候选事件。平台合并视觉变化与轨迹事件，保留原始帧号。单主视角模式使用约 4 秒的上下文，阶段边界对齐最近的原始动作窗边缘。生成器按时间顺序看 5 至 6 帧，只用全片任务名辅助识别物体。核验器独立检查目标物、动作方向与结果，不接收任务名。通过父任务核验后，每次只标一个原始短窗，再用 6 帧核实动作。区间帧数不足时只取真实帧。测量不跨窗合并。

设置 `phase_seconds=0` 可切回原来的成组标注路径。该路径在本批的对照试验中以 4 个运动窗为一组，生成时每次最多 2 条动作，采用关键帧加拼图。短窗方案会出现将佩戴物误作目标、相机位移误作物体移动等错误，早期对照数据只用于诊断。

| 部分 | 设备 | 输入和输出 |
| --- | --- | --- |
| VAGA-ABD | 卡 3，先独立运行 | 主视角视频，逐帧分数和边界 |
| Qwen3-VL-4B-Instruct | 卡 0、2 | 候选子任务、起始关系、左右手动作、配合、接触可见性与预期变化 |
| Qwen3-VL-8B-Instruct | 卡 1、3 | 独立查看父任务全段证据，核验目标、结果与各个运动窗 |
| 平台进程 | CPU | 时间轴与哈希校验、轨迹回算、OpenCV 候选跟踪、冲突隔离与导出 |

两个模型来自同一模型系列。通过自动核验的条数不能用来估计真实准确率。视觉接触不会生成触觉事件。源质检为 review 的片段只做诊断。无视频记录仍可生成有测量依据的运动标签。UMI 的轴向位移保持在片段起始右手参考系。若某手净位移达到 3 厘米、姿态净转角达到 10 度或夹爪有明确开合，则拒绝该手“保持静止”的描述。这些是冲突筛查阈值，实际位移仍保留原精度。

## Linux 单机四卡部署

在一台 Linux 服务器的仓库根目录完成数据处理和模型推理。需要四张支持 bfloat16 的 NVIDIA GPU，按进程号 0–3 排列，预留足够显存分别容纳 4B 和 8B 模型及图像上下文。先按[开发手册](README.md)准备 Python 3.12 的 `.venv` 环境。将与驱动、CUDA 环境匹配的 PyTorch 和 torchvision 装入同一个环境，再安装[推理依赖](../../requirements-gpu.txt)。若单机没有四张卡，可考虑[轻量配置](automatic-annotation.md)或只跑数值测量。

```bash
.venv/bin/python -m pip install -r requirements-gpu.txt
.venv/bin/python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.device_count())'
.venv/bin/python -m scripts.fetch_vision
.venv/bin/python -m scripts.fetch_vision --verify-only
.venv/bin/python -m scripts.gpu_weights
```

[视觉权重清单](../../scripts/vision-models.json)固定了 VAGA-ABD、检测和跟踪权重。[Qwen 权重下载程序](../../scripts/gpu_weights.py)从 ModelScope 获取 Qwen 的官方清单，按块下载并复核文件 SHA-256。首次下载解析上游 master，复跑应保留 `4B.json`、`8B.json`、对应模型目录和 `verified.sha256.json`，并记录自己的软件环境。推理进程只读取本机权重。历史实验使用 PyTorch 2.6.0+cu124 和 Transformers 4.57.3，重跑的模型输出及数值可能有差异。

## 准备单主视角分段

正式模式读取[合并批次](umi.md#原生分片验收)。先完成数值分片和混合批次的转换与合并。没有视频的数值轨迹无需生成边界缓存。HiFi 需要[按片段补齐主视角](hifi-video.md)。`pack`、`receive`、`check` 都使用相同的 `--only` 列表。下例针对只给 HiFi 0 配好视频的合集。存在其他视频时须把每条待处理的片段加进 `selection`，如 `selection+=(--only ego/egotouch/ep000905)`。使用的每条视频都应具备处理授权。

```bash
set -euo pipefail
umask 077
selection=(--only umi/HiFi-UMI-2K/native-0000-000000)
mkdir -p workspace/gpu
job=$(mktemp -d workspace/gpu/vaga.XXXXXXXX)
mkdir "$job/clips"
.venv/bin/python -m scripts.gpu_abd pack "${selection[@]}" | tar -C "$job/clips" -xf -
CUDA_VISIBLE_DEVICES=3 HF_HUB_OFFLINE=1 .venv/bin/vaga-abd \
  --manifest "$job/clips/jobs.jsonl" --model .models/VAGA-ABD \
  --output "$job/scores" --device cuda:0
tar -C "$job" -cf - scores | .venv/bin/python -m scripts.gpu_abd receive "${selection[@]}"
.venv/bin/python -m scripts.gpu_abd check "${selection[@]}"
```

[分段工具](../../scripts/gpu_abd.py)把视频按内容摘要重命名，在同一主机通过管道传递。接收时检查文件集合、帧数、时间戳和分数，再把结果写入 [GPU 配置](../../configs/gpu.json)的 `abd_cache` 目录，默认是 `workspace/gpu/abd-001`。目标目录已存在时拒绝写入。原数据未变可直接运行 `check`，更换视频后应修改 `abd_cache` 指向全新目录再生成。多视角输入应改用[直接调用 VAGA-ABD](annotation-vision.md)的配置。

## 启动与复核

等 VAGA-ABD 进程结束并释放 GPU 后启动四个副本。[启动脚本](../../scripts/gpu_workers.sh)按端口标识 PID 和日志。已有同一 PID 时跳过启动，使用下列接口核对实际服务状态。

```bash
bash scripts/gpu_workers.sh
for port in 18181 18182 18183 18184; do
  curl --noproxy '*' --retry 60 --retry-delay 5 --retry-connrefused -fsS \
    "http://127.0.0.1:$port/api/tags" || exit 1
done
```

生成器在 18181、18183，核验器在 18182、18184，同一角色的两份模型元数据必须一致。服务只绑定回环地址，无需向公网开放推理端口。启动失败时查看对应的 `<port>.log`。服务器重启后先检查工作区、模型和分段缓存，再执行上面的启动与查询命令。

```bash
# 可选试跑。仅使用生成器，自行核验，结果写在诊断目录
.venv/bin/python -m scripts.gpu_batch --probe --only umi/HiFi-UMI-2K/native-0000-000000
```

正式运行要求生成和核验模型不同。下面各步骤应顺序执行，任何一步出错先查看输出和当前批次指针，避免把旧结果误认为新结果。默认路径是 `workspace` 和 `configs/gpu.json`。单项试验会写到 `workspace/gpu/probes/`，不会改变正式发布批次。

```bash
set -e
.venv/bin/python -m scripts.gpu_batch
.venv/bin/python -m scripts.gpu_review
.venv/bin/python -m pyramid verify-annotations
.venv/bin/python -m scripts.gpu_report
```

[正式批处理](../../scripts/gpu_batch.py)在推理中断、处理出错或没有任何子任务通过核验时保留上批报告。重跑复用 `workspace/gpu/responses/` 中模型、代码、证据图、提示和结构都匹配的已解析响应。该目录含派生数据，须和原片一样管理。

[换帧复审](../../scripts/gpu_review.py)只对已放行的语义做进一步检查。8B 核验器从原视频重新抽取证据，区间端点不变。目标不明、取放缺少转移证据、双手都静止或测量不支持开合时，可以移除对应标签。复审不能新增动作或把未知结果变成成功。每次复审写入新批次并记录父批次，重复运行从原始阶段标注批次读取。使用[标注规则和导出清单](automatic-annotation.md#导出与复验)区分视觉语义、量化测量与未核实的空间候选。

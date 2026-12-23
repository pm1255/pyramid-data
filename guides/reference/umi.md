# UMI 位姿转换与验收

首轮跨类型批次包含 14 条轨迹，共 6,854 帧。其中 8 条 HiFi、Hy 共 4,635 帧能统一工具轴和片段参考系，另外 6 条 FastUMI 共 2,219 帧保留源坐标等待核实。这一步只导入数值轨迹和任务描述，未包含 UMI 视频。视频同步、画质和真实相机标定均未验收。

| 来源 | 本地输入 | 局部坐标依据 | 处理 |
| --- | --- | --- | --- |
| [HiFi-UMI-2K](https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K) | 3 条导出 JSON，另有 2 条原生 Parquet 轨迹 | 数据卡规定两手均以指尖为原点，X 前、Y 左、Z 上 | 保留轴向，统一片段参考系 |
| [Tencent Hy-Embodied-0.5-VLA-Data](https://huggingface.co/datasets/tencent/Hy-Embodied-0.5-VLA-Data) | 3 条导出 JSON | [官方仓库的 UMI 行](https://github.com/Tencent-Hunyuan/Hy-Embodied-0.5-VLA#-coordinate-system)规定局部 Z 前、X 左、Y 上 | 双手和绝对动作同时换轴，保留记录点，再统一片段参考系 |
| [IPEC FastUMI-100K](https://huggingface.co/datasets/IPEC-COMMUNITY/FastUMI_100k_lerobot) | 2 条单手、4 条双手导出 JSON | 发布方声明相对末端系，原始欧拉角组合顺序仍待核实。导出数据中每只手都相对自身首帧 | 原样保留，标记 `unverified`，不建立虚构的左右手相对位姿 |

## 两步统一

第一步由 [umi.py](../../pyramid/umi.py) 或 [hifi.py](../../pyramid/hifi.py) 解码。位置单位为米，四元数顺序为 xyzw。双手数值列按左、右排列。每手 7 维末端位姿，夹爪另存。HiFi 原始 20 维先右后左，各手的 6D 旋转给出旋转矩阵前两行，第三行由叉积补全。源逐维有效标记按原顺序保留。

统一局部轴采用 **X 沿指尖，Y 沿设备左侧，Z 由 X 叉乘 Y 确定**。设 `R` 将工具局部坐标映射到源世界系，矩阵 `C` 的列是新轴在旧工具系中的表达。局部换轴满足 `R_local = R @ C`。HiFi 使用单位阵，Hy 采用以下矩阵。

```text
0  1  0
0  0  1
1  0  0
```

第二步由 [frames.py](../../pyramid/frames.py) 对同一世界系中的左右手共同执行。选择首个有效帧的换轴后右手位姿 `(p0, R0)`，所有有效状态和绝对目标共用这一固定参考系。

```text
p_episode = R0.T @ (p_source - p0)
R_episode = R0.T @ R_source @ C

p_source  = R0 @ p_episode + p0
R_source  = R0 @ R_episode @ C.T
```

`frame.C`、`frame.anchor_index` 和 `frame.world_from_episode` 记录逆变换所需信息。对有效行调用 `frames.to_source(poses, frame)` 可恢复输入位置和旋转。无效行不参与变换，读取时应同时使用有效标记。为避免符号跳变，同一只手的相邻有效四元数会选择连续符号。

**统一范围**仅覆盖局部轴和相对于初始右手的运动。Hy 记录点到指尖的固定偏移未知。未修改工具物理原点，未求解相机外参，也未将不同采集站的场景配准。需要物理指尖重合的任务应先核对各设备的刚体标定。元数据中的 `roundtrip_deg`、`position_roundtrip_m` 和 `rotation_roundtrip_deg` 仅衡量数值可逆性。

## 动作和质检

- 对有效连续帧比较 `action.eef_pose[t]` 与 `observation.state.eef_pose[t+1]`。相邻帧对排除填充动作、失效状态和片段末尾。位置采用欧氏距离，姿态采用相对旋转角，分别要求小于 1 毫米和 0.1 度。缺动作或缺有效帧对记为 `not_tested`。
- 这批 HiFi 和 Hy 的末端目标均为下一帧位姿。HiFi 夹爪角用弧度表示。Hy 的夹爪动作来自源指令，不能要求它等于下一帧观测。上游 JSON 将单位记为 `raw`，本地保留其值与负向张开定义。[官方说明](https://github.com/Tencent-Hunyuan/Hy-Embodied-0.5-VLA#-coordinate-system)另给出 0 开、90 闭的毫米行程约定。FastUMI 保留归一化夹爪宽度。
- 可选 GenRobot 本地导入将世界增量与 `p[t+1] - p[t]` 和 `R[t+1] @ R[t].T` 比较，保留头部轨迹与有效标记。[设备手册](https://docs.genrobot.ai/zh/products/das-finger)与导出话题的对应关系尚未独立确认，禁止将样例当作已统一的指尖位姿。默认开源示例不含这批数据。
- HiFi 原始分片第 0 条轨迹只用于交叉验证，已在 JSON 中计过一次。453 帧的时间戳、左右手位置、夹爪与有效标记完全一致，状态和动作的最大旋转差约 0.00000412 度。全部 3 条 Hy 轨迹均覆盖两次变换后的双手相对位姿和逆变换测试。

## 离线复现

从项目根目录运行以下检查。

```bash
.venv/bin/python -m pytest -q tests/test_umi.py tests/test_frames.py
```

准备脚本生成的 `sources/umi/manifest.json` 记录源压缩包、包内成员和本地 JSON 的 SHA-256。默认用 `umi.load(Path("sources/umi"))` 读取并核对清单。函数还支持单独的 `source.json`、只有源片段的目录或原始 ZIP。直接读取原 ZIP 时也可能纳入 GenRobot 轨迹。Hy 与 FastUMI 入口接收这里的已解码导出格式，未实现原始 Lance 和任意欧拉角格式的直接解码。

下例需要自备具有 `hh_*/…/source.json` 布局的归档。脚本按来源准备 HiFi、Hy、FastUMI 数值样本，并复验输出。实际片段数取决于输入，原研究的 12 条导出数据不随代码分发。目标目录须尚不存在。参见[输入规范](../umi-preparation.md)及[准备程序](../../scripts/prepare_umi.py)。

```bash
.venv/bin/python -m scripts.prepare_umi /data/catalog.zip --dest sources/umi
.venv/bin/python -m scripts.prepare_umi /data/catalog.zip --dest sources/umi --check
.venv/bin/python -m pyramid run --input umi sources/umi
```

数据归属及使用范围见[来源说明](../data-sources.md)。源数据卡的许可只标识对应的公开发行版本。

## 原生分片验收

可将 `--input hifi` 指向 原生分片根目录 `sources/hifi-native`、其中一个 `chunk-*` 或一个 `part-*`。需保留 `chunk-*/part-*/meta/info.json`、`meta/tasks.parquet`、`data/chunk-*/file-*.parquet` 的层级。同一个 part 的数值文件应完整。按文件和记录批次顺序读取，可处理越过文件边界的片段。此入口只读数值和任务，原始视频元数据不代表本地已有相应视频。

若没有中间导出归档，可以从[公开的 HiFi 分片](../../scripts/fetch_hifi.py)开始。下例在新工作区生成两个批次。第一个批次只取两个原生样例，其余来源通过重复 `--input` 加入同一条命令。第二个批次取完整数值分片。合并时核对来源、任务、时间戳、状态、动作和有效位后保留原生记录。

```bash
.venv/bin/python -m scripts.fetch_hifi --keep-part
.venv/bin/python -m scripts.fetch_hifi --verify-only
.venv/bin/python -m pyramid run --input hifi sources/hifi
.venv/bin/python -m pyramid run --input hifi sources/hifi-native --output workspace/hifi-part
.venv/bin/python -m pyramid merge
.venv/bin/python -m pyramid annotate --source merged --config configs/offline.json
```

全量分片占用的磁盘、CPU 和内存会高于小样例。只需要数值示例时可停在第三行。若要用这批数据做语义标注，先[补齐主视角](hifi-video.md)，再运行[视频标注流程](automatic-annotation.md)。

首个 part 单独验收了 1,125 条，478,810 帧，约 5 小时 19 分，477,683 对有效相邻帧通过末端动作对齐检查。最大坐标往返误差为 6.77 × 10⁻⁸ 米、5.45 × 10⁻⁶ 度以内。第 334、432 条轨迹各有 1 行状态无效、2 行动作无效。轨迹可通过整段规则，训练仍需排除失效行。当前整段规则在状态有效率低于 95% 时要求复核，动作没有可核对的相邻帧对时也要求复核。

```python
import pyarrow.parquet as pq

table = pq.ParquetFile(unit / "data/chunk-000/file-000.parquet").read()
valid = lambda key: table[key].to_numpy().astype(bool)
state = valid("valid.frame") & valid("valid.state")
action = valid("valid.frame") & valid("valid.action")
if "action_is_pad" in table.column_names:
    action &= ~valid("action_is_pad")
pairs = state[:-1] & action[:-1] & state[1:]
```

这里的 `unit` 是一条含绝对动作的 UMI 片段输出目录，类型为 `pathlib.Path`。训练下一步预测时用 `pairs` 选择时间索引。整段 `meta/stats.json` 统计所有行，训练归一化参数应在过滤无效行之后重新计算。原生分片的第 0、1、3 条已出现在跨类型样例中，请勿把两个批次简单相加。

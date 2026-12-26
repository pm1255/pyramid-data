<h1 align="center"><img src="docs/mark.svg" width="40" alt=""> Pyramid</h1>
<p align="center"><strong>从多源具身数据到可验证的训练样本</strong></p>
<p align="center">
  <a href="https://pm1255.github.io/pyramid-data/?lang=zh">项目主页</a> ·
  <a href="https://pm1255.github.io/pyramid-data/method.html?lang=zh">技术博客</a> ·
  <a href="https://pm1255.github.io/pyramid-data/explorer.html?lang=zh">实验数据</a> ·
  <a href="guides/user-guide.md">使用者指南</a> ·
  <a href="guides/reference/README.md">Linux 开发手册</a> ·
  <a href="guides/quickstart.md">快速上手</a> ·
  <a href="guides/method.md">技术报告</a> ·
  <a href="guides/data-sources.md">数据来源</a> ·
  <a href="docs/recipes.csv">实验数据 CSV</a> ·
  <a href="README.md">English</a>
</p>

夹爪闭合了，杯子就一定被拿起来了吗？轨迹能告诉我们夹爪移动了多远，视频可能拍到了杯子离开桌面，触觉传感器能记录接触。混合这些来源训练时，我们需要知道每条记录究竟支持哪些监督信号。

我们开发 **Pyramid**，让真机、仿真、手持 UMI 和第一视角视频共用一套片段索引。从一条样本的训练权重出发，可以追溯它的运动区间、标注依据、质检结果与原始记录。

如果你准备接入自己的数据，先看[使用者指南](guides/user-guide.md)。它列出了每种输入的真实路径约定、主参数、处理层级、输出目录和发布条件。深度、bounding box、SAM 掩码、人体骨架与触觉属于显式旁路模态，没有输入证据时平台会保留为空，不会从 RGB 静默生成。

[平台架构与十个模块](https://pm1255.github.io/pyramid-data/?lang=zh#pipeline)展示了四个工作区如何协作。数据与质检、自动标注、分析与配比共用片段索引。Ego2Robot 独立生成和检查仿真回放。主页可以交互查看实测结果，导入自己的数据请按[服务器指南](guides/reference/README.md)启动平台。

平台运行入口分成四层。第一层负责数据接入和批次编排，第二层负责统一转换与源数据质检，第三层负责语义标注和证据发布，第四层负责 Ego、UMI、真机和仿真的域标注。每批数据都必须生成四层状态文件 `platform.json`。配比属于独立实验工作流，不会修改历史标注。

## 开源范围与复现

- [11 组格式检查](guides/format-checks.md)已内置，默认运行。历史 1,139 条运动记录的格式判定全部一致。历史格式报告都为通过，另有[逐组故障注入测试](tests/test_contract.py)验证拒绝逻辑。
- [UMI 归档准备](guides/umi-preparation.md)、[深度估计和机械臂诊断](guides/experiments.md)、[四卡视频标注](guides/reference/gpu-annotation.md)均提供源码和复现步骤。
- 原创代码使用 MIT 许可证。模型权重、外部项目和完整数据需单独准备。复现研究中的 12 条 UMI 中间导出还需同一份归档，可用原生 HiFi 数据或合成示例独立运行平台。

## 实测案例

[数据集表](https://pm1255.github.io/pyramid-data/explorer.html?lang=zh#datasets) · [质检图](https://pm1255.github.io/pyramid-data/explorer.html?lang=zh#quality) · [标注时间轴](https://pm1255.github.io/pyramid-data/explorer.html?lang=zh#annotation) · [八维标签](https://pm1255.github.io/pyramid-data/explorer.html?lang=zh#tags) · [本体转换](https://pm1255.github.io/pyramid-data/?lang=zh#embodiment) · [单条样本的配比](https://pm1255.github.io/pyramid-data/explorer.html?lang=zh#trace)

| 类别 | 数据集 | 片段数 | 通过 | 待复核 | 质检关注点 |
|---|---|---:|---:|---:|---|
| UMI | HiFi-UMI-2K | 1,127 | 1,127 | 0 | 双手坐标还原 |
| UMI | Hy-Embodied-0.5-VLA-Data | 3 | 3 | 0 | 工具轴与共同原点 |
| UMI | FastUMI-100K | 6 | 0 | 6 | 坐标依据不足 |
| 第一视角 | EgoTouch | 2 | 2 | 0 | 解码与视频时钟 |
| 仿真 | ALOHA Sim Transfer Cube | 1 | 0 | 1 | 400 帧中有 178 帧夹爪越界 |
| 真机 | real_so101_record_v1 | 2 | 0 | 2 | 关节单位待确认 |
| **合计** | **486,731 帧** | **1,141** | **1,132** | **9** | **0 条失败** |

表中统计本次去重后的片段。每个来源有独立的[诊断图](https://pm1255.github.io/pyramid-data/explorer.html?lang=zh#quality)和[数据出处](guides/data-sources.md)。

### 第一视角视频里，能看清杂物放进柜子了吗？

[![EgoTouch 905 第 144 帧，点击逐帧查看全片标注](docs/media/ego-905-review.jpg)](https://pm1255.github.io/pyramid-data/ego.html?lang=zh)

[逐帧看 20 个动作窗](https://pm1255.github.io/pyramid-data/ego.html?lang=zh) · [中文标注视频](https://pm1255.github.io/pyramid-data/media/ego-905-review.mp4) · [视频与全部标注](https://pm1255.github.io/pyramid-data/media/ego-905/package.zip) · [逐字段导出](docs/media/ego-905/publication.json) · [Linux 复现](guides/ego-review.md)

原指令是把杂物放进柜子。本体把片段拆成三个候选动作：打开柜门、将杂物移动到柜内、将杂物放置在柜内。RGB 只支持局部关门观察，物体身份、位移和最终落点都未被证实，因此本体层 `release=false`。F133–152、F152–174 两段 Motion CoT 作为视觉候选保留，都描述左手伸入、右手静止。[完整记录](docs/media/ego-905/record.json)和[本体导出](docs/media/ego-905/ontology.json)保留了被拒绝的提议、证据帧和重试记录。82 张掩码都是候选，接触仅有视觉判断，本次没有传感器证据。

### 从微波炉取出餐盒

1. **转换与质检**　HiFi 记录 A 共 453 帧。以第 0 帧右手位姿为基准对齐双手，逆变换还原后的最大位置误差为 0.037 微米。
2. **标注**　5 个候选子任务中，自动核验保留了第 184–275 帧的取出容器。第 184–200 帧右手净移 2.08 厘米，夹爪收拢。局部模型把操作空间描述为“桌下”，与微波炉场景不一致。时间轴保留这处分歧。
3. **离散标签**　整条片段的高频方向是 +X，上述短窗的方向是 −Z。保留两个时间尺度，既能统计任务覆盖，又能找出同一任务下的运动差异。夹爪闭合不足以证明接触或抓取成功。
4. **配比与评估**　A、B 的主技能都是取出，轨迹簇都是 C08。梯度余弦分别为 0.340、0.561，联合配方分给每个窗对的概率分别为均匀基线的 0.869 倍、1.145 倍。[留出测试](https://pm1255.github.io/pyramid-data/explorer.html?lang=zh#results)未显示误差下降。

### 同一段实拍视频，三种双臂仿真

[![左上为实拍，右上为 Panda，左下为 UR5e，右下为 KUKA iiwa 14，点击打开同步回放](docs/media/humanola-004-arms.jpg)](https://pm1255.github.io/pyramid-data/?lang=zh#embodiment)

[播放并比较逐帧偏差](https://pm1255.github.io/pyramid-data/?lang=zh#embodiment) · [四路 MP4](docs/media/humanola-004-arms.mp4) · [RGB 转换](scripts/run_rgb_robot.py) · [逆运动学与渲染](scripts/e2r_rgb_render.py) · [复现实验](guides/arm-study.md)

左上是 [Humanola, Inc. 第 004 段](https://huggingface.co/datasets/humanola-inc/egocentric-sample)左目相机第 0–249 帧，按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 缩放、转码。其余三路将从同一实拍片段估计的双手目标映射到 MuJoCo 模型上，遮去人手后与补全的背景合成。每路共 8.33 秒。

iiwa 第 91 帧的关节变化受限，位置偏差达到 24.86 mm。这里比较的是仿真末端与估计目标之间的距离。没有真机执行、接触或切割成功的证据，训练权重为零。

### 直接查看源视频与训练样本

[八条数据集视频](https://pm1255.github.io/pyramid-data/?lang=zh#cases)可定位到原片帧号。[四条质检与标注案例](docs/media/samples/README.md)包含取餐盒、柜门操作、ALOHA 夹爪越界及 SO-101 关节指令停滞。SO-101 视频是质检后补充的对照材料。[另外四条案例](docs/media/cases/README.md)展示语义核验失败后的处理。三条 HiFi 仍有运动测量可用，EgoTouch 1096 缺少轨迹，标注被隔离。

[三段 RGB 到 Panda 的回放](https://pm1255.github.io/pyramid-data/?lang=zh#transfers)展示整理衣物、打开麦片盒和刷洗容器。刷洗容器只有 70/120 帧通过检查，可以[核对原片帧号、跟踪误差与插值碰撞](docs/media/transfer/README.md)。

[轨迹图](https://pm1255.github.io/pyramid-data/?lang=zh#atlas)展示 1,130 条双手轨迹的二维投影。可按主技能筛选，比较各条轨迹的聚类、分区和梯度余弦。图表仅使用[取整后的数值与受控类别](scripts/export_map.py)。

## Linux 服务器快速启动

使用 Linux、Bash 与 Python 3.12。安装依赖后可离线运行 CPU 示例。

```sh
git clone https://github.com/pm1255/pyramid-data.git
cd pyramid-data
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m scripts.demo_release
python -m scripts.verify_tags demo-output
python -m pyramid serve --output demo-output --config configs/offline.json
```

Linux 服务器可以直接运行四层平台入口。它会检查依赖，处理 `sources/` 和 `inbox/` 中的数据，启动本地可视化界面，并强制执行四层流程。

```sh
bash scripts/start_linux.sh
```

只运行一次四层批处理时使用：

```sh
python -m pyramid platform --input umi sources/umi --input ego sources/ego --output workspace
```

页面中的“四层强制流程”面板会显示接入与编排、转换与质检、标注与发布和域标注的状态。Ray 当前属于可选扩展，单机默认使用本地线程池，避免增加服务器依赖。

在自己的电脑另开终端，将 `gpu-server` 换成 SSH 主机别名，运行 `ssh -N -L 127.0.0.1:8741:127.0.0.1:8741 gpu-server`，再打开 [Pyramid](http://127.0.0.1:8741/)。服务只监听回环地址。可用 [Linux 自动测试](https://github.com/pm1255/pyramid-data/actions/workflows/linux.yml) 查看最新验证结果。

从平台的分析工作区进入「数据配比」，调节技能权重并点击「浏览器试训」，即可比较验证误差曲线。

[演示程序](guides/quickstart.md)在本地生成 13 条双手运动轨迹。其中一条故意加入了位置突变，质检后进入待复核清单。其余 12 条用于运动测量，演示默认关闭视觉推理。打开 `demo-output/index.html` 查看转换与质检，打开 `demo-output/annotations/index.html` 查看自动标注。重复运行时用 `--output demo-output-2` 指定新目录。

## 从采集记录到配比决策

[查看完整处理流程](https://pm1255.github.io/pyramid-data/?lang=zh#pipeline) · [浏览八个维度的离散标签](https://pm1255.github.io/pyramid-data/explorer.html?lang=zh#tags)

```mermaid
flowchart TD
    A[真机 · 仿真 · UMI · 第一视角视频] --> B[格式转换、坐标对齐与回读]
    A -. 可选视频回放 .-> R[Ego2Robot · 合成结果与训练隔离]
    B --> C{按来源质检}
    C -->|待复核或失败| D[保留诊断记录]
    C -->|通过| E[按时间对齐事件并分段]
    E --> F[测量运动与夹爪变化]
    E --> G[核验子任务及其区间内的 Motion CoT]
    F --> I[逐字段核验并导出有证据的标注]
    G --> I
    B -->|全部指令| J[四维指令标签与四维运动标签]
    I -->|通过核验的测量| J
    I -->|合格 UMI 窗对| K[按源记录划分训练、验证和测试集]
    K --> L[拟合轨迹簇并计算样本梯度]
    J -->|主技能| M[对比四种采样配方]
    L --> M
    M --> N[验证集选配方并报告留出测试误差]
    N -. 排查覆盖缺口 .-> O[规划下一轮采集或实验]
```

**转换与分型质检。** 每条片段写入 LeRobot v3 风格的目录，保存 Parquet 表、时间轴、元数据、校验和及可用视频。[质检程序](pyramid/checks.py)从磁盘回读并核对文件完整性与时间戳。视频检查解码和同步，真机与仿真检查关节单位、指令冻结和夹爪范围。对已确认工具轴和双手共同参考系的 UMI 数据，以首个有效右手位姿为锚点，执行[可逆坐标变换](pyramid/frames.py)。坐标依据不足的记录保留原值并进入复核清单。

**语义标注与域标注。** [标注流程](pyramid/annotation/driver.py)根据运动、夹爪和视觉事件划分区间，无需人工逐帧精标。第一层由视觉语言模型提出子任务目标、对象、完成条件和结果，再发起独立请求核验。第二层在已核验子任务内生成 **Motion CoT**，描述左右手动作、协同关系与预期变化，并检查时间范围、画面证据以及与实测运动的一致性。缺少视频时仍可保留有效运动测量。接触标签需要传感器或仿真事件支持。四类域策略见[第四层域标注](guides/reference/annotation-domains.md)，仿真优先读取状态字段，Ego 缺失手部、骨架或深度 sidecar 时明确标记。

**离散标签。** [标签程序](pyramid/analysis_tags.py)从指令中提取**技能、物体、明确场景、环境线索**，从通过核验的运动窗中汇总**运动形式、双手活动、主要方向、夹爪变化**。例如，指令提到微波炉，可以标记烹饪设备，但未说明所在房间时，场景仍记为未知。已核验的子任务和 Motion CoT 单独保留证据帧。

**样本梯度与数据配比。** [代理模型](pyramid/analysis_proxy.py)预测下一运动窗内双手的三维位移。在同一预热模型上，计算每条训练片段的损失梯度及其与验证集梯度的余弦。余弦为负提示局部更新方向存在冲突，样本会保留供排查。八维标签中，只有主技能直接参与内置覆盖权重计算。联合配方还考虑轨迹簇频率和梯度方向一致性。每个相邻运动窗对的抽样概率上限为均匀基线的三倍。

## 实验结果

本次探索性实验使用了[六个数据来源](guides/data-sources.md)。仓库含汇总结果、八条授权视频示例、合成示例和独立的 Humanola 回放实验。完整数据集和模型权重单独保存。

- 去重后共有 **1,141 条片段**、486,731 帧。**1,132 条**通过源质检，1,131 条至少有一个标注字段可以进入训练清单。
- 共提取 **26,271 个运动测量窗**。8 条片段有视频证据，其中 2 条至少有一条局部语义记录得到支持，产出 2 条任务级记录和 3 条 Motion CoT 候选。这些数字反映覆盖情况，不代表本体层物体动作已放行，语义准确率还需独立评估。
- 指令命中 20 种技能和 47 类物体。1,130 条符合条件的 UMI 轨迹分为 12 簇。904 条训练片段中，22 条的梯度余弦为负。

| 采样配方 | 验证 MSE ↓ | 测试 MSE ↓ |
| --- | ---: | ---: |
| 逐窗对均匀采样 | 35.1548 | **35.4241** |
| 覆盖均衡 | 35.0126 | — |
| 梯度对齐 | 34.9523 | — |
| 覆盖与梯度联合 | **34.8895** | 35.4429 |

表中指标为每轴位移均方误差，单位为 cm²。主实验随机种子为 42，每组在预热后训练 200 步，测试集仅比较均匀基线与验证优选配方。

**联合配方在五次验证中四次胜出，但测试误差略高于均匀采样。** 验证集参与了赋权和配方选择，验证集与测试集都只有 HiFi 轨迹。目前还无法据此判断跨设备迁移收益或真机任务成功率。详见[实验方法与局限](guides/method.md)和[完整验证曲线](docs/recipes.csv)。

## 引用与许可

引用本工具时可使用 [CITATION.cff](CITATION.cff)，并注明所用的提交版本。请分别注明相关[上游项目与数据集](guides/data-sources.md)。

Pyramid 的原创代码和文档采用 [MIT 许可证](LICENSE)。外部数据、模型和素材遵循各自的使用条款。

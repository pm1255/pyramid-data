# 从观测轨迹生成动作候选和中文描述

`pyramid.annotation.motion` 读取适配后的 `Episode`。它借鉴 [HALO 的运动原语](https://github.com/qshou-coder/HALO/blob/main/data_annotator/src/label.py#L281-L391) 和 [EgoLAP 的定量动作描述](https://arxiv.org/html/2610.08726v1#S3.SS3)。这里独立实现了时间戳分段和相对旋转向量，阈值为本项目初始经验值。未使用目标动作代替实测状态，也不由夹爪收拢推断物体被抓住。

```python
from pathlib import Path
from pyramid import frames, umi
from pyramid.annotation.motion import describe, events

ep = frames.canonical(next(iter(umi.load(Path("sources/umi")))))
candidates = events(ep)
one_second = describe(ep, 0, round(ep.fps))
print(one_second["text"], one_second["issues"])
```

## 时间和有效性

动作区间 `[a,b)` 包含 `b-a` 次状态转移，检查状态 `a…b`。动作有效位和填充位只检查到 `b-1`。任一手的状态无效、传感值非有限、四元数模长误差超过 0.001、时间倒退或重复、相邻间隔超过 `max(0.30,4/fps)` 秒都会中断连续轨迹。区间跨断点时返回 `valid=false`、空动作文本和原因。无手部轨迹的 Ego 也不会生成运动量。

`events(ep)` 返回原始状态索引上的内部边界。每条记录包含 `frame`、`score`、`source`、`reason`。分数供切分器排序，未做概率校准。同一帧、同种来源的左右手证据合并。

| 来源 | 检测依据 | 分数 |
| --- | --- | --- |
| validity | 无效转移段的开始与结束 | 1.00 |
| gripper | 按时间中值滤波后，夹爪同向变化率达到每秒 0.16 倍量程，累计至少 5.5%，同时超过死区 | 开始 0.94，结束 0.88 |
| motion | 前后各约 0.24 秒的平移均超过 1.2 厘米，两向量夹角余弦小于 0.25 | 0.75 |
| motion | 平移达到 0.055 m/s、转动达到 0.35 rad/s，或任一关节达到 0.25 rad/s | 起停各 0.68 |

速度按实际时间差计算。降至启动阈值 55% 才退出运动，合并不足 0.16 秒的内部短停，滤掉不足 0.10 秒的运动。归一化夹爪在部分 FastUMI 开到极限的片段仍可跳动约 7%，因此归一化读数用 8% 死区，其余有量程的读数用 2.5%。精细指尖操作可能因此漏检。原始测量值保留在输出中。

## 读懂结果

- `describe(ep,a,b)` 返回 `valid`、`reference_frame`、`hands`、`text`、`issues`。双手键为 `left`、`right`，单臂用 `single`。各手含动作标签 `primitives`、中文描述和夹爪起止值、差值、单位及变化类型。
- 位姿输入按米和 xyzw 四元数排列。`delta_xyz_m` 为端点差，`distance_m` 为净位移模长，`path_length_m` 为逐帧路径长度。净移达到 5 毫米时列出分量至少占模长 20% 的有符号轴。折返另标 `move_return`。经过验证和变换后使用本条轨迹首个有效右手参考系 `episode_right_anchor`，其余保留 `source_native`。轴名不代表世界方向。
- `rotation_vector_deg` 取 `R(a)⁻¹ R(b)` 的最短旋转向量，按区间起点工具轴表示。`rotation_deg` 是向量模长。净转角达到 2.5° 时写入文本，转后回到原姿态可标 `rotate_return`。端点旋转无法表示累计圈数。
- 关节输入按手区分 `delta_joint` 和净变化最大的 `dominant_joint`。只描述关节空间，不猜末端位置。关节单位待核实时标出 `unit_verified=false`。原始单位未知时跳过依赖物理单位的关节速度检测。夹爪方向不明确时只报告读数增减。
- 候选边界和短句只提供运动证据。接触、对象、任务意图与成败需要其他证据。

## 验证

```sh
.venv/bin/python -B -m pytest -p no:cacheprovider -q tests/test_annotation_motion.py
```

测试覆盖 10、20、25、50 Hz 及时间抖动、双手异步动作、非单位初始旋转、四元数符号翻转、往返、夹爪极性、无效区间和无轨迹 Ego。若已安装对应样本，还会遍历本地 sim、robot、umi、hifi，核对首秒端点差与严格 JSON 序列化。

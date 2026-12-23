# 仿真样本 · ALOHA 双臂传递方块

本次实验选取 [LeRobot ALOHA Sim Transfer Cube Human](https://huggingface.co/datasets/lerobot/aloha_sim_transfer_cube_human) 的第 0 条完整示范。右臂拿起方块，交给左臂。[数据卡](https://huggingface.co/datasets/lerobot/aloha_sim_transfer_cube_human) 标注 MIT 许可。原始研究来自 [Zhao 等人的 ALOHA 项目](https://tonyzhaozh.github.io/aloha/)。

## 样本范围与复现

固定 [LeRobot v2.1 快照](https://huggingface.co/datasets/lerobot/aloha_sim_transfer_cube_human/tree/8f81f044cbc65d9c1efbe5a302e8f9f4c16a86ed)，因为该版按示范拆分文件，可单独下载。当前样本包含原始 Parquet、MP4 和三份元数据，合计约 1.37 MB。原始元数据记录全库 50 条，适配器只导入本地存在的示范。该条示范共 400 帧、8 秒，采样率 50 Hz。

从项目根目录运行。首条命令会下载输入，已有文件时可从第二条离线验证。

```bash
.venv/bin/python -m scripts.fetch_sim
.venv/bin/python -m scripts.fetch_sim --verify-only
.venv/bin/python -m pytest -q tests/test_sim.py
```

缺文件时运行 `.venv/bin/python -m scripts.fetch_sim` 从官方地址补齐。若需使用镜像，加 `--mirror`。脚本核验每个文件的 SHA-256，已存在但校验失败的文件会原样保留。可用 `--output` 指定空目录重新获取。脚本需要 Python 3.11 或更高版本及 curl。

## 适配与质检

[原始仿真环境](https://github.com/tonyzhaozh/act/blob/main/sim_env.py) 用双臂绝对关节位置控制。适配器按源文件的电机名称拆分每个 14 维向量，保留两臂左右顺序、动作标签和原始时间戳。

| 源数据 | 导入后的字段 | 解释 |
| --- | --- | --- |
| observation.state | observation.state.joint_position、observation.state.gripper | 左右各 6 个关节角及 1 个夹爪观测值 |
| action | action.joint_position、action.gripper | 同一时刻的仿真控制目标，直接读取原始标签 |
| observation.images.top | cam_ext_0 | 640 × 480 顶视相机，AV1 编码的 MP4 |
| timestamp | timestamps | 秒，测试逐帧对照全部 400 个视频显示时间戳 |
| task_index | task | 从 tasks.jsonl 获取任务指令，并与 episodes.jsonl 对照 |

关节角单位为弧度。夹爪标称从 0 闭合到 1 张开。此示范中有 5 帧夹爪观测和 173 帧夹爪目标至少一侧超过 1，最大值分别为 1.01113 和 1.11853。保留原值便于复核仿真控制范围。实际训练前应按控制器约定评估超出标称区间的影响。

此适配器针对该 ALOHA v2.1 数据快照。它会拒绝缺视频、长度不一致、重复编号和电机名称不匹配的示范。若更换为 v3 分块文件或其他仿真环境，需另配输入映射。

# 真机样本 · SO 系列机械臂

[yangxinye 的 real_so101_record_v1 数据卡](https://huggingface.co/datasets/yangxinye/real_so101_record_v1) 说明数据来自 SO-101／SO-100 类真机，并标注 Apache-2.0 许可。[许可文本](../../docs/media/samples/LICENSE-SO101.txt) 与[固定数据版本](https://huggingface.co/datasets/yangxinye/real_so101_record_v1/tree/849b10956137a72fa86f2accbb85ec0f4d585d51) 可供核对。

## 这次检查覆盖哪些数据

仓库元信息记录全部 90 条演示。本次取样下载了第一块 Parquet 及对应索引、任务表、元数据，共 206,437 字节。这个分块含 5 条真机示范，均为从白色区域抓取橙色方块并放进 0 号格。默认导入第 0、1 条，每条 597 帧，15 Hz。原始记录提供手部、正面、侧面三个相机，本地仅取轨迹。没有对真机视频清晰度和图像同步作判断。

从项目根目录运行。首条命令会下载输入，已有文件时可从第二条离线验证。

```bash
.venv/bin/python -m scripts.fetch_robot
.venv/bin/python -m scripts.fetch_robot --verify-only
.venv/bin/python -m pytest -q tests/test_robot.py
```

若原始分块缺失，运行 `.venv/bin/python -m scripts.fetch_robot` 可按固定版本重新获取，使用镜像时加 `--mirror`。脚本依赖 Python 3.11 以上和 curl。添加 `--output` 可以换目录下载。每个文件都按 SHA-256 核验，发现本地文件不匹配时会停止并保留原件。

## 字段与单位

转换程序按元数据中的关节名拆分状态和动作，保留各自真实记录。片段范围取自 `meta/episodes`，载入时核对文件编号、全局索引、帧号和任务文本。每条示范的时间戳从源 Parquet 读取。

| 输出 | 含义 | 单位与依据 |
| --- | --- | --- |
| observation.state.joint_position | 五个关节观测值 | 暂按度换算为弧度 |
| action.joint_position | 五个关节的原始位置目标 | 同上 |
| observation.state.gripper | 夹爪反馈 | 保留原始驱动读数，标称 0 至 100 |
| action.gripper | 夹爪目标 | 保留原始驱动读数，标称 0 至 100 |

**关节单位待复核。** [LeRobot 的 SO follower 驱动](https://github.com/huggingface/lerobot/blob/main/src/lerobot/robots/so_follower/so_follower.py) 可以返回角度或归一化位置。源数据没有提供当次采集配置。本地样本五个关节相对各自首帧的变化值均与每步 360/4095 度的编码器分辨率相符，故默认暂按角度处理，并明确记录 `unit_verified=false` 与 `unit_assumption`。若有其他数据与该步长不符，转换会停止，避免误换算。夹爪开合方向未得到设备标定确认，使用 `open_direction=unknown`。训练或控制真机前需要核对采集端 `use_degrees` 和夹爪标定。

保留源单位读取全部 5 条示范的例子如下。

```python
from pathlib import Path
from pyramid.robot import load

for ep in load(Path("sources/robot"), ids=range(5), convert_degrees=False):
    print(ep.key, ep.meta["joint_unit"], len(ep.timestamps))
```

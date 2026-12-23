# 导入 Ego2Robot 渲染结果

`pyramid.e2r_import` 接受 Ego2Robot 完成机器人叠加渲染后生成的 NPZ 和 MP4。源视频里的真实背景、合成机械臂和仿真关节状态共同组成一个 `sim/Ego2Robot` 片段。导入器只在本地读文件，不执行渲染、重定向或机器人控制，不更新既有批次和清单。

## 准备文件

每个 demo 单独建一个文件夹。同一对文件的机器人、布局及可选配色后缀必须匹配。

```text
inbox/ego2robot/demo-01/
  training_data_Panda_shoulders.npz
  video_overlay_Panda_shoulders.mp4
  cam_extrinsics.npz               可选
  cam_intrinsics.json              可选
```

使用 [官方说明](https://github.com/www-Ye/ego2robot_blog/blob/244a4ee02f02b2e93e94a81f27963597e0815ce6/README_zh.md#L83-L104) 的输出。原始人手视频、动作中间数组、调试用掩码视频和运动预览不能替代这对文件。没有相机参数时仍能作为独立片段查看和质检，不能据此进行相机投影或重建。

## 运行与复用

在项目根目录执行，指定一个尚不存在的目录。示例中的任务文本应按实际录像填写，省略时保留空任务。

```sh
.venv/bin/python -B -m pyramid.e2r_import \
  inbox/ego2robot/demo-01/training_data_Panda_shoulders.npz \
  inbox/ego2robot/demo-01/video_overlay_Panda_shoulders.mp4 \
  --task '将积木放入盒子' \
  --output workspace/ego2robot-quarantine/demo-01
```

导入只依赖平台环境，无须启动上游模型或渲染环境。程序完成后输出 JSON。隔离待复核返回 0，质检失败返回 1 并保留失败片段及报告供诊断。结构、解码或文件校验错误会终止写入。已有输出目录不会被覆盖。

```python
from pathlib import Path
from pyramid.e2r_import import load, export_unit
from pyramid.storage import read_unit

demo = Path("inbox/ego2robot/demo-01")
ep = load(demo / "training_data_Panda_shoulders.npz",
          demo / "video_overlay_Panda_shoulders.mp4",
          task="将积木放入盒子")
print(ep.meta["validation"])
out = Path("workspace/ego2robot-quarantine/demo-01-copy")
report = export_unit(ep, out)
stored = read_unit(out)
```

`load` 只读并返回 `Episode`，视频键为 `ego_view`。需要写盘时使用 `export_unit`，它调用平台标准写入、回读与质检工具，并将 `meta/info.json` 的拆分设为 `quarantine`。合成来源、可用性、原文件 SHA-256、参考版本和字段说明在 `meta/source.json`，磁盘校验表在 `checksums.json`，完整质检结果在 `quality.json`。数据许可保留为未知，使用前需核查原视频和衍生数据的授权。

## 坐标、控制与有效标志

依据 [TrainingDataSequence 字段](https://github.com/www-Ye/ego2robot_blog/blob/244a4ee02f02b2e93e94a81f27963597e0815ce6/ego2robot/processors/ego2robot_data.py#L104-L148)、[渲染器的实际写入逻辑](https://github.com/www-Ye/ego2robot_blog/blob/244a4ee02f02b2e93e94a81f27963597e0815ce6/ego2robot/processors/robot_inpaint/processor.py#L839-L880) 和 [官方动作移位规则](https://github.com/www-Ye/ego2robot_blog/blob/244a4ee02f02b2e93e94a81f27963597e0815ce6/scripts/convert_to_lerobot.py#L384-L425)，双臂均按左、右顺序拼接。保留 [渲染器导出的工具轴](https://github.com/www-Ye/ego2robot_blog/blob/244a4ee02f02b2e93e94a81f27963597e0815ce6/ego2robot/processors/robot_inpaint/processor.py#L1733-L1762)，无二次轴变换。位姿在该 demo 自身的世界系下，位置单位为米，四元数为 xyzw。各 demo 之间没有完成外部世界配准。

| 输出信号 | 来源和含义 |
| --- | --- |
| `observation.state.eef_pose` | `actual_pos_*` 和 `actual_orixyzw_*`，仿真末端实际位姿 |
| `observation.target.eef_pose` | `action_pos_*` 和 `action_orixyzw_*`，当前帧重定向目标 |
| `observation.state.joint_position` | `actual_joints_*`，弧度，保留机器人原有自由度 |
| `observation.state.gripper_qpos` | `actual_gripper_*`，仿真夹爪各关节原始读数，每侧维度见 `meta.gripper.qpos_dims` |
| `observation.gripper_width` | `gripper_width_*`，目标开口宽度，单位米，不能当成实测开口 |
| `observation.gripper_command` | `action_gripper_*`，通常为归一化指令，ACone 保留自身编码 |
| `observation.base_pose`、`observation.tracking_error` | 基座世界位姿及上游跟踪误差 |
| `observation.coverage`、`observation.overlap_ratio` | 可选画面覆盖率与重叠指标。该版本重叠字段可记录碰撞次数，允许大于 1 |
| `action.eef_pose`、`action.joint_position`、`action.gripper_qpos` | 下一渲染帧仿真状态，不能当成真机下发命令 |
| `action.target.eef_pose`、`action.gripper_width`、`action.gripper_command` | 下一渲染帧独立目标与夹爪指令 |
| `source_frame_index` | 原视频帧号。叠加视频按 PTS 计时，两条时间轴不能互换 |
| `valid.frame`、`valid.left`、`valid.right` | 原始 `valid`、`valid_left`、`valid_right` 原样保留 |
| `valid.state`、`valid.action` | 平台另算的严格掩码。状态要求本帧和参与手臂均有效，动作还要求两端状态有效且原视频帧号相邻 |
| `action_is_pad` | 末行按上游约定重复最后状态，标记填充并禁用该动作 |

可选的手部检测、双手均未检测和过渡标志沿用原名，加 `valid.` 前缀。这些列独立保存，检测结果不能替代仿真有效位。`single_arm` 仅在可明确识别唯一活动侧时导入，具体手别见 `meta.active_sides`。

缺少 `source_frame_indices` 的旧数据按[官方回溯逻辑](https://github.com/www-Ye/ego2robot_blog/blob/244a4ee02f02b2e93e94a81f27963597e0815ce6/ego2robot/utils/frame_utils.py)读取 `action_processor/actions_{left|right}_{setup}.npz` 的 `union_indices`。缺少映射、双手索引冲突或索引非递增时拒绝导入。动态外参按原视频帧号提取，静态单帧外参按时间复制。保留内参原始尺寸信息，不擅自缩放到叠加视频。

## 校验与限制

- 仅接受本地普通文件，禁用 pickle。逐个检查 NPZ 成员名、头部形状、字节数和数据类型。单包最多 128 个数组，压缩文件和解压总量分别上限 256 MiB。
- 对参与转换的列严格检查帧数、维数、有限值、有效标志和四元数。按 [MuJoCo 机型表](https://github.com/www-Ye/ego2robot_blog/blob/244a4ee02f02b2e93e94a81f27963597e0815ce6/ego2robot/processors/robot_inpaint/mujoco_twin_robot.py#L274-L283)校验臂关节数，保留原始列宽。完整解码 MP4，要求帧数一致、画幅固定、时间严格递增，不截短或补帧。
- `meta.validation` 分开统计原始有效帧、有效状态、可用转移和源视频跳帧。沿用官方默认无效比例门槛，达到 60% 或没有连续有效转移时，导出报告标记失败。其余合成片段仍独立隔离待复核。
- 运行 `.venv/bin/python -B -m pytest -p no:cacheprovider -q tests/test_e2r_import.py`。测试包含上游数据类保存的合成测试轨迹、独立编码的 MP4 和旧版映射回读。当前没有完整上游渲染实录用于端到端对照。

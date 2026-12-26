# 第四层：数据域标注

第四层在统一 `Episode` 和源质检之后运行。它不把四类数据强行变成同一种监督信号，而是根据数据域选择可复算的标注来源，并在每个字段上记录 `available`、`candidate` 或 `missing`。每条标注记录的 `record.json` 都包含 `domain_annotation`，批次还会输出 `domain_annotations.jsonl`。

## 四条分支

| 数据域 | 策略 | 主要标注 | 不能推断的内容 |
|---|---|---|---|
| `robot` 真机 | `robot_state_annotation` | 关节状态、控制动作、夹爪、末端位姿、控制误差和传感器事件 | 没有传感器时不把夹爪闭合写成接触 |
| `umi` | `umi_trajectory_annotation` | EEF、夹爪、统一坐标架、双手轨迹、运动窗口和方向 | 没有视频或传感器时不补人体骨架、手型和接触真值 |
| `sim` 仿真 | `simulator_direct_read` | 仿真关节、动作、夹爪、物体位姿、接触、碰撞、成功状态和阶段 | 仿真器没有导出的字段保持 `missing` |
| `ego` | `ego_visual_evidence` | 手部 21 点、人体可见骨架、手型、框、Mask、深度、原子动作和 Motion CoT | 视频不能单独证明抓取、接触、物体身份或任务成功 |

仿真分支会逐帧读取仿真器状态。同步视频仍然会被解码，用于回放和时间检查，但 `driver.process` 会跳过视觉目标跟踪和视觉语言推断。适配器会保留数据源提供的数值字段，并映射常见字段如下。

```text
next.done       → simulator.done
*object*+*pose* → simulator.object_pose
*contact*       → simulator.contact
*collision*     → simulator.collision
*success*       → simulator.success
*reward*        → simulator.reward
```

数据源没有 `object_pose`、接触、碰撞或成功字段时，输出会明确写出缺失原因。平台不会从视频猜测这些状态。

## Ego 的模态门控

Ego 的 `record.json` 会逐项列出 `hand_keypoints_21`、`body_skeleton`、`hand_shape`、`objects`、`bbox`、`mask`、`depth`、`atomic_actions` 和 `motion_cot`。检测和分割结果保留为候选，只有经过帧对齐、可见性、几何和证据复核后才可以进入正式发布清单。手部 21 点、人体骨架和深度需要对应 sidecar，来源没有这些文件时字段保持 `missing`。

`imputed` 只允许出现在派生可视化或连续曲线中，不能替代正式监督。遮挡、身份切换、单位冲突和证据冲突会进入 `quarantine`，原始候选和拒绝原因仍然保留。

## 运行与读取

```bash
python -m pyramid platform \
  --input robot /data/robot \
  --input umi /data/umi \
  --input sim /data/aloha_sim \
  --input ego /data/ego \
  --output /data/pyramid-work
```

运行完成后查看四层状态和域统计。

```bash
jq '.layers, .domain_annotation' /data/pyramid-work/platform.json
jq -c 'select(.kind == "sim")' \
  /data/pyramid-work/annotations/runs/*/domain_annotations.jsonl
```

域标注层的状态表示路由和字段审计是否完成。`partial` 表示该域按规则完成，但来源缺少一个或多个可选模态。它不等同于文件损坏。真正的训练发布仍由 `accepted.jsonl`、字段发布规则和 `quarantine.jsonl` 共同决定。

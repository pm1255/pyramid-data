# 监督信号与可用模态

Pyramid 把「文件里存在的信号」「通过质检的信号」和「允许进入训练清单的信号」分开。一个视频能解码，不代表它提供深度、人体骨架或可靠的物体身份。

## 模态契约

| 模态 | 输入文件或列 | 产生的检查 | 默认是否生成 | 发布条件 |
| --- | --- | --- | --- | --- |
| RGB 视频 | `*.mp4`，可选同名 `*.json` | 解码帧数、PTS、FPS、时间戳、SHA-256 | 是，`ego` / `sim` | 视频可完整解码，时钟单调且任务字段有效 |
| 深度 | 适配器声明的深度视频或逐帧数组 | shape、单位、空洞比例、时间同步 | 否 | 必须在适配器中显式声明单位和相机映射，当前默认适配器不会从 RGB 估深度 |
| Bounding box | 每帧 JSON/Parquet 中的 `xyxy` 或 `cxcywh` | 坐标范围、帧覆盖、宽高和目标 ID | 否 | 坐标系、图像尺寸、目标 ID 都有来源声明，越界框进入复核 |
| SAM / 实例掩码 | 每帧 PNG 或 RLE，连同 `object_id` | 二值性、尺寸、面积、连通性和帧索引 | 否 | 掩码来源和对象身份已声明。颜色跟踪得到的区域只能记为 `candidate`，不能作为 SAM 实例发布 |
| 人体骨架 | 每帧关键点数组，含 `skeleton_layout`、置信度和单位 | 关键点数量、顺序、坐标范围、遮挡和时钟 | 否 | 必须指明 COCO、MediaPipe、MANO 等布局，不能由关键点数量猜布局 |
| 末端位姿 | UMI 的 EEF pose 或机器人动作列 | shape、四元数顺序、单位、有效帧和动作语义 | 是，UMI/真机/仿真 | 列名、单位和坐标系有明确 profile。无法建立公共原点的 UMI 不做世界对齐 |
| 关节与夹爪 | LeRobot `observation.state` / `action` | 关节名、单位、范围、冻结、动作延迟 | 是，真机/仿真 | 设备类型和单位通过源 profile，未确认单位的记录只保留复核状态 |
| 力/触觉/接触 | 传感器数组或仿真接触事件 | 时间同步、单位、有效区间和事件引用 | 否 | 需要传感器或仿真事件。视觉文字中的「接触可见」不能替代接触模态 |

## 当前实现的边界

- `pyramid.ego` 只读取 RGB、任务文本和时钟。它不会从 RGB 自动生成深度、人体骨架、真实 bounding box 或 SAM 掩码。
- Ego 标注页里的黄色区域是 OpenCV 颜色候选，路径属于 `spatial_candidates`，`publish=false`。它用于展示质检如何隔离不确定目标，不是可训练的实例分割。
- Ego 的 Motion CoT 只能发布动作语义和证据帧。没有手部轨迹时，位移、速度、夹爪变化、力和触觉字段保持空值。
- 需要这些模态时，应把它们作为同一 `episode_id` 的旁路数据接入，再在适配器中声明布局和时钟。没有来源声明的数组会被拒绝，而不是静默合并。

## 可运行的旁路入口

这些命令生成的是带来源和哈希的候选旁路文件。它们不会自动把字段标成正式真值，生成后仍要把 sidecar 接回同一 `episode_id` 并运行源质检。

### 深度

```bash
python scripts/e2r_rgb_depth.py \
  --movie /data/clip.mp4 \
  --output /data/episode/depth \
  --models /data/.models \
  --da3 /data/third_party/Depth-Anything-3 \
  --width 768 --device cuda
```

输出 `metric.npz`（逐帧正深度、米制声明和输入哈希）与 `camera.npz`（关键帧深度、内参和外参）。深度模型的尺度与真实相机尺度必须在适配器中单独校准，不能把相对深度直接当作机器人坐标。

### Bounding box 与 SAM

```python
from pyramid.annotation.tracking import track

result = track(
    rgb_frames,
    "/data/episode/objects",
    backend="grounded_sam2",       # 没有本地 DINO/SAM 权重时改为 opencv
    model_dir="/data/.models",
    query="a red cube",
)
```

`result` 的框格式是 `xyxy_pixels_half_open`。Grounded DINO + SAM 2.1 需要本地固定权重。OpenCV 后端只产生颜色或运动候选，结果中的 `verified=false` 和 `status=candidate` 必须保留。掩码写入 `objects/<camera>/obj_###/masks/`，每个观察带 frame、面积、框和得分。

### 人体骨架与双手关键点

```bash
python scripts/e2r_rgb_hands.py \
  --input /data/clip.mp4 \
  --output /data/episode/hands.npz \
  --model /data/.models/hand_landmarker.task \
  --view auto
```

输出包含 `uv[T,2,21,2]`、腕部相对的 `local[T,2,21,3]`、`valid[T,2]` 和时间戳。布局固定为 MediaPipe 21 点，左右手分开，缺失帧保持无效，不插值。该脚本不生成深度，也不把关键点自动写入 Ego 的动作列。COCO 全身或 MANO 关节需要各自的适配器和独立布局声明。

## 推荐的旁路文件布局

下面是一个适配器可以消费的布局约定。文件名不是自动发现规则，适配器必须在元数据中声明每个文件的模态和版本。

```text
episode_0001/
├── observation.mp4
├── episode.json
├── depth.mp4                 # optional, unit: meter
├── bbox.jsonl                # optional, xyxy in RGB pixels
├── masks/obj_001/000123.png  # optional, binary mask
├── skeleton.jsonl            # optional, declared layout
├── tactile.parquet          # optional, synchronized sensor events
└── checksums.json
```

`episode.json` 至少应包含 `episode_id`、`fps`、`frame_count`、RGB 尺寸、各旁路文件的 `modality`、`unit`、`layout`、`source` 和 `sha256`。所有旁路序列必须能通过帧号或显式时间戳映射到同一条记录。无法对齐的旁路文件放入隔离目录，不能补齐成零。

## 适配器扩展检查清单

新增模态时需要同时添加以下内容。

1. 输入布局验证，包含列名、shape、单位、坐标原点、帧索引和摘要。
2. 磁盘回读质检，不能只检查内存对象。
3. 输出契约和 `quality.json` 字段，说明缺失、复核和可发布状态。
4. 发布测试，覆盖缺帧、越界、错误布局、时钟漂移和错误摘要。
5. 主页或案例页中的效果指标，例如有效帧比例、框越界率、掩码 IoU 代理、骨架置信度和同步误差。

没有第 5 项时，页面只能展示「已接入」，不能宣称该模态质量良好。


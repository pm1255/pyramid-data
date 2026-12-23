# 按编号补齐 HiFi 主视角

脚本只处理 [HiFi-UMI-2K 固定版本的首个分片](https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/tree/a53b7b5784afdd50b2fda9195c9f724ef75ffdaf/chunk-0000/part-0000)。编号是该分片的 `episode_index`。先[完成数值转换和合并](umi.md#原生分片验收)，确认 `workspace/merged/<run>/accepted.jsonl` 中有唯一的原生轨迹，且参考系已验证。

在项目根目录操作。第一行补齐第 0 条视频，第二行离线复核，不会联网或写入文件。已有视频时跳过第一行。

```sh
.venv/bin/python -m scripts.fetch_hifi_video --episode 0
.venv/bin/python -m scripts.fetch_hifi_video --episode 0 --verify-only
```

例如，为已通过质检且还没有视频的第 1 条补齐主视角，再离线复核。

```sh
.venv/bin/python -m scripts.fetch_hifi_video --episode 1
.venv/bin/python -m scripts.fetch_hifi_video --episode 1 --verify-only
```

可选 `--host hf-mirror.com`、`--workspace 路径`、`--evidence 路径`。默认从 Hugging Face 读取，使用项目下的 `workspace/` 和 `evidence/`。视频或 JSON 任一已存在都会拒绝下载。标注时选择 `--source merged`，在标注配置中把 `evidence` 指向同一个目录。跨机器运行时需同时复制目录里的 MP4 和 JSON。

脚本通过 curl 读取受校验的片段索引和视频字节范围，用稀疏临时文件定位目标帧。服务器必须返回 206 和匹配的版本、范围及 LFS 标识。每次视频请求上限为 64 MiB，单条视频沿用平台默认解码像素预算。脚本核对视频首帧是否为关键帧、逐帧 PTS、H.264 负载与解码 RGB 摘要，再验证轨迹与视频同步。任何检查失败均停止。

视频来自 Simple World Lab / Simple AI，采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 许可。脚本只截取 `head_main` 并转封装，保留原始编码。JSON 记录来源、变更和实际读取区间的摘要。整分片哈希来自发布方元数据，离线复核仅针对已保存的轨迹、片段和来源记录。

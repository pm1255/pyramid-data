# 域级配比闭环

`pyramid.domain_mixing` 消费 benchmark 训练后导出的域级指标。它不从标注记录猜测真机成功率，也不把代理模型的 loss 当成真实机器人结果。可直接复制下面的 JSON 作为输入模板。

## 输入

```json
{
  "schema": "pyramid-domain-ratio-v1",
  "benchmark_gradient": [0.12, -0.08, 0.03],
  "domains": [
    {
      "domain": "robot",
      "loss": 1.2,
      "gradient": [0.10, -0.07, 0.02],
      "sample_count": 120,
      "quality_pass_rate": 0.98
    },
    {
      "domain": "sim",
      "loss": 1.5,
      "success_rate": 0.62,
      "gradient": [0.11, -0.08, 0.03],
      "sample_count": 240,
      "quality_pass_rate": 1.0
    }
  ]
}
```

`benchmark_gradient` 来自固定 benchmark checkpoint。每个域保存 loss、域梯度、样本数和质检通过率。仿真域可以额外保存 `success_rate`。没有足够样本、质检未通过、梯度缺失或梯度维度不一致的域会被拒绝。

## 更新规则

对每个合格域计算三类信号。当前实现使用固定 benchmark 梯度和各域梯度的余弦相似度，并将 loss 缺口、仿真成功率缺口和正向梯度相似度组合为域增益。基础比例按合格域样本数归一化，建议比例在最大放大倍数约束下归一化。

```text
loss_need     = max(0, (domain_loss - median_loss) / abs(median_loss))
success_need  = max(0, success_target - success_rate)
gradient_sim  = max(0, cosine(domain_gradient, benchmark_gradient))
gain              = exp(0.9 * gradient_sim) * (1 + 0.75 * loss_need + 0.5 * success_need)
p_recommended     = bounded_normalize(base_proportion * gain, max_ratio)
p_next            = normalize((1 - learning_rate) * p_now + learning_rate * p_recommended)
```

更新同时受最小样本数、质检通过率、单域最大放大倍数、有效样本量和总和约束。负梯度相似度不会自动增权，会标记为 `inspect_conflict`。

每个 feedback round 都把上一轮比例作为下一轮输入，输出 `curve`。曲线包含每个域的比例、加权 loss、加权仿真成功率、梯度相似度和 ESS。

## 没有合适数据时

如果没有合格域，输出状态为 `fallback_first_layer`，同时生成请求对象，目标层是 `entry_orchestration`。请求会列出缺失的 benchmark 梯度、loss、success rate、样本数和质检要求。这个状态表示平台需要返回第一层补采、重新接入或重新筛选数据。

```sh
PYTHONPATH=. .venv/bin/python -B -m pyramid domain-ratio \
  --domain-metrics path/to/domain_metrics.json \
  --rounds 5
```

结果写入 `workspace/ratio/domain_mix.json`。完整分析命令使用 `--domain-metrics` 时，还会把同一结果写入对应分析运行目录的 `domain_mix.json`，并在网页的“域级配比”章节展示域排序、比例建议和自回归曲线。

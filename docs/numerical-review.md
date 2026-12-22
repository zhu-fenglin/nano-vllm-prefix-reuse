# 数值复查 · 共享前缀后为什么会选中另一个 token

[项目首页](../README.md) · [实现说明](implementation.md) · [性能报告](benchmark.md)

**状态为 `REVIEW`。** 在单卡 A100、Qwen3-0.6B、BF16、eager 下，5 组输入共比较 35 个有效预测位置，其中 3 个位置的最高分 token ID 改变。重放实验可以稳定复现这些差异的部分来源。该比例无法估计真实回答的错误率。

## 对齐同一个预测位置

两版可能在不同轮次输出同一请求的首个 token。比较时按输入请求序号和生成位置对齐采样前的 logits，每轮强制追加相同的 token 701，避免后续输入分叉。无共享对照的 10 个位置逐元素一致。其余场景中，三个 Top-1 变化位置的前两名候选集合相同，其中一版恰好并列。

| 位置 | 基线 | 优化版 |
| --- | --- | --- |
| `shared512`，A 的 Prefill | 197 和 715 并列，取 197 | 715 领先 0.0625 |
| `chain`，B 首次 Decode | 323 领先 0.0625 | 320 和 323 并列，取 320 |
| `chunk`，B 首次 Decode | 715 领先 0.0625 | 323 和 715 并列，取 323 |

例如 `chunk` 中 715 的分数一直为 11.6875，323 从 11.625 上升至 11.6875。并列时 `argmax` 取先出现的下标，首选 ID 变成 323。分布差异很小也会改变排名。

## 将读缓存和批次形状分开检查

[三组对照](../tools/diagnostics/diagnose_prefix_gpu.py)保留基线调度，单独把 Prefill 的 Attention 输入从当前 K、V 张量切换到按块表读取的分页缓存。`shared512` 和 `chain` 在这组对照中复现了首选 ID 的变化，受测位置与优化版的总变差距离均为 0。`chunk` 仍选 715，需要继续检查。

在这个**两请求数值诊断**中，A 和 B 各 513 个 token，前 512 个相同，末位分别为 3001、3002。每轮额度为 384。这里的输入与评测工具中四请求的 `chunk` 调度检查不同。

| 版本 | 第 1 轮 | 第 2 轮 | 第 3 轮 | B 的末位在投影输入中的位置 |
| --- | --- | --- | --- | --- |
| 基线 | A 算 384 | A 算 129 | B 算 1 | 1 行中的第 0 行 |
| 优化版 | A 算 384 | A 算 129，B 算 1 | Prefill 已完成 | 130 行中的第 129 行 |

两版都算 514 个输入 token。固定 B 的末位 token 3002 和逻辑位置 512，逐步向前定位。

1. [检查 KV 写入](../tools/diagnostics/check_chunk_kv.py)。写入前 K、V 与按槽位读回的值相符。公共前缀 0～511 在 28 层中都相同，B 私有位置的缓存从第 2 层才出现差异。
2. [检查第 1 层算子](../tools/diagnostics/check_chunk_ops.py)。Embedding 和归一化输出相同。最早观测到差异的是同一次 QKV 投影，Q 有 4/2048 个元素不同，K 有 1/1024 个不同，V 全部相同。到 RoPE 后 K 的差异消失，Q 仍有 7 个元素不同。Attention 输出有 111/2048 个元素不同。
3. [单独重放投影](../tools/diagnostics/check_chunk_proj.py)。保留同一权重，把 B 的同一归一化向量分别送入单行矩阵和 130 个相同副本组成的矩阵。130 行内部各行结果一致。单行结果和基线一致，130 行的末行结果和优化版一致，跨形状最大绝对差为 0.001953125。

**为什么从缓存看会晚一层？** KV 缓存没有保存 Q。第 1 层即使读到相同的 K、V，Q 的差异也可能改变注意力输出，随后改变第 2 层的输入。只对比缓存会错过更早的差异。

数学上，矩阵乘法的每个输出行只依赖对应输入行和权重。重放把 A 的内容全部移除后，改变输入行数仍能复现这一处 BF16 投影差异。现有证据没有确定具体 CUDA 内核或归约顺序，也不能把全部后续差异都归因于该投影。

## 复查与计时分开运行

在模型、GPU 和项目依赖就绪后，从仓库根目录执行。`diagnose_prefix_gpu.py` 支持 `--model` 与 `--util`。其余三个脚本使用默认模型目录 `~/huggingface/Qwen3-0.6B`。投影脚本的 `--demo` 只演示随机输入。

```bash
(
    set -e
    export PYTHONPATH="$PWD/benchmarks/prefix_reuse:$PWD"
    for file in diagnose_prefix_gpu check_chunk_kv check_chunk_ops check_chunk_proj; do
        python -u "tools/diagnostics/$file.py"
    done
)
```

诊断会同步设备或复制张量，请单独运行[正式评测](../benchmarks/prefix_reuse/README.md)。[计时前检查](../benchmarks/prefix_reuse/bench_prefix_reviewed.py)会检查有限值、分布差异和已记录的候选变化。若出现新位置、候选或分差，先停止计时并复查。固定输出长度的性能测试只回答延迟与吞吐问题。

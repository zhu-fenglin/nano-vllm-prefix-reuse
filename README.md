# nano-vLLM · 同批前缀复用、流式输出与请求取消

当多条请求同时带着相同的系统提示词到达，第一条请求还没完成 Prefill，后面的请求能否直接复用它即将写入的 KV？

本项目基于 [GeeeekExplorer/nano-vllm 的 `bb823b3`](https://github.com/GeeeekExplorer/nano-vllm/tree/bb823b3e06983d71485a8e1f23715ebd87d98ef8)。上游已经支持历史前缀缓存。本分支把复用范围扩展到**同一轮 Prefill**，并支持逐 token 返回结果、单独取消请求和回收共享块引用。

在单卡 A100、Qwen3-0.6B 的一组四请求实验中，两版都计算了 640 个输入 token。优化版将两轮 Prefill 合并为一轮，**平均首 token 延迟降低 42.68%，输出吞吐量提高 6.71%**。当两版都能一轮完成 Prefill 时，即使少算了 70.59% 的输入 token，输出吞吐量也只提高了 0.14%。

[实现细节](docs/implementation.md) · [九组场景与测量方法](docs/benchmark.md) · [逐组计时数据](docs/paired-groups.csv) · [数值差异排查](docs/numerical-review.md) · [复现实验](benchmarks/prefix_reuse/README.md)

## 本分支改了什么

| 改动 | 关键行为 | 源码入口 |
| --- | --- | --- |
| 同批前缀复用 | 先查询历史缓存，再查询本轮计划写满的公共块。多个请求可引用同一物理块，私有尾部独立分配 | [Scheduler](nanovllm/engine/scheduler.py) · [BlockManager](nanovllm/engine/block_manager.py) |
| Token 级流式输出 | `step(stream=True)` 返回本步实际追加的 `(seq_id, token_id)`。分块 Prefill 尚未完成时允许空输出 | [LLMEngine](nanovllm/engine/llm_engine.py) · [文本增量解码](benchmarks/prefix_reuse/nanolab_gpu/checks.py) |
| 请求取消 | 两次 `step()` 之间可调用 `cancel_request(seq_id)`。仅释放该请求持有的引用，其他请求继续生成 | [请求状态](nanovllm/engine/sequence.py) · [取消测试](tests/test_scheduler_cancel.py) |
| 评测与诊断 | 生成可控共享前缀，配对回放两个版本，分别测量整批时间和逐 token 延迟，独立检查数值差异 | [回放](benchmarks/prefix_reuse/nanobench/runner.py) · [统计](benchmarks/prefix_reuse/report.py) · [诊断](tools/diagnostics/diagnose_prefix_gpu.py) |

## 共享的块由谁写，何时可以读

假设 A 和 B 的前 256 个 token 相同，最后各有一个不同的 token。块大小为 256，历史缓存为空。

| 请求 | 输入 | 物理块表 | 本轮实际计算 |
| --- | --- | --- | ---: |
| A | 公共前缀 P + 私有 token a | `[0, 1]` | 257 个 token |
| B | 公共前缀 P + 私有 token b | `[0, 2]` | 1 个 token |

1. **调度时确定谁负责写。** A 获得本轮计算额度后，调度器把将写满的块 0 登记到临时索引。B 命中后只需申请私有块 2。调度器仍需检查 token 预算和物理块容量。
2. **每层先写后读。** 沿用上游的 [Attention 实现](nanovllm/layers/attention.py)，同一 CUDA 流中先写入本层 K、V，再通过块表读取。B 在该层可以读到 A 写入的公共前缀。
3. **执行后发布与回收。** 临时索引只用于本轮调度，后处理才将已算完的完整块登记到历史缓存。如果 A 在首个 token 后取消，B 仍可继续 Decode。公共块的引用计数依次为 `2 → 1 → 0`。

两条请求同轮完成 Prefill 时，所需物理块从 4 个降到 3 个。若只有 3 个空闲块，基线需要等下一轮才能接纳 B。相关边界见[分配测试](tests/check_prefix_allocate.py)和[调度测试](tests/check_prefix_scheduler.py)。

## 什么时候能更快

![同样计算 640 个输入 token，基线先处理 A 再处理 B、C、D，优化版首轮处理全部四条请求，第二轮开始 Decode。](docs/schedule-640.png)

实验使用单卡 A100 80GB PCIe、Qwen3-0.6B、BF16、eager 模式。下表中每组有 4 条同时到达的请求，每条输入 544 个 token，其中 512 个为公共前缀，固定输出 16 个 token。每个场景预热 5 组，再测量 30 组配对样本。

| 每轮 token 预算 | 基线 → 优化版各轮 Prefill 量 | 平均首 token 延迟（TTFT） | 输出吞吐变化 |
| ---: | --- | ---: | ---: |
| 576 | `[544, 96] → [576, 64]` | 78.84 → 67.83 ms | −0.04% |
| **640** | **`[544, 96] → [640]`** | **77.42 → 44.37 ms** | **+6.71%** |
| 4096 | `[2176] → [640]` | 45.46 → 45.08 ms | +0.14% |

- **少一轮 Prefill 时，收益最明显。** 预算为 640 时，基线第二轮也能命中 A 发布的历史缓存。优化版让 B、C、D 提前一轮获得首个 token。30 组的整批耗时均下降，平均节省 44.73 ms。
- **部分请求提前返回时，还要看第二个 token。** 预算为 576 时，B 的首个 token 提前 44.92 ms，但调度器接着处理 C、D 的 Prefill，B 的首个输出间隔增加 45.02 ms。
- **没有整块可复用时，查询和登记仍有成本。** 另一组请求只共享 255 个 token，未填满一个块。平均 TTFT 增加 0.313 ms，配对均差的 95% Bootstrap 区间为增加 0.108 至 0.573 ms。

**对照范围**　性能实验比较包含取消与流式输出的基线 `5b84ceb` 和加入配置开关前的优化实现。当前分支已做[开关功能回归](tests/check_prefix_switch.py)。上表未测量同一提交下开关两种状态的性能差异。数据来自同时到达的合成请求，计时不含网络、分词与界面渲染。

## 如何检查共享是否正确

调度测试检查预算、块表、链式共享、跨轮补齐和取消后的引用计数。GPU 诊断按请求和生成位置对齐采样前的 logits，并强制两版追加相同 token，避免后续输入分叉。

**数值检查保留 `REVIEW`。** 35 个受测预测位置中有 3 个 Top-1 发生变化，三处都涉及最高分并列。切换分页 KV 读取路径复现了其中两处变化。第三处的分块场景中，共享前缀的 KV 在 28 层均一致，单独改变输入矩阵行数可复现第一层 QKV 投影差异。生成质量是否等价仍需独立评估。详见[逐层诊断与投影重放](docs/numerical-review.md)。

## 运行与复核

**无需 GPU 即可复算报告。** 下载仓库后，使用 Python 标准库运行[性能报告中的复算代码](docs/benchmark.md#无-gpu-复算)，可从 270 组配对数据计算各场景的平均 TTFT、整批耗时和输出吞吐变化。

**运行本分支。** 使用 Python 3.10–3.12 和兼容的 PyTorch、CUDA、FlashAttention 环境。进入本仓库根目录，安装本地源码。版本对照需要 Git 历史中包含 `5b84ceb`。

```bash
python -m pip install -e . pytest
export PYTHONPATH="$PWD/benchmarks/prefix_reuse:$PWD"
python -m pytest -q tests/test_scheduler_cancel.py
python tools/compare_prefix_versions.py
```

准备好本地模型和 GPU 后，可运行单请求流式演示。提前停止消费时，演示程序会取消尚未结束的请求。

```bash
PYTHONPATH="$PWD/benchmarks/prefix_reuse:$PWD" \
python -m nanolab_gpu stream --model "$HOME/huggingface/Qwen3-0.6B" \
    --prompt "为什么推理时需要缓存 KV？" --stop-after 8
```

同批复用[默认开启](nanovllm/config.py)。构造 `LLM(model_path, enable_batch_prefix_reuse=False)` 可关闭同批复用，保留历史前缀缓存。更多用法见[请求提交与取消示例](docs/implementation.md)和[配对评测命令](benchmarks/prefix_reuse/README.md)。

## 上游与许可

模型实现、Attention 算子和分块 KV 缓存沿用 [nano-vLLM](https://github.com/GeeeekExplorer/nano-vllm)。感谢 Xingkai Yu 和上游贡献者。参见[上游原始说明](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/README.md)与 [MIT License](LICENSE)。

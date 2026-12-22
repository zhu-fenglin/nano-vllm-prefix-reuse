# 一次请求怎样使用和释放共享 KV

[项目首页](../README.md) · [性能报告](benchmark.md) · [数值排查](numerical-review.md)

假设 A 和 B 的输入各有 257 个 token，前 256 个完全相同，最后一个各不相同。每个物理块能放 256 个 token，当前只有 3 个空闲块。若每条请求独占两个块，B 就要等待。让 A、B 共用首块后，3 块刚好够用。

| 时刻 | A 的块表 | B 的块表 | 公共块 0 的引用数 | 需要保证的条件 |
| --- | --- | --- | ---: | --- |
| A 获得本轮额度 | [0, 1] | — | 1 | 只有本轮能写满的块才可以登记 |
| B 接受同批计划 | [0, 1] | [0, 2] | 2 | B 跳过公共块，私有尾块独立 |
| 本轮执行完后取消 A | 已释放 | [0, 2] | 1 | B 仍能读取块 0 |
| B 正常结束 | 已释放 | 已释放 | 0 | 块 0 可以再次分配 |

两条请求这一轮的工作量分别为 257 和 1。对应的可执行检查见 [分配测试](../tests/check_prefix_allocate.py) 与 [调度测试](../tests/check_prefix_scheduler.py)。

## 从提交到取消

[LLMEngine](../nanovllm/engine/llm_engine.py) 用 `seq_id` 关联输入、流式输出和取消操作。下面的函数接收一个空闲的 `LLM` 实例。它提交两条请求，在 A 返回首个 token 后取消 A，继续驱动 B 到完成。

```python
from nanovllm import SamplingParams


def cancel_after_first(engine):
    params = SamplingParams(max_tokens=4, ignore_eos=True)
    prefix = list(range(1000, 1256))
    a = engine.add_request(prefix + [2001], params)
    b = engine.add_request(prefix + [2002], params)
    tokens = {a: [], b: []}
    cancelled = False
    while not engine.is_finished():
        outputs, work = engine.step(stream=True)
        for request_id, token in outputs:
            tokens[request_id].append(token)
        if tokens[a] and not cancelled:
            cancelled = engine.cancel_request(a)
            if not cancelled:
                raise RuntimeError("未能在迭代边界取消 A")
    assert len(tokens[a]) == 1 and len(tokens[b]) == 4
    return tokens
```

- `step(stream=True)` 只返回本次实际新增的 `(seq_id, token_id)`。分块 Prefill 尚未结束时，`outputs` 可以为空。默认模式返回本步正常完成请求的完整输出。
- `work` 为正时是本步实际调度的 Prefill token 数，为负时绝对值是本步 Decode 的序列数。不要用它代替实际输出数。
- [调度器](../nanovllm/engine/scheduler.py) 从等待队列和运行队列查找请求。取消成功后，状态变为 `CANCELLED`，释放其块引用并移出队列。已完成、已取消、未知 ID 和仍有调度额度的请求返回 `False`。使用方应在两次 `step()` 之间调用，不能依赖它中断正在运行的 GPU 工作。
- 引擎的 `is_finished()` 表示两个队列都为空。单条请求的取消状态与正常结束状态应分别统计。

## 同批共享的时序

[BlockManager](../nanovllm/engine/block_manager.py) 维护历史缓存，Scheduler 在每轮 Prefill 另建临时字典 `batch_prefix_cache`。后者只描述**本轮已获调度且计划写满的块**。两者的生效时点不同。

1. **查计划。** `plan_allocation` 从首块开始，沿前缀逐块计算链式哈希。优先查历史缓存，再查本批索引并核对 token。遇到缺失就停止。查询阶段保持块表、引用计数、空闲队列和索引不变。
2. **核预算。** 计划返回物理块列表和最后命中块的哈希。`([], -1)` 表示可以分配但没有命中，`(None, -1)` 表示当前容量不足。命中仍被占用的块可以少申请一块。命中已空闲的历史块仍要从空闲队列中取回它。只有本轮首条请求可以分块，后续请求需要一次容纳全部未命中的输入。
3. **落实分配。** `allocate_from_plan` 先让命中的空闲块恢复使用并增加引用，再分配私有块，避免为尾部申请新块时覆盖刚命中的历史块。已缓存 token 数按命中块数计算。
4. **登记本批计划。** 确定本轮 `num_scheduled_tokens` 后，`register_batch_prefix` 只登记这一步将补齐的整块。前序块尚无历史哈希时，使用查询返回的 `matched_hash` 延续哈希链。因此 C 可以同时复用 A 负责的 P 和 B 负责的 Q。
5. **执行后发布。** 同批请求的块表指向同一个公共物理块。模型执行写入 KV 后，后处理才将已完成的块发布到历史缓存。下一轮不继承上一轮的临时字典。

**完整末块的两种角色。** 当前请求需要保留最后的采样位置，因此查询时跳过自己的末块，即便它恰好已满。但它本轮写满的末块可以成为更长请求的公共前缀。例如 A 只有 256 个 token，B 有相同的 256 个再加 1 个。A 仍需算完整个块，B 可以只算末位。

**跨轮补齐。** 若上一轮已处理 384 个 token，第一个块的 256 个已发布，第二个块只有 128 个。本轮再处理 128 个才可将第二块登记到本批。后来的请求可由历史索引命中第一块、再由同批索引命中第二块。详见 [链式与分块登记测试](../tests/check_prefix_register.py)。

## 开关、依赖和边界

构造 `LLM(model_path, enable_batch_prefix_reuse=False)` 可以保留历史缓存并关闭本批登记。开启时，第一条请求看到的临时索引是空字典。关闭时传入 `None`。判断条件使用 `is not None`，否则会跳过第一次登记。

| 检查入口 | 覆盖范围 |
| --- | --- |
| [取消测试](../tests/test_scheduler_cancel.py) | 等待、分块、运行中请求，重复取消和调度期间拒绝取消 |
| [计划查询](../tests/check_prefix_plan.py) | 查询无副作用、容量边界和末块规则 |
| [开关回归](../tests/check_prefix_switch.py) | 默认值、关闭与开启共 19 项，模拟模型执行与采样 |
| [版本对照](../tools/compare_prefix_versions.py) | 从 Git 读取基线，在独立解释器中分别运行两版调度 |
| [单卡检查](../benchmarks/prefix_reuse/nanolab_gpu/checks.py) | 共享块释放、分块取消和流式提前停止 |

从仓库根目录执行 `PYTHONPATH="$PWD" python tests/check_prefix_switch.py` 时，需有默认目录 `~/huggingface/Qwen3-0.6B` 及其配置文件。脚本使用模拟模型执行器，不能据此评估 GPU 性能。单卡演示可执行 `PYTHONPATH="$PWD/benchmarks/prefix_reuse:$PWD" python -m nanolab_gpu cancel`。该演示需要完整模型和可用 GPU。

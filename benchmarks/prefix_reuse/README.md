# 同批前缀复用评测

这套工具对比旧版调度器与当前工作区调度器，观察共享前缀何时能减少 Prefill 轮次，以及逐步记录时间对测量结果的影响。每组提交 4 条同时到达的请求，每条输入 544 个 token。请在 nano-vLLM 仓库根目录运行下列命令。

## 先做离线验证

需要 Python 3.10 或更高版本。汇总依赖 NumPy 1.22 或更高版本。下面几项不会加载模型。

```bash
b=benchmarks/prefix_reuse
python "$b/benchmark.py" --help
python "$b/check_request_generator.py"
python "$b/check_request_runner.py"
python "$b/check_request_analyzer.py"
```

生成器固定请求 ID 后调整顺序。回放测试使用模拟时钟，检查共用到达时间、空输出、同一步返回时间，以及轻量计时的两次同步。分析测试覆盖单个 token、多个 token 和无输出。

对已有正式实验文件，可在临时目录复算以保留旧报告。汇总程序读取输入并在同目录写入同名前缀的 `_report.json`、`_report.csv`。重复使用相同目录和文件名会更新这两份输出。

```bash
(
    set -e
    out=$(mktemp -d)
    raw=benchmark_20261221_152643.jsonl
    cp "$raw" "$out/"
    python benchmarks/prefix_reuse/report.py "$out/$raw"
    echo "$out"
)
```

原始 A100 正式数据包含 9 个场景，每场景预热 5 组，正式测量 30 组。复算 `shared640` 时平均 TTFT 节省 33.044 ms，整批节省 44.732 ms，输出吞吐提高 6.71%。这些值仅用于核对同一份原始数据。原始数据由使用者另行保管。

## 如何解读四次回放

| 标签 | 调度器 | 记录方式 |
| --- | --- | --- |
| T1 | 旧版 | 仅统计输出数与整批时间 |
| T2 | 旧版 | 保存每步返回时间 |
| T3 | 当前工作区 | 仅统计输出数与整批时间 |
| T4 | 当前工作区 | 保存每步返回时间 |

每组共用请求和种子，每次回放前重建调度器。计时前后同步当前 GPU。用 T1 − T3 估算整批节省，用 T2 和 T4 的请求记录计算 TTFT、ITL、TPOT。两种计时方式的收益之差为 (T2 − T4) − (T1 − T3)。报告按完整实验组进行配对自助抽样，保留同组请求间的相关性。

## 单卡测量

需要安装本仓库的推理依赖，准备好 CUDA 设备、模型目录 `~/huggingface/Qwen3-0.6B` 以及含有 `5b84ceb` 的 Git 历史。版本加载器从该提交取回并校验调度器和块管理器。当前端读取工作区源码，运行前应记录 Git 状态。

```bash
export PYTHONPATH="$PWD"
b=benchmarks/prefix_reuse
git status --short --untracked-files=no
git rev-parse HEAD
python -u "$b/check_prefix_trace.py"
```

确认调度轨迹与数值检查结果后，再单独运行计时。正式计时不使用跟踪补丁。`--case all` 选择 9 个正式场景，额外的分块案例单独用 `--case chunk`。程序拒绝覆写已有 JSONL。

```bash
PYTHONPATH="$PWD" python -u benchmarks/prefix_reuse/benchmark.py \
    --case all --warmup 5 --groups 30 --output-tokens 16 --seed 2026
```

历史 A100 正式实验使用加开关前的优化实现。其 JSONL 首行中两个工作区文件的 Git 对象标识前缀为 `scheduler.py 1aa6fd405979`、`block_manager.py 3981cfc40d25`。在加开关后的工作区重新运行会产生新的版本组合。若要测量同一版本开关的开销，需另外设计对照。数值标记 `REVIEW` 表示命中了已复核的首选 token 差异，性能数据无法证明输出完全一致。

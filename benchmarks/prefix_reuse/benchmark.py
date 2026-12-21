"""单卡同批前缀复用对照。先读 run_once 和 run_group，最后看 main。"""
import argparse
from dataclasses import asdict
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import random
from statistics import fmean
from time import perf_counter

from check_nanobench_gpu import check_idle
from check_prefix_trace import CASES, requests_for, reset
from nanobench.analyzer import analyze_request
from nanobench.runner import run_batch, run_batch_minimal


# 标签固定，执行顺序可以变。versions() 返回 (旧版调度器类, 新版调度器类)。
#               版本下标  逐步记录
MODES = {"T1": (0, False), "T2": (0, True),
         "T3": (1, False), "T4": (1, True)}


def run_once(engine, requests, sampling, recorded):
    """一次回放。调用前已经选好调度器，并准备好同一份输入。"""
    import torch

    metrics = []
    if not recorded:  # T1 或 T3，函数内部已有首尾同步和计时。
        counts, total_ms = run_batch_minimal(engine, requests, sampling)
    else:             # T2 或 T4，整批起点用 runner 记下的共同到达时间。
        torch.cuda.synchronize()
        results, submitted = run_batch(engine, requests, sampling)
        torch.cuda.synchronize()
        end = perf_counter()

        # 从这里开始才计算各项指标，分析时间不计入回放。
        arrival = results[requests[0].request_id].arrival_time
        total_ms = (end - arrival) * 1000
        counts = {rid: len(result.token_times) for rid, result in results.items()}
        for request in requests:
            result = results[request.request_id]
            times = result.token_times
            if result.arrival_time != arrival or not times or not arrival <= submitted <= times[0] <= times[-1] <= end:
                raise ValueError(f"请求 {request.request_id} 的首尾时间或输出异常")
            if any(not math.isfinite(t) or t <= prev for prev, t in zip(times, times[1:])):
                raise ValueError(f"请求 {request.request_id} 的时间戳未递增")
            metrics.append(asdict(analyze_request(result)))

    check_idle(engine)
    expected = {request.request_id: sampling.max_tokens for request in requests}
    if counts != expected or not math.isfinite(total_ms) or total_ms <= 0:
        raise ValueError(f"输出长度或整批时间异常，counts={counts}, total_ms={total_ms}")
    row = dict(total_ms=total_ms, counts=counts, output_tokens=sum(counts.values()))
    if recorded:
        row.update(arrival_s=arrival, submitted_s=submitted, end_s=end, metrics=metrics,
                   token_times_s={rid: r.token_times for rid, r in results.items()})
    return row


def run_group(engine, classes, case, seed, order, output_tokens, runs):
    """同一组只生成一次请求。每次运行前重建调度器，避免上一批的缓存泄漏。"""
    import torch
    from nanolab_gpu.checks import params

    requests = requests_for(case, seed)
    prompts = [r.token_ids for r in requests]
    input_hash = hashlib.sha256(json.dumps(prompts).encode()).hexdigest()
    for label in order:
        version, recorded = MODES[label]
        reset(engine, classes[version], case, requests, params)
        torch.manual_seed(seed)
        runs[label] = run_once(engine, requests, params(output_tokens), recorded)

    # 计时之外计算差值。正值表示新版省时，bias_ms 为记录使收益多出多少。
    t1, t2, t3, t4 = (runs[key]["total_ms"] for key in ("T1", "T2", "T3", "T4"))
    old_ttft = fmean(m["ttft_ms"] for m in runs["T2"]["metrics"])
    new_ttft = fmean(m["ttft_ms"] for m in runs["T4"]["metrics"])
    return dict(request_ids=[r.request_id for r in requests], input_hash=input_hash,
                saved_ms=t1-t3, recorded_saved_ms=t2-t4,
                old_overhead_ms=t2-t1, new_overhead_ms=t4-t3,
                bias_ms=(t2-t1)-(t4-t3), ttft_saved_ms=old_ttft-new_ttft)


def balanced_orders(n, rng):
    """每种记录方式下，两版各有一半机会先跑。记录方式的先后也要平衡。"""
    new_first = [i % 2 for i in range(n)]
    recorded_first = new_first.copy()
    rng.shuffle(new_first)
    rng.shuffle(recorded_first)
    orders = []
    for swap_version, swap_mode in zip(new_first, recorded_first):
        minimal, recorded = ["T1", "T3"], ["T2", "T4"]
        if swap_version:
            minimal.reverse()
            recorded.reverse()
        orders.append(recorded + minimal if swap_mode else minimal + recorded)
    return orders


def benchmark(engine, classes, cases, args, file):
    """每个场景先热身，再正式计时。保留每一组的原始结果和失败原因。"""
    rng = random.Random(args.seed)
    for case in cases:
        orders = balanced_orders(args.warmup, rng) + balanced_orders(args.groups, rng)
        measured = []
        for rep, order in enumerate(orders, start=-args.warmup):
            seed = args.seed + rep
            row = dict(kind="group", case=case.name, rep=rep, warmup=rep < 0,
                       order=order, seed=seed, runs={})
            try:
                row.update(run_group(engine, classes, case, seed, order, args.output_tokens, row["runs"]))
            except Exception as exc:
                failed_at = next((key for key in order if key not in row["runs"]), "summary")
                row.update(error=repr(exc), failed_at=failed_at)
                print(json.dumps(row, ensure_ascii=False), file=file, flush=True)
                raise
            print(json.dumps(row, allow_nan=False), file=file, flush=True)
            if rep >= 0:
                measured.append(row)
                times = " ".join(f"{key}={row['runs'][key]['total_ms']:.3f}" for key in MODES)
                print(f"{case.name} group={rep} order={','.join(order)} ms {times}")

        # 仅快速预览。小样本均值不能证明加速，正式分析需要保留整组配对。
        summary = {key: fmean(row[key] for row in measured)
                   for key in ("saved_ms", "recorded_saved_ms", "bias_ms", "ttft_saved_ms")}
        for label in ("T1", "T3"):
            runs = [row["runs"][label] for row in measured]
            summary[label + "_output_tps"] = 1000 * sum(r["output_tokens"] for r in runs) / sum(r["total_ms"] for r in runs)
        print(f"PREVIEW {case.name} " + " ".join(f"{k}={v:.3f}" for k, v in summary.items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=[c.name for c in CASES] + ["all"], default="shared640",
                        help="all 运行方案中的 9 个场景，chunk 另选")
    parser.add_argument("--groups", type=int, default=2, help="正式组数，每组四次回放")
    parser.add_argument("--warmup", type=int, default=1, help="热身组数")
    parser.add_argument("--output-tokens", type=int, default=16)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out", type=Path, default=Path(datetime.now().strftime("benchmark_%Y%m%d_%H%M%S.jsonl")))
    args = parser.parse_args()
    if not __debug__ or args.groups < 1 or args.warmup < 0 or not 1 <= args.output_tokens <= 480:
        parser.error("请启用断言，组数为正，热身组数非负，输出长度在 1 到 480 之间")
    if args.out.exists():
        parser.error(f"请使用新的输出文件名，{args.out} 已存在")
    cases = [c for c in CASES if c.name == args.case or (args.case == "all" and c.name != "chunk")]

    # 从当前仓库读取模型代码和 Git 基线。
    import torch
    from nanovllm import LLM
    import nanolab_gpu.versions as versions
    from bench_prefix_reviewed import preflight

    versions.ROOT = Path.cwd().resolve()
    classes = versions.versions()
    model = Path("~/huggingface/Qwen3-0.6B").expanduser().resolve(strict=True)
    free, total = torch.cuda.mem_get_info()
    util = (total - free + min(6 * 1024**3, free * 0.8)) / total
    engine = LLM(str(model), enforce_eager=True, tensor_parallel_size=1, max_num_seqs=4,
                 max_num_batched_tokens=4096, max_model_len=1024, gpu_memory_utilization=util)
    status, changes = preflight(engine)
    cfg = engine.model_runner.config
    meta = dict(kind="meta", cases=[asdict(c) for c in cases], groups=args.groups,
                warmup=args.warmup, seed=args.seed, output_tokens=args.output_tokens,
                modes=MODES, baseline=versions.BASE, current={
                    name: versions.blob_id((versions.ROOT / "nanovllm/engine" / name).read_bytes())
                    for name in ("scheduler.py", "block_manager.py")},
                model=str(model), gpu=torch.cuda.get_device_name(0), torch=str(torch.__version__),
                cuda=torch.version.cuda, eager=True, block_size=cfg.kvcache_block_size,
                blocks=cfg.num_kvcache_blocks, dtype=str(engine.model_runner.kv_cache.dtype),
                numeric_status=status, reviewed_positions=changes)
    print(f"out={args.out} cases={len(cases)} warmup={args.warmup} groups={args.groups}")
    with args.out.open("x", encoding="utf-8") as file:
        print(json.dumps(meta), file=file, flush=True)
        benchmark(engine, classes, cases, args, file)
    print(f"BENCH_DONE numeric_status={status} out={args.out}")


if __name__ == "__main__":
    main()

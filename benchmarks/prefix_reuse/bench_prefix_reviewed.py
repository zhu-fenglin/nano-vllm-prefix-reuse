"""单卡同批前缀复用初测。与 nanolab_gpu/ 并列运行，保留原 verify 的 REVIEW。"""
import argparse
import json
import math
from datetime import datetime
from pathlib import Path
from statistics import median

import torch


# 取自 prefix_gpu_diagnose.log。键为场景、请求和生成位置。
# 值为两版的首选 ID，以及按这两个 ID 的顺序计算的两版有符号分差。
REVIEWED = {
    ("shared512", 0, 0): (197, 715, 0.0, -0.0625),
    ("chain", 1, 1): (323, 320, 0.0625, 0.0),
    ("chunk", 1, 1): (715, 323, 0.0625, 0.0),
}


def check_case(name, old, new):
    if old.keys() != new.keys():
        raise RuntimeError(f"{name} 两版的请求或生成位置未对齐")
    keys = sorted(old)
    a, b = (torch.stack([rows[k] for k in keys]) for rows in (old, new))
    assert a.shape == b.shape and a.ndim == 2
    tv = (a.softmax(-1) - b.softmax(-1)).abs().sum(-1) / 2
    print(f"check={name} rows={len(keys)} max_TV={tv.max().item():.8g} "
          f"max_abs={(a-b).abs().max().item():.8g}")
    # 与原 verify 沿用同一初筛上限。它不能证明生成质量等价。
    if not torch.isfinite(tv).all() or tv.max().item() > 0.05:
        raise RuntimeError(f"{name} 数值超出原初筛范围")
    if name == "independent" and not torch.equal(a, b):
        raise RuntimeError("无共享对照的 logits 发生变化，先复查")
    changes = []
    for i in (a.argmax(-1) != b.argmax(-1)).nonzero().flatten().tolist():
        x, y = a[i], b[i]
        u, v = x.argmax().item(), y.argmax().item()
        key = (name, *keys[i])
        observed = (u, v, (x[u] - x[v]).item(), (y[u] - y[v]).item())
        print(f"REVIEW position={key} top1_and_gaps={observed}")
        if REVIEWED.get(key) != observed:
            raise RuntimeError("发现未复查的首选 ID 变化或分差")
        for logits in (x, y):
            if set(logits.topk(2).indices.tolist()) != {u, v} or (logits == logits.max()).sum() > 2:
                raise RuntimeError(f"{key} 前两名或并列情况已变化")
        changes.append(key)
    return changes


def preflight(engine):
    from nanolab_gpu.measure import cases, trace

    cfg = engine.model_runner.config
    assert cfg.kvcache_block_size == 256 and cfg.num_kvcache_blocks >= 12
    # trace 保留原实验的强制追加 701、槽位、调度、取消和引用回收检查。
    changes, total = [], 0
    for name, prompts, budget, plan0, plan1 in cases():
        old = trace(engine, False, name, prompts, budget, plan0)
        new = trace(engine, True, name, prompts, budget, plan1)
        changes.extend(check_case(name, old, new))
        total += len(old)
    assert total == 35
    status = "REVIEW" if changes else "NO_TOP1_CHANGE"
    print(f"numeric_status={status} top1_changes={len(changes)}/{total} performance_only=True")
    return status, changes


def summary(rows):
    ttft = sorted(t for row in rows for t in row["ttft_ms"])
    sec = sum(row["total_ms"] for row in rows) / 1000
    done = sum(row["success"] for row in rows)
    return dict(batches=len(rows), success_rate=done / sum(row["requested"] for row in rows),
                prefill=rows[0]["prefill"], reused=rows[0]["reused"], reuse_ratio=rows[0]["reuse_ratio"],
                ttft_p50_ms=median(ttft), ttft_p95_ms=ttft[math.ceil(len(ttft) * 0.95) - 1],
                tpot_p50_ms=median(t for row in rows for t in row["tpot_ms"]),
                batch_median_ms=median(row["total_ms"] for row in rows), total_s=sec,
                output_tps=sum(row["output_tokens"] for row in rows) / sec, requests_s=done / sec)


def run(engine, repeats, out, meta):
    from nanolab_gpu.checks import check_idle
    from nanolab_gpu.measure import trial

    # trial 使用真实采样和全新调度器。每轮重置相同的随机种子，计时中不挂钩子。
    with out.open("x", encoding="utf-8") as fp:
        for shared in (False, True):
            groups = {False: [], True: []}
            for rep in range(-2, repeats):
                for enabled in ((False, True) if rep % 2 == 0 else (True, False)):
                    seed = 2026 + rep
                    record = dict(**meta, shared=shared, enabled=enabled, rep=rep, seed=seed)
                    try:
                        torch.manual_seed(seed)
                        row = trial(engine, shared, enabled)
                        record.update(row)
                        check_idle(engine)
                        if not row["step_plan_ok"] or row["output_lengths"] != [16] * 4 or row["success"] != 4:
                            raise RuntimeError("调度量或输出长度异常，停止本次比较")
                    except Exception as exc:
                        print(json.dumps(dict(record, error=repr(exc)), ensure_ascii=False), file=fp, flush=True)
                        raise
                    print(json.dumps(record), file=fp, flush=True)
                    if rep >= 0:
                        groups[enabled].append(row)
            label = "shared512" if shared else "independent"
            old, new = (summary(groups[k]) for k in (False, True))
            for version, metrics in (("baseline", old), ("current", new)):
                print(f"case={label} version={version} " + json.dumps(metrics))
            print(f"case={label} current_vs_baseline "
                  f"TTFT_p50_change={new['ttft_p50_ms']/old['ttft_p50_ms']-1:+.2%} "
                  f"output_tps_change={new['output_tps']/old['output_tps']-1:+.2%} "
                  f"total_time_change={new['total_s']/old['total_s']-1:+.2%}")


def main():
    from nanolab_gpu.versions import versions
    from nanovllm import LLM

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--out", type=Path, default=Path(datetime.now().strftime("prefix_trials_%Y%m%d_%H%M%S.jsonl")))
    args = parser.parse_args()
    if not __debug__ or args.repeats < 1 or args.out.exists():
        parser.error("请启用断言，使用正数轮次和未占用的输出文件名")
    versions()
    model = Path("~/huggingface/Qwen3-0.6B").expanduser().resolve(strict=True)
    free, total = torch.cuda.mem_get_info()
    util = (total - free + min(6 * 1024**3, free * 0.8)) / total
    meta = dict(model=str(model), torch_version=str(torch.__version__), cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(0), eager=True)
    print(f"env={json.dumps(meta)} util={util:.5f} out={args.out}")
    engine = LLM(str(model), enforce_eager=True, tensor_parallel_size=1, max_num_seqs=4,
                 max_num_batched_tokens=4096, max_model_len=1024, gpu_memory_utilization=util)
    meta["kv_dtype"] = str(engine.model_runner.kv_cache.dtype)
    print("kv_dtype=" + meta["kv_dtype"])
    meta["numeric_status"], meta["reviewed_positions"] = preflight(engine)
    run(engine, args.repeats, args.out, meta)
    print(f"TIMING_DONE numeric_status={meta['numeric_status']} out={args.out}")


if __name__ == "__main__":
    main()

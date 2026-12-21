"""单卡离线验证与计时。两版使用同一模型和独立的调度器实例。"""
import json
import math
import statistics
from time import perf_counter

import torch
from nanovllm.utils.context import get_context
from .versions import versions
from .checks import check_idle, params


def inputs(shared):
    # 各请求 512 + 32 个 token。控制组只改变前缀，尾部逐请求保持不变。
    return [[1000 + j + (0 if shared else 600 * i) for j in range(512)]
            + list(range(5000 + i * 40, 5032 + i * 40)) for i in range(4)]


def reset(engine, enabled):
    check_idle(engine)
    old, current = versions()
    cls = current if enabled else old
    engine.scheduler = cls(engine.model_runner.config)


def cases():
    # 每项给出两版到所有请求拿到第一个 token 为止，每轮应调度的 token 数。
    p = list(range(1000, 1256))
    q = list(range(1300, 1556))
    pair = [p + [3001], p + [3002]]
    long_pair = [p + q + [3001], p + q + [3002]]
    yield "independent", inputs(False), 4096, [2176], [2176]
    yield "pair", pair, 4096, [514], [258]
    yield "shared512", inputs(True), 4096, [2176], [640]
    yield "chain", [p, *long_pair], 4096, [1282], [514]
    yield "chunk", long_pair, 384, [384, 129, 1], [384, 130]


def trace(engine, enabled, name, prompts, budget, expected):
    """同步 step 后按请求序号和生成位置配对，允许同一请求在两版不同轮次入批。"""
    reset(engine, enabled)
    s, runner = engine.scheduler, engine.model_runner
    s.max_num_batched_tokens = budget
    bm = s.block_manager
    # 仅验证时清除旧数据，防止前一版留在相同物理地址的 KV 掩盖漏写。
    runner.kv_cache.zero_()
    ids = [engine.add_request(prompt.copy(), params(3)) for prompt in prompts]
    index = {rid: i for i, rid in enumerate(ids)}
    rows, work_log = {}, []
    original = runner.sampler
    captured = []

    def capture(logits, temperatures):
        ctx = get_context()
        slots = ctx.slot_mapping.tolist()
        assert len(slots) == len(set(slots)), f"{name} 同一轮有重复的 KV 写入位置"
        assert slots and min(slots) >= 0 and max(slots) < len(bm.blocks) * s.block_size
        assert logits.ndim == 2 and len(logits) == len(temperatures)
        captured.append((logits.detach().float().cpu().clone(), len(slots), ctx.is_prefill))
        # 两版都强制追加相同的 token，让后续 Decode 的输入保持一致。
        return torch.full((len(logits),), 701, device=logits.device, dtype=torch.long)

    def step(position):
        output, work = engine.step(stream=True)
        work_log.append(work)
        assert len(captured) == 1, (name, "采样次数", len(captured))
        logits, written, prefill = captured.pop()
        assert prefill == (position == 0) and written == abs(work), (name, work, written)
        assert torch.isfinite(logits).all(), f"{name} 发现非有限 logits"
        if not output:
            # chunk 第一轮仅写入前 384 个 token，采样位置的输出会被 postprocess 丢弃。
            assert name == "chunk" and work_log == [384] and len(logits) == 1
            return
        assert len(output) == len(logits), (name, len(output), len(logits))
        for (rid, token), row in zip(output, logits):
            key = (index[rid], position)
            assert token == 701 and key not in rows, (name, key)
            rows[key] = row

    runner.sampler = capture
    try:
        for _ in expected:
            step(0)
        assert work_log == expected, (name, "预期", expected, "实际", work_log)
        assert set(rows) == {(i, 0) for i in range(len(ids))}, (name, list(rows))
        assert [seq.seq_id for seq in s.running] == ids and not s.waiting
        shared = bm.blocks[s.running[0].block_table[0]]
        refs = [shared.ref_count]
        # 旧版 chunk 中 A、B 分批，B 也能复用历史块。
        reused = name == "chunk" or (enabled and name != "independent")
        assert refs[0] == (len(ids) if reused else 1), (name, refs)
        ok = engine.cancel_request(ids[0])
        refs.append(shared.ref_count)
        assert ok and refs[1] == refs[0] - 1
        for pos in (1, 2):
            step(pos)
        refs.append(shared.ref_count)
        assert refs[-1] == 0 and work_log[-2:] == [1 - len(ids)] * 2
        assert set(rows) == {(i, j) for i in range(len(ids)) for j in range(3) if i or not j}
        check_idle(engine)
        label = "current" if enabled else "baseline"
        print(f"case={name} version={label} work={work_log} refs={refs} rows={len(rows)}")
        return rows
    finally:
        runner.sampler = original


def verify(engine):
    """对照一轮完整 Prefill 的输出以及取消首请求后的两步 Decode。"""
    assert engine.model_runner.config.kvcache_block_size == 256
    if engine.model_runner.config.num_kvcache_blocks < 12:
        raise RuntimeError("本实验需要至少 12 个可用物理块")
    review = 0
    for name, prompts, budget, old_plan, new_plan in cases():
        before = trace(engine, False, name, prompts, budget, old_plan)
        after = trace(engine, True, name, prompts, budget, new_plan)
        assert before.keys() == after.keys(), (name, "两版产生的请求或位置不同")
        for position, stage in enumerate(("prefill", "decode1", "decode2")):
            keys = sorted(k for k in before if k[1] == position)
            a = torch.stack([before[k] for k in keys])
            b = torch.stack([after[k] for k in keys])
            assert a.shape == b.shape
            gap = (a - b).abs()
            dist = (a.softmax(-1) - b.softmax(-1)).abs().sum(-1) / 2
            different = a.argmax(-1) != b.argmax(-1)
            changed = [k[0] for k, diff in zip(keys, different.tolist()) if diff]
            review += len(changed)
            print(f"case={name} stage={stage} rows={len(keys)} max_abs={gap.max().item():.6g} "
                  f"max_TV={dist.max().item():.6g} worst_req={keys[dist.argmax().item()][0]} "
                  f"top1_diff={len(changed)} changed={changed}")
            if not torch.isfinite(dist).all() or dist.max().item() > 0.05:
                raise RuntimeError(f"{name}/{stage} 概率分布差异超出初筛范围，先检查位置与 KV 读写")
    print("REVIEW top1 变化，需检查具体请求" if review else "PASS logits smoke check")
    return review == 0


def trial(engine, shared, enabled, cuda_events=False):
    reset(engine, enabled)
    prompts = inputs(shared)
    sp = params(16)
    if cuda_events:
        begin, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        begin.record()
        end.record()
    torch.cuda.synchronize()
    t0 = perf_counter()
    ids = [engine.add_request(p, sp) for p in prompts]
    times = {rid: [] for rid in ids}
    work = []
    if cuda_events:
        begin.record()
    for i in range(16):
        if engine.is_finished():
            break
        output, n = engine.step(stream=True)
        if cuda_events and i == 0:
            end.record()
        now = (perf_counter() - t0) * 1000
        work.append(n)
        for rid, _ in output:
            times[rid].append(now)
    torch.cuda.synchronize()
    elapsed = perf_counter() - t0
    done = sum(len(t) == 16 for t in times.values())
    expected = [640 if enabled and shared else 2176] + [-4]*15
    total = sum(map(len, times.values()))
    prefill = sum(n for n in work if n > 0)
    return dict(shared=shared, enabled=enabled, success=done, requested=len(ids),
                total_ms=elapsed*1000, output_tokens=total, output_tps=total/elapsed,
                requests_s=done/elapsed, ttft_ms=[t[0] for t in times.values() if t],
                tpot_ms=[(t[-1]-t[0])/(len(t)-1) for t in times.values() if len(t)>1],
                prefill=prefill, reused=2176-prefill, reuse_ratio=1-prefill/2176,
                step_plan_ok=work == expected, output_lengths=[len(t) for t in times.values()],
                work=work, first_step_cuda_ms=begin.elapsed_time(end) if cuda_events else None)


def benchmark(engine, repeats, path):
    if not verify(engine):
        raise RuntimeError("先复查 top1 变化，再进行性能计时")
    # 交替基线/实验，热身和 CUDA Event 诊断不进入主统计。
    with open(path, "x", encoding="utf-8") as fp:
        for shared in (False, True):
            rows = []
            for rep in range(-2, repeats):
                for enabled in ((False, True) if rep % 2 == 0 else (True, False)):
                    try:
                        row = trial(engine, shared, enabled, cuda_events=(rep == -1))
                        check_idle(engine)
                    except Exception as exc:
                        print(json.dumps(dict(rep=rep, shared=shared, enabled=enabled,
                                              error=repr(exc))), file=fp, flush=True)
                        raise
                    print(json.dumps(dict(rep=rep, **row)), file=fp, flush=True)
                    if not row["step_plan_ok"] or row["success"] != 4:
                        print("WARN 批次未按预期运行，保留失败记录")
                    if rep >= 0:
                        rows.append(row)
            for enabled in (False, True):
                group = [r for r in rows if r["enabled"] == enabled]
                done = sum(r["success"] for r in group)
                if any(not r["step_plan_ok"] or r["success"] != 4 for r in group):
                    print(json.dumps(dict(shared=shared, enabled=enabled, batches=repeats,
                                          success_rate=done/(4*repeats), valid_for_comparison=False)))
                    continue
                ttft = sorted(v for r in group for v in r["ttft_ms"])
                sec = sum(r["total_ms"] for r in group)/1000
                print(json.dumps(dict(shared=shared, enabled=enabled, batches=repeats,
                    success_rate=done/(4*repeats), requests_s=done/sec,
                    output_tps=sum(r["output_tokens"] for r in group)/sec,
                    ttft_p50_ms=statistics.median(ttft), ttft_p95_ms=ttft[math.ceil(.95*len(ttft))-1],
                    tpot_p50_ms=statistics.median(v for r in group for v in r["tpot_ms"]),
                    batch_median_ms=statistics.median(r["total_ms"] for r in group),
                    total_s=sec, reused_per_batch=group[0]["reused"], reuse_ratio=group[0]["reuse_ratio"])))

"""与已有 nanolab_gpu/ 并列，运行 python -u diagnose_prefix_gpu.py。

只诊断出现过 Top-1 变化的三组。复用 verify 的输入、强制 token 701 和取消时机。
临时检查张量会同步 GPU，这里的运行时间没有性能含义。
"""
import argparse
from contextlib import ExitStack
from itertools import accumulate
from pathlib import Path
from unittest.mock import patch

import torch
from nanovllm import LLM
from nanovllm.utils.context import get_context
from nanolab_gpu.measure import cases, trace
from nanolab_gpu.versions import versions


# (本批原始请求序号, 生成位置)，0 表示 Prefill 的输出。
TARGETS = {"shared512": (0, 0), "chain": (1, 1), "chunk": (1, 1)}
STAGES = ("prefill", "decode1", "decode2")


def scores(x):
    # argmax 与上一版 verify 一致。排除第一名后再取第二名，显式保留并列情况。
    first = x.argmax().item()
    rest = x.clone()
    rest[first] = -torch.inf
    second = rest.argmax().item()
    p = x.softmax(-1)
    gap = (x[first] - x[second]).item()
    return (f"ids=[{first},{second}] logits=[{x[first]:.7g},{x[second]:.7g}] "
            f"gap={gap:.7g} prob_gap={(p[first]-p[second]).item():.7g} "
            f"ties={int((x == x[first]).sum())}")


def compare(label, left, right, target):
    assert left.keys() == right.keys()
    keys = sorted(left)
    x = torch.stack([left[k] for k in keys])
    y = torch.stack([right[k] for k in keys])
    tv = (x.softmax(-1) - y.softmax(-1)).abs().sum(-1) / 2
    delta = (x - y).abs().amax(-1)
    changes = [k for k, flag in zip(keys, (x.argmax(-1) != y.argmax(-1)).tolist()) if flag]
    i = keys.index(target)
    print(f"  {label} target_TV={tv[i]:.7g} target_max_abs={delta[i]:.7g} "
          f"all_max_TV={tv.max():.7g} changed={changes}")
    for k in changes:
        a, b = left[k], right[k]
        u, v = a.argmax().item(), b.argmax().item()
        print(f"    req={k[0]} stage={STAGES[k[1]]} ids=[{u},{v}] "
              f"left_gap(u-v)={a[u]-a[v]:.7g} right_gap(u-v)={b[u]-b[v]:.7g}")
        if k != target:
            print("    left", scores(a))
            print("    right", scores(b))


def audited_trace(engine, case, mode):
    name, prompts, budget, old_plan, new_plan = case
    target = TARGETS[name]
    opt = mode == "current"
    runner = engine.model_runner
    block_size = runner.block_size
    add, cancel = engine.add_request, engine.cancel_request
    index, written, paths = {}, {}, []
    protected = []

    def add_checked(*args, **kwargs):
        rid = add(*args, **kwargs)
        index[rid] = len(index)
        return rid

    def cancel_checked(rid):
        # 这些用例中被取消请求持有的共享块都已完整写入，不应再被修改。
        seqs = list(engine.scheduler.running)
        assert seqs[0].seq_id == rid and len(seqs) == len(prompts)
        retained = {bid for seq in seqs[1:] for bid in seq.block_table}
        shared = sorted(set(seqs[0].block_table) & retained)
        if shared:
            ids = torch.tensor(shared, dtype=torch.long, device=runner.kv_cache.device)
            protected.append((ids, runner.kv_cache.index_select(2, ids)))
        return cancel(rid)

    def check_inputs(seqs, ids, positions, prefill):
        ctx = get_context()
        assert ctx.is_prefill == prefill
        if prefill and mode == "paged" and ctx.block_tables is None:
            # 唯一干预：保留旧调度器和全部 Q，让每层从已写入的物理块读取 K/V。
            ctx.block_tables = runner.prepare_block_tables(seqs)
        if prefill:
            paths.append("paged" if ctx.block_tables is not None else "dense")
        actual_tables = None if ctx.block_tables is None else ctx.block_tables.tolist()
        offsets, lengths, slots, tokens, pos = [], [], [], [], []
        for row, seq in enumerate(seqs):
            req = index[seq.seq_id]
            prompt = prompts[req]
            generated = seq.num_completion_tokens
            full = prompt + [701] * generated
            assert seq.token_ids == full, (name, mode, req, "输入历史不符")
            start = seq.num_cached_tokens
            count = seq.num_scheduled_tokens
            end = start + count
            assert 0 <= start < end <= len(full)
            if not prefill:
                assert generated in (1, 2) and count == 1 and end == len(full)
            else:
                assert not generated
            offsets.append(count)
            lengths.append(end)
            if actual_tables is not None:
                assert actual_tables[row][:len(seq.block_table)] == seq.block_table
            elif start:
                raise AssertionError("跳过前缀时缺少 block_tables")
            tokens.extend(full[start:end])
            pos.extend(range(start, end))
            for i in range(start, end):
                slot = seq.block_table[i // block_size] * block_size + i % block_size
                slots.append(slot)
                written[slot] = (req, i)
            if (req, generated) == target and end == len(full):
                print(f"  {mode} req={req} stage={STAGES[generated]} last_id={full[-1]} "
                      f"pos={end-1} k_len={end} last_slot={slots[-1]} table={seq.block_table}")
        assert ids.tolist() == tokens and positions.tolist() == pos, (name, mode, "token 或 position 错误")
        assert ctx.slot_mapping.tolist() == slots, (name, mode, "slot_mapping 错误")
        if prefill:
            assert ctx.cu_seqlens_q.tolist() == [0, *accumulate(offsets)]
            assert ctx.cu_seqlens_k.tolist() == [0, *accumulate(lengths)]
        else:
            assert ctx.context_lens.tolist() == lengths
        # 本轮的全部写入计划已收集。按逻辑位置检查读者和写者拥有相同前缀。
        for seq, end in zip(seqs, lengths):
            req = index[seq.seq_id]
            for i in range(end):
                slot = seq.block_table[i // block_size] * block_size + i % block_size
                owner, source_pos = written[slot]
                assert source_pos == i, (name, mode, req, i, "逻辑位置错位")
                if owner != req:
                    assert i < min(len(prompts[req]), len(prompts[owner]))
                    assert prompts[req][:i+1] == prompts[owner][:i+1], (name, mode, req, owner, i)

    def wrap(prepare, prefill):
        def checked(seqs):
            ids, pos = prepare(seqs)
            check_inputs(seqs, ids, pos, prefill)
            return ids, pos
        return checked

    with ExitStack() as stack:
        stack.enter_context(patch.object(engine, "add_request", add_checked))
        stack.enter_context(patch.object(engine, "cancel_request", cancel_checked))
        for attr in ("prepare_prefill", "prepare_decode"):
            stack.enter_context(patch.object(runner, attr, wrap(getattr(runner, attr), attr == "prepare_prefill")))
        rows = trace(engine, opt, name, prompts, budget, new_plan if opt else old_plan)
    for shared_ids, before in protected:
        after = runner.kv_cache.index_select(2, shared_ids)
        assert torch.equal(before, after), (name, mode, "取消后至 Decode 结束，共享块内容变化")
    print(f"  {mode} prefill_paths={paths} inputs_slots=OK "
          f"preserved_blocks={sum(i.numel() for i, _ in protected)} {scores(rows[target])}")
    return rows


def diagnose(engine):
    runner = engine.model_runner
    print(f"KV dtype={runner.kv_cache.dtype} block_size={runner.block_size}")
    assert runner.block_size == 256 and runner.config.num_kvcache_blocks >= 12
    for case in cases():
        name = case[0]
        if name not in TARGETS:
            continue
        target = TARGETS[name]
        print(f"\n=== {name} req={target[0]} stage={STAGES[target[1]]} ===")
        old = audited_trace(engine, case, "baseline")
        new = audited_trace(engine, case, "current")
        paged = audited_trace(engine, case, "paged")
        compare("baseline/current", old, new, target)
        compare("baseline/paged", old, paged, target)
        compare("paged/current", paged, new, target)
        compare("baseline/repeat", old, audited_trace(engine, case, "baseline"), target)
        compare("current/repeat", new, audited_trace(engine, case, "current"), target)
    print("DONE 已完成三组定位。请核对分差、重复性和对照结果，原 verify 判据保持不变。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="~/huggingface/Qwen3-0.6B")
    parser.add_argument("--util", type=float, default=0.30)
    args = parser.parse_args()
    if not __debug__:
        parser.error("请开启 Python 断言")
    versions()
    model = Path(args.model).expanduser().resolve(strict=True)
    print(f"model={model} gpu={torch.cuda.get_device_name(0)} torch={torch.__version__} cuda={torch.version.cuda}")
    llm = LLM(str(model), enforce_eager=True, tensor_parallel_size=1, max_num_seqs=4,
              max_num_batched_tokens=4096, max_model_len=1024, gpu_memory_utilization=args.util)
    diagnose(llm)

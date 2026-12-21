"""放在 nanolab_gpu/ 旁边运行。仅检查 chunk，不改模型源码，不计时。"""
from pathlib import Path
from unittest.mock import patch
import torch
from nanovllm import LLM
from nanovllm.layers import attention
from nanovllm.utils.context import get_context
from nanolab_gpu.measure import cases, trace
from nanolab_gpu.versions import versions


def run_case(engine, mode):
    name, prompts, budget, old_plan, new_plan = next(c for c in cases() if c[0] == "chunk")
    runner = engine.model_runner
    store = attention.store_kvcache
    prepare = runner.prepare_prefill
    cancel = engine.cancel_request
    snapshots = []
    dtypes = set()
    calls = 0

    def check_store(key, value, k_cache, v_cache, slot_mapping):
        nonlocal calls
        store(key, value, k_cache, v_cache, slot_mapping)
        calls += 1
        dtypes.add(tuple(str(x.dtype) for x in (key, value, k_cache, v_cache)))
        slots = slot_mapping.long()
        for label, source, cache in (("K", key, k_cache), ("V", value, v_cache)):
            # 按实际写入顺序读回，仅比较本次写入的行。
            assert source.dtype == cache.dtype, (label, source.dtype, cache.dtype)
            memory = cache.view(-1, *cache.shape[2:])
            saved = memory.index_select(0, slots)
            if not torch.equal(saved.view(torch.uint8), source.contiguous().view(torch.uint8)):
                raise AssertionError((mode, calls, label, "当前层写入前后字节不同"))

    def prepare_checked(seqs):
        inputs = prepare(seqs)
        ctx = get_context()
        if mode == "paged" and ctx.block_tables is None:
            ctx.block_tables = runner.prepare_block_tables(seqs)
        return inputs

    def snapshot_before_decode(rid):
        # 此刻两个请求都已完成 Prefill，强制追加的 701 尚未计算 KV。
        a, b = engine.scheduler.running
        assert a.seq_id == rid and b.num_cached_tokens == 513
        assert a.block_table[:2] == b.block_table[:2] and a.block_table[2] != b.block_table[2]
        cache = runner.kv_cache
        data = torch.empty((2, cache.size(1), 513, *cache.shape[4:]), device="cpu", dtype=cache.dtype)
        for j, bid in enumerate(b.block_table):
            lo = j * runner.block_size
            n = min(runner.block_size, 513 - lo)
            for layer in range(cache.size(1)):
                for kind in range(2):
                    data[kind, layer, lo:lo+n].copy_(cache[kind, layer, bid, :n])
        snapshots.append(data)
        return cancel(rid)

    enabled = mode == "current"
    plan = new_plan if enabled else old_plan
    with (
        patch.object(attention, "store_kvcache", check_store),
        patch.object(runner, "prepare_prefill", prepare_checked),
        patch.object(engine, "cancel_request", snapshot_before_decode),
    ):
        rows = trace(engine, enabled, name, prompts, budget, plan)
    assert calls == (len(plan) + 2) * runner.kv_cache.size(1) and len(snapshots) == 1
    print(f"{mode} (K, V, K_cache, V_cache)={sorted(dtypes)} 写入逐字节一致，检查 {calls} 次")
    return snapshots[0], rows


def compare(label, left, right):
    print(f"\n{label}，比较 B 在第一次 Decode 前的缓存，层编号从 1 开始")
    for lo, hi in [(0, 384), (384, 512), (512, 513)]:
        for kind, name in enumerate(("K", "V")):
            a = left[0][kind, :, lo:hi]
            b = right[0][kind, :, lo:hi]
            layers = (a != b).flatten(1).any(1).nonzero().flatten().tolist()
            info = f"首个不同层={layers[0]+1}，共 {len(layers)} 层不同" if layers else "各层均相同"
            print(f"位置 {lo}..{hi-1} {name} {info}")
    for pos, stage in enumerate(("Prefill", "Decode 1", "Decode 2")):
        a, b = left[1][1, pos], right[1][1, pos]
        tv = (a.softmax(-1) - b.softmax(-1)).abs().sum().item() / 2
        print(f"B {stage} TV={tv:.8g} Top-1={a.argmax().item()} / {b.argmax().item()}")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("请开启断言")
    versions()
    free, total = torch.cuda.mem_get_info()
    util = (total - free + min(6 * 1024**3, 0.8 * free)) / total
    model = Path("~/huggingface/Qwen3-0.6B").expanduser().resolve(strict=True)
    llm = LLM(str(model), enforce_eager=True, tensor_parallel_size=1, max_num_seqs=4,
              max_num_batched_tokens=4096, max_model_len=1024, gpu_memory_utilization=util)
    base, current, paged = [run_case(llm, mode) for mode in ("baseline", "current", "paged")]
    compare("baseline/current", base, current)
    compare("baseline/paged", base, paged)
    compare("paged/current", paged, current)

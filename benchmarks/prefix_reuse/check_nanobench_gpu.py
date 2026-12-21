"""单卡真实引擎联调。临时记录 step 输出，不以本次运行比较性能。"""
from math import isfinite
from pathlib import Path

from nanobench.generator import generate_requests
from nanobench.runner import run_batch


class Probe:
    """只观察引擎的公开接口，独立核对每一轮的输出归属。"""

    def __init__(self, engine, requests):
        self.engine = engine
        self.pending = {tuple(r.token_ids): r.request_id for r in requests}
        self.ids = {}
        self.steps = []

    def add_request(self, prompt, sampling_params):
        rid = self.pending.pop(tuple(prompt))
        sid = self.engine.add_request(prompt, sampling_params)
        assert sid not in self.ids, f"重复的 seq_id={sid}"
        self.ids[sid] = rid
        return sid

    def is_finished(self):
        return self.engine.is_finished()

    def step(self, stream=False):
        assert stream and not self.pending
        if len(self.steps) >= 16:
            raise RuntimeError("小用例超过 16 轮仍未结束，请检查调度与输出")
        outputs, work = self.engine.step(stream=True)
        self.steps.append((work, [self.ids[sid] for sid, token in outputs]))
        return outputs, work


def check_idle(engine):
    bm = engine.scheduler.block_manager
    assert engine.is_finished() and not bm.used_block_ids, "请求或 KV 块未释放"
    assert sorted(bm.free_block_ids) == list(range(len(bm.blocks)))
    assert all(block.ref_count == 0 for block in bm.blocks), "KV 块仍有引用"


def check_case(engine, params, name, budget, groups, order, prefill):
    # 每次新建调度器，避免上个用例的历史前缀命中。模型和 KV 存储复用。
    check_idle(engine)
    engine.scheduler = type(engine.scheduler)(engine.model_runner.config)
    engine.scheduler.max_num_batched_tokens = budget
    requests = generate_requests(4, 544, 512, groups, seed=42, order=order)
    probe = Probe(engine, requests)
    print(f"case={name} budget={budget} request_order={[r.request_id for r in requests]}")
    results, submitted = run_batch(probe, requests, params)
    print(f"seq_id_to_request_id={probe.ids} steps={probe.steps}")
    expected = prefill + [(-4, [r.request_id for r in requests])] * 3
    assert probe.steps == expected, f"预期 (调度量, 实验请求 ID) 为 {expected}"
    assert set(results) == {0, 1, 2, 3}
    assert len({r.arrival_time for r in results.values()}) == 1
    assert all(r.request_id == rid and len(r.token_times) == 4 for rid, r in results.items())
    # 按真实输出次序从各请求记录取时间，同轮必须一致，后续轮次必须更晚。
    assert results[0].arrival_time <= submitted
    previous = submitted
    times = {rid: iter(r.token_times) for rid, r in results.items()}
    for _, emitted in probe.steps:
        if not emitted:
            continue
        stamps = {next(times[rid]) for rid in emitted}
        assert len(stamps) == 1, f"同轮时间不一致，检查请求映射 {emitted}"
        stamp = stamps.pop()
        assert isfinite(stamp) and stamp > previous, "时间戳无效或顺序颠倒"
        previous = stamp
    check_idle(engine)
    print(f"PASS {name} requests=4 tokens_per_request=4 timestamps=OK kv_released=OK")


def main():
    if not __debug__:
        raise RuntimeError("请开启 Python 断言")
    import torch
    import nanovllm
    from nanovllm import LLM, SamplingParams
    from nanovllm.engine.block_manager import BlockManager

    print(f"nanovllm={nanovllm.__file__}")
    if not hasattr(BlockManager, "plan_allocation"):
        raise RuntimeError("请确认当前导入的是实现了同批前缀复用的工作区版本")
    model = Path("~/huggingface/Qwen3-0.6B").expanduser().resolve(strict=True)
    free, total = torch.cuda.mem_get_info()
    util = (total - free + min(6 * 1024**3, free * 0.8)) / total
    print(f"torch={torch.__version__} gpu={torch.cuda.get_device_name(0)} model={model} util={util:.5f}")
    engine = LLM(str(model), enforce_eager=True, tensor_parallel_size=1, max_num_seqs=4,
                 max_num_batched_tokens=4096, max_model_len=1024, gpu_memory_utilization=util)
    assert engine.model_runner.block_size == 256
    assert engine.model_runner.config.num_kvcache_blocks >= 8, "当前可用 KV 块不足 8 个"
    params = SamplingParams(temperature=0.6, max_tokens=4, ignore_eos=True)
    check_case(engine, params, "shared", 640, 1, "grouped", [(640, [0, 1, 2, 3])])
    # 顺序为 P0、P1、P0、P1。前两条各分两轮，最后两条各算 32 个。
    check_case(engine, params, "chunk", 384, 2, "round_robin",
               [(384, []), (160, [0]), (384, []), (224, [2, 1, 3])])
    print("SMOKE_PASS cases=2 requests=8 output_tokens=32")


if __name__ == "__main__":
    main()

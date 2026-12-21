"""在 nano-vLLM 仓库根目录运行。只验证调度与回放，不用带补丁的时间比较性能。"""
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from unittest.mock import patch

from check_nanobench_gpu import Probe, check_idle
from nanobench.analyzer import analyze_request
from nanobench.generator import generate_requests
from nanobench.runner import run_batch


@dataclass(frozen=True)
class Case:
    name: str
    budget: int
    prefix: int
    old: tuple                  # 各次 Prefill 的计算量
    new: tuple
    same_batch: int             # 新版实际使用的同批前缀 token 数
    hot: bool = False
    groups: int = 1


CASES = (
    Case("shared640", 640, 512, (544, 96), (640,), 1536),
    Case("shared575", 575, 512, (544, 96), (544, 96), 0),
    Case("shared576", 576, 512, (544, 96), (576, 64), 512),
    Case("shared4096", 4096, 512, (2176,), (640,), 1536),
    Case("none640", 640, 0, (544,)*4, (544,)*4, 0),
    Case("none4096", 4096, 0, (2176,), (2176,), 0),
    Case("history", 4096, 512, (128,), (128,), 0, hot=True),
    Case("prefix255", 4096, 255, (2176,), (2176,), 0),
    Case("prefix256", 4096, 256, (2176,), (1408,), 768),
    # 与上次 GPU 联调的分块案例对齐。请求 3 可同时使用历史块和本步补齐的块。
    Case("chunk", 384, 512, (384, 160, 384, 192, 32), (384, 160, 384, 224), 256, groups=2),
)


def requests_for(case, seed):
    order = "round_robin" if case.groups == 2 else "grouped"
    return generate_requests(4, 544, case.prefix, case.groups, seed, order)


def reset(engine, scheduler_class, case, requests, params):
    check_idle(engine)
    engine.scheduler = scheduler_class(engine.model_runner.config)
    engine.scheduler.max_num_batched_tokens = case.budget
    if case.hot:
        sid = engine.add_request(requests[0].token_ids.copy(), params(1))
        out, work = engine.step(stream=True)
        assert work == 544 and [i for i, _ in out] == [sid]
        check_idle(engine)


def trace_one(engine, case, requests, current, sampling):
    """只包住当前调度器实例。Probe 负责把引擎 ID 对回实验请求 ID。"""
    probe = Probe(engine, requests)
    scheduler = engine.scheduler
    block_size = scheduler.block_size
    bm = scheduler.block_manager
    original_schedule = scheduler.schedule
    seen = set()
    records = []

    def traced_schedule():
        # 先记下本步开始前，已发布且有效的历史块。
        published = {bid for h, bid in bm.hash_to_block_id.items() if bm.blocks[bid].hash == h}
        seqs, prefill = original_schedule()
        # 此处还没执行 postprocess，num_scheduled_tokens 仍是本步调度量。
        completing = {}
        rows = []
        for seq in seqs:
            rid = probe.ids[seq.seq_id]
            cached, work = seq.num_cached_tokens, seq.num_scheduled_tokens
            history = shared = 0
            if prefill and rid not in seen:
                seen.add(rid)
                assert cached % block_size == 0
                for i, bid in enumerate(seq.block_table[:cached // block_size]):
                    if bid in published:
                        assert bm.blocks[bid].token_ids == seq.block(i)
                        history += block_size
                    else:
                        # 同一步里，排在前面的请求必须确实会补齐这个物理块。
                        assert completing.get(bid) == seq.block(i), (rid, bid, i)
                        shared += block_size
            if prefill:
                for i in range(cached // block_size, (cached + work) // block_size):
                    bid = seq.block_table[i]
                    assert bid not in completing
                    completing[bid] = seq.block(i)
            rows.append((rid, work, history, shared, cached + work == seq.num_tokens))
        records.append((prefill, rows))
        return seqs, prefill

    # 离开 with 即恢复，即使 run_batch 中途抛出异常也会恢复。
    with patch.object(scheduler, "schedule", traced_schedule):
        results, submitted = run_batch(probe, requests, sampling)
    assert scheduler.schedule == original_schedule and "schedule" not in vars(scheduler)
    check_idle(engine)

    assert len(probe.steps) == len(records) and len(seen) == len(results) == 4
    first = {}
    history = shared = 0
    plan = []
    version = "current" if current else "baseline"
    print(f"TRACE case={case.name} version={version} budget={case.budget}")
    for step, ((prefill, rows), (work, emitted)) in enumerate(zip(records, probe.steps), 1):
        assert emitted == [rid for rid, _, _, _, full in rows if full], (step, rows, emitted)
        assert work == (sum(row[1] for row in rows) if prefill else -len(rows))
        for rid in emitted:
            first.setdefault(rid, step)
        if prefill:
            plan.append(work)
            history += sum(row[2] for row in rows)
            shared += sum(row[3] for row in rows)
            details = " ".join(f"R{r}({w}/{h}/{b})" for r, w, h, b, _ in rows)
            print(f"  step={step} prefill={work} {details} returned={emitted}")
    assert tuple(plan) == (case.new if current else case.old), plan
    assert shared == (case.same_batch if current else 0), shared
    assert sum(plan) + history + shared == sum(len(r.token_ids) for r in requests)
    assert [work for work, _ in probe.steps] == plan + [-4] * (sampling.max_tokens - 1)
    # 独立核对实际首 token 的返回步号，避免只看整批计算量。
    expected = {
        (544, 96): [1, 2, 2, 2], (576, 64): [1, 1, 2, 2],
        (544,)*4: [1, 2, 3, 4], (384, 160, 384, 192, 32): [2, 4, 4, 5],
        (384, 160, 384, 224): [2, 4, 4, 4],
    }
    first_steps = [first[i] for i in range(4)]
    assert first_steps == expected.get(tuple(plan), [1]*4), first
    assert len({r.arrival_time for r in results.values()}) == 1
    for rid, result in results.items():
        metrics = analyze_request(result)
        assert metrics.request_id == rid and metrics.output_tokens == sampling.max_tokens
        assert result.arrival_time <= submitted <= result.token_times[0]
        assert all(isfinite(t) and t > 0 for t in (metrics.ttft_ms, metrics.e2e_ms, *metrics.itl_ms))
    print(f"PASS {case.name} {version} prefill={plan} history={history} same_batch={shared} "
          f"first_steps={first_steps} patch_restored=OK kv_released=OK")
    return probe.steps


def main():
    if not __debug__:
        raise RuntimeError("请启用 Python 断言")
    import torch
    import nanovllm
    from nanovllm import LLM
    import nanolab_gpu.versions as versions
    from nanolab_gpu.checks import params
    from bench_prefix_reviewed import preflight

    # 从当前仓库读取基线，校验工作区的导入路径。
    versions.ROOT = Path.cwd().resolve()
    classes = versions.versions()
    model = Path("~/huggingface/Qwen3-0.6B").expanduser().resolve(strict=True)
    free, total = torch.cuda.mem_get_info()
    util = (total - free + min(6 * 1024**3, free * 0.8)) / total
    print(f"nanovllm={nanovllm.__file__} torch={torch.__version__} gpu={torch.cuda.get_device_name(0)}")
    engine = LLM(str(model), enforce_eager=True, tensor_parallel_size=1, max_num_seqs=4,
                 max_num_batched_tokens=4096, max_model_len=1024, gpu_memory_utilization=util)
    assert engine.model_runner.config.num_kvcache_blocks >= 12
    status, _ = preflight(engine)
    print("DIAGNOSTIC ONLY | R编号(本步计算量/本次新增历史复用量/本次新增同批复用量)")
    for case in CASES:
        requests = requests_for(case, seed=42)
        for current, cls in enumerate(classes):
            reset(engine, cls, case, requests, params)
            torch.manual_seed(42)
            steps = trace_one(engine, case, requests, current, params(4))
            # 用同样的输入重放一次，核对去掉调度补丁之后的实际工作量与输出归属。
            reset(engine, cls, case, requests, params)
            torch.manual_seed(42)
            plain = Probe(engine, requests)
            run_batch(plain, requests, params(4))
            assert plain.steps == steps, (case.name, current, steps, plain.steps)
            check_idle(engine)
    print(f"TRACE_PASS cases={len(CASES)} versions=2 plain_replay=OK numeric_status={status} timing=False")


if __name__ == "__main__":
    main()

"""从服务器 nano-vLLM 根目录执行。验证同一份代码的默认、关闭和开启三种配置。

使用真实 LLM 入口、Config、Scheduler、BlockManager 和流式 postprocess。
只替换模型执行器和分词器，模拟采样结果，不验证 GPU 数值或性能。
"""
from collections import Counter
from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import nanovllm
from nanovllm import LLM, SamplingParams
from nanovllm.config import Config
from nanovllm.engine import llm_engine


P = list(range(1000, 1256))
Q = list(range(1256, 1512))
SHARED = [P + Q + [2000 + i] * 32 for i in range(4)]
INDEPENDENT = [[2100 + i] * 544 for i in range(4)]


class FakeRunner:
    """每条已调度序列给一个采样值，未完成分块的值由真实 postprocess 丢弃。"""

    def __init__(self, config, *args, **kwargs):
        self.config = config

    def call(self, method, seqs=None, is_prefill=None):
        if method == "exit":
            return
        assert method == "run", method
        return [701] * len(seqs)


def make_engine(flag):
    kwargs = {} if flag is None else {"enable_batch_prefix_reuse": flag}
    with patch.object(llm_engine, "ModelRunner", FakeRunner), patch.object(
        llm_engine.AutoTokenizer, "from_pretrained", return_value=SimpleNamespace(eos_token_id=-1)
    ):
        # 只需要 model 目录中的配置文件。实际输入是 token ID。
        model = Path("~/huggingface/Qwen3-0.6B").expanduser().resolve(strict=True)
        engine = LLM(str(model), max_num_seqs=4, max_num_batched_tokens=4096,
                     max_model_len=1024, kvcache_block_size=256, num_kvcache_blocks=16,
                     tensor_parallel_size=1, enforce_eager=True, **kwargs)
    expected = True if flag is None else flag
    assert engine.model_runner.config.enable_batch_prefix_reuse is expected, "LLM → Config 传参有误"
    assert engine.scheduler.enable_batch_prefix_reuse is expected, "Config → Scheduler 传参有误"
    return engine


def check_blocks(scheduler):
    """等待队列也可能包含尚未完成 Prefill 的序列。"""
    bm = scheduler.block_manager
    refs = Counter(bid for seq in [*scheduler.waiting, *scheduler.running] for bid in seq.block_table)
    assert set(refs) == set(bm.used_block_ids), "已用块与活跃请求不匹配"
    assert sorted(bm.free_block_ids) == sorted(set(range(len(bm.blocks))) - set(refs)), "空闲块重复或丢失"
    assert all(block.ref_count == refs[i] for i, block in enumerate(bm.blocks)), "引用计数错误"


def replay(engine, prompts, expected, first_steps, output=2):
    """expected 是每一步的 Prefill token 数，first_steps 按请求顺序排列。"""
    scheduler = engine.scheduler
    bm = scheduler.block_manager
    enabled = scheduler.enable_batch_prefix_reuse
    assert engine.is_finished()
    sampling = SamplingParams(max_tokens=output, ignore_eos=True)
    ids = [engine.add_request(p.copy(), sampling) for p in prompts]
    returned = {sid: [] for sid in ids}
    steps = []
    # 只观察新版分配接口的调用。打开和关闭时都要走 plan_allocation。
    with patch.object(bm, "plan_allocation", wraps=bm.plan_allocation) as plan, \
         patch.object(bm, "register_batch_prefix", wraps=bm.register_batch_prefix) as register:
        while not engine.is_finished():
            assert len(steps) < len(expected) + output, "调度未按预期结束"
            outputs, work = engine.step(stream=True)
            steps.append(work)
            for sid, token in outputs:
                assert token == 701 and sid in returned
                returned[sid].append(len(steps))
            check_blocks(scheduler)
        assert plan.call_count >= len(prompts), "没有统一使用 plan_allocation"
        for call in plan.call_args_list:
            cache = call.args[1] if len(call.args) > 1 else call.kwargs["batch_prefix_cache"]
            assert (isinstance(cache, dict) if enabled else cache is None), "检查空字典与 None 的区别"
        if not enabled:
            assert register.call_count == 0, "关闭时仍执行了同批注册"
    assert steps == expected + [-len(ids)] * (output - 1), ("实际步骤", steps, "期望 Prefill", expected)
    assert all(len(v) == output for v in returned.values()), returned
    first = [returned[sid][0] for sid in ids]
    assert first == first_steps, ("实际首 token 步号", first, "期望", first_steps)
    assert not bm.used_block_ids
    return steps[:len(expected)], first, register.call_count


def check_case(engine, name, budget, prompts, plan, first, warm=None):
    # 使用同一个 Config 新建调度器，让各场景从独立的逻辑缓存开始。
    engine.scheduler = type(engine.scheduler)(engine.model_runner.config)
    s = engine.scheduler
    s.max_num_batched_tokens = budget
    if warm is not None:
        replay(engine, [warm], [len(warm)], [1], output=1)
        assert s.block_manager.hash_to_block_id, "预填后历史缓存为空"
    print(f"CHECK enabled={s.enable_batch_prefix_reuse} case={name} budget={budget}")
    work, first_steps, calls = replay(engine, prompts, plan, first)
    print(f"PASS {name} prefill={work} first={first_steps} register_calls={calls} kv_released=OK")


def check_cancel(engine):
    """关闭时 B 跨步命中历史块，开启时 B 在同一步共享，取消 A 都不能损坏 B。"""
    engine.scheduler = type(engine.scheduler)(engine.model_runner.config)
    s = engine.scheduler
    s.max_num_batched_tokens = 258
    sampling = SamplingParams(max_tokens=2, ignore_eos=True)
    a, b = [engine.add_request(P + [tail], sampling) for tail in (2001, 2002)]
    out, work = engine.step(stream=True)
    if s.enable_batch_prefix_reuse:
        assert work == 258 and [sid for sid, _ in out] == [a, b]
    else:
        assert work == 257 and [sid for sid, _ in out] == [a]
        assert not s.waiting[0].block_table, "B 尚未入批却已分配物理块"
        out, work = engine.step(stream=True)
        assert work == 1 and [sid for sid, _ in out] == [b]
    check_blocks(s)
    left, right = s.running
    assert left.block_table[0] == right.block_table[0] and left.block_table[1] != right.block_table[1]
    block = s.block_manager.blocks[right.block_table[0]]
    assert block.ref_count == 2 and engine.cancel_request(a)
    assert block.ref_count == 1 and not left.block_table
    check_blocks(s)
    out, work = engine.step(stream=True)
    assert work == -1 and out == [(b, 701)] and engine.is_finished()
    check_blocks(s)
    assert block.ref_count == 0
    print(f"PASS cancel enabled={s.enable_batch_prefix_reuse} refs=2->1->0 B_finished=OK")


def main():
    if not __debug__:
        raise RuntimeError("请启用 Python 断言")
    actual = Path(nanovllm.__file__).resolve()
    print(f"nanovllm={actual}")
    assert actual.parent == Path.cwd().resolve() / "nanovllm", "请在目标仓库根目录运行"
    defaults = {f.name: f.default for f in fields(Config)}
    assert defaults.get("enable_batch_prefix_reuse") is True, "Config 缺少字段或默认值并非 True"

    default = make_engine(None)
    check_case(default, "default", 640, SHARED, [640], [1]*4)
    for enabled in (False, True):
        engine = make_engine(enabled)
        for budget, off, on in (
            (4096, ([2176], [1]*4), ([640], [1]*4)),
            (640, ([544, 96], [1, 2, 2, 2]), ([640], [1]*4)),
            (576, ([544, 96], [1, 2, 2, 2]), ([576, 64], [1, 1, 2, 2])),
            (575, ([544, 96], [1, 2, 2, 2]), ([544, 96], [1, 2, 2, 2])),
        ):
            check_case(engine, f"shared{budget}", budget, SHARED, *(on if enabled else off))
        check_case(engine, "none", 4096, INDEPENDENT, [2176], [1]*4)
        check_case(engine, "history", 4096, SHARED, [128], [1]*4, warm=SHARED[0])
        # 历史只含 P，Q 未命中。关闭时保留 P，继续分配 Q 和私有尾块。
        check_case(engine, "partial_history", 4096, SHARED[:1], [288], [1], warm=P+[2600])
        chunk_plan = ([384, 130], [2, 2]) if enabled else ([384, 129, 1], [2, 3])
        check_case(engine, "chunk", 384, [P+Q+[2601], P+Q+[2602]], *chunk_plan)
        check_cancel(engine)
    print("SWITCH_PASS default=ON modes=OFF,ON checks=19 gpu=False")


if __name__ == "__main__":
    main()

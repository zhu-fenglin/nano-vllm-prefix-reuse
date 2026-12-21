"""在 nano-vLLM 仓库根目录运行。接入前加 --baseline，接入后不加参数。

使用真实 Scheduler 和模拟采样结果，只检查 CPU 调度、缓存元数据和资源回收。
"""
import argparse
from types import SimpleNamespace

from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.sampling_params import SamplingParams


P = list(range(256))
Q = list(range(256, 512))
A, B = P + [701], P + [702]


def case(blocks, budget, *prompts):
    scheduler = Scheduler(SimpleNamespace(
        max_num_seqs=4, max_num_batched_tokens=budget, eos=-1,
        kvcache_block_size=256, num_kvcache_blocks=blocks,
        enable_batch_prefix_reuse=True,
    ))
    requests = [Sequence(ids, SamplingParams(max_tokens=2, ignore_eos=True)) for ids in prompts]
    for seq in requests:
        scheduler.add(seq)
    return scheduler, scheduler.block_manager, requests


def prefill(scheduler, expected_seqs, expected_tokens):
    seqs, is_prefill = scheduler.schedule()
    tokens = [seq.num_scheduled_tokens for seq in seqs]
    print("  本轮额度", tokens, "合计", sum(tokens), "块表", [s.block_table for s in seqs])
    assert is_prefill and seqs == expected_seqs, "入批请求或顺序与预期不符"
    assert tokens == expected_tokens, ("预期额度", expected_tokens, "实际", tokens)
    assert sum(tokens) <= scheduler.max_num_batched_tokens
    return seqs


def finish(scheduler, seqs, is_prefill=True):
    # 每个已调度请求都对应一个采样位置，未完成的分块在 postprocess 中忽略该值。
    scheduler.postprocess(seqs, [1001 + i for i in range(len(seqs))], is_prefill)
    assert all(seq.num_scheduled_tokens == 0 for seq in seqs)


def compare(baseline):
    # 两个请求均可入批时，只比较工作量和占用块数。
    s, bm, reqs = case(4, 514, A, B)
    seqs = prefill(s, reqs, [257, 257] if baseline else [257, 1])
    assert len(bm.used_block_ids) == (4 if baseline else 3)
    assert not bm.hash_to_block_id, "不能在模型运行前发布全局哈希"
    finish(s, seqs)
    print("PASS 资源充足时的首轮工作量")

    # 单独限制块数，再单独限制 token 预算，比较 B 最早在哪一轮入批。
    for blocks, budget in [(3, 514), (4, 258)]:
        s, bm, reqs = case(blocks, budget, A, B)
        a, b = reqs
        if baseline:
            finish(s, prefill(s, [a], [257]))
            assert list(s.waiting) == [b] and not b.block_table
            finish(s, prefill(s, [b], [1]))
        else:
            seqs = prefill(s, reqs, [257, 1])
            assert not s.waiting and list(s.running) == reqs
            assert (a.num_cached_tokens, b.num_cached_tokens) == (0, 256)
            assert a.block_table[0] == b.block_table[0]
            assert a.block_table[1] != b.block_table[1]
            assert not bm.hash_to_block_id
            finish(s, seqs)
        assert [seq.num_completion_tokens for seq in reqs] == [1, 1]
        assert bm.blocks[a.block_table[0]].ref_count == 2
        print(f"PASS {blocks} 块、预算 {budget}，两请求都得到首 token 共需 {2 if baseline else 1} 轮")


def check_budget():
    # B 需要 2 个新 token，实际只剩 1 个。不能提早分配或修改 B。
    s, bm, (a, b) = case(3, 258, A, P + [702, 703])
    seqs = prefill(s, [a], [257])
    assert list(s.waiting) == [b] and b.status == SequenceStatus.WAITING
    assert not b.block_table and b.num_scheduled_tokens == b.num_cached_tokens == 0
    assert len(bm.free_block_ids) == 1 and bm.blocks[a.block_table[0]].ref_count == 1
    finish(s, seqs)
    finish(s, prefill(s, [b], [2]))
    print("PASS 预算不足时推迟 B，下一轮复用历史缓存")


def check_chain():
    s, bm, reqs = case(4, 514, P, P + Q + [701], P + Q + [702])
    a, b, c = reqs
    seqs = prefill(s, reqs, [256, 257, 1])
    assert a.block_table[0] == b.block_table[0] == c.block_table[0]
    assert b.block_table[1] == c.block_table[1] and b.block_table[2] != c.block_table[2]
    assert not bm.hash_to_block_id
    finish(s, seqs)
    hp = bm.compute_hash(P)
    assert bm.hash_to_block_id == {hp: a.block_table[0], bm.compute_hash(Q, hp): b.block_table[1]}
    print("PASS A → B → C 同批复用，执行后再发布两个哈希")


def check_chunk():
    s, bm, (a, b) = case(4, 384, P + Q + [701], P + Q + [702])
    finish(s, prefill(s, [a], [384]))
    assert a.num_cached_tokens == 384 and a.num_completion_tokens == 0
    assert list(s.waiting) == [a, b] and not b.block_table
    hp = bm.compute_hash(P)
    seqs = prefill(s, [a, b], [129, 1])
    assert bm.hash_to_block_id == {hp: a.block_table[0]}
    assert b.num_cached_tokens == 512 and b.block_table[:2] == a.block_table[:2]
    finish(s, seqs)
    assert bm.hash_to_block_id[bm.compute_hash(Q, hp)] == a.block_table[1]
    print("PASS A 跨轮补齐 Q，B 同时复用历史 P 和本批 Q")


def check_cancel():
    s, bm, (a, b) = case(3, 258, A, B)
    finish(s, prefill(s, [a, b], [257, 1]))
    shared = bm.blocks[b.block_table[0]]
    assert shared.ref_count == 2 and s.cancel(a.seq_id)
    assert shared.ref_count == 1 and not a.block_table and a.is_cancelled
    seqs, is_prefill = s.schedule()
    assert not is_prefill and seqs == [b] and b.num_scheduled_tokens == 1
    finish(s, seqs, is_prefill)
    assert b.is_finished and s.is_finished() and shared.ref_count == 0
    assert not bm.used_block_ids and sorted(bm.free_block_ids) == [0, 1, 2]
    print("PASS 取消 A 后 B 正常 decode，引用计数 2 → 1 → 0")


def check_eviction():
    # 只有两块。中间的 Q 请求会重用 P 的全部物理块，最后的 B 必须重算 P。
    s, bm, (a, other, b) = case(2, 514, A, Q + [703], B)
    for seq in (a, other):
        finish(s, prefill(s, [seq], [257]))
        assert s.cancel(seq.seq_id)
    assert bm.compute_hash(P) not in bm.hash_to_block_id
    finish(s, prefill(s, [b], [257]))
    assert len(set(b.block_table)) == 2
    print("PASS 历史 P 被覆盖后，下一批不会复用失效的批内记录")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("请使用默认 Python 模式开启断言")
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", action="store_true", help="核对原调度器行为，不切换代码版本")
    args = parser.parse_args()
    compare(args.baseline)
    if not args.baseline:
        check_budget()
        check_chain()
        check_chunk()
        check_cancel()
        check_eviction()

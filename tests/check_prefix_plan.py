"""方案 B。plan_allocation 总是返回 (matched_block_ids, matched_hash)。"""
from nanovllm.engine.block_manager import BlockManager
from nanovllm.engine.sequence import Sequence
from nanovllm.sampling_params import SamplingParams


P = list(range(256))
Q = list(range(256, 512))


def request(ids):
    return Sequence(ids, SamplingParams(max_tokens=2, ignore_eos=True))


def check(bm, seq, batch, expected, label):
    def snapshot():
        return (tuple(bm.free_block_ids), set(bm.used_block_ids),
                [(b.ref_count, b.hash, tuple(b.token_ids)) for b in bm.blocks],
                bm.hash_to_block_id.copy(), batch.copy(), list(seq.block_table),
                seq.num_cached_tokens, seq.num_scheduled_tokens)

    before = snapshot()
    actual = bm.plan_allocation(seq, batch)
    assert actual == expected, (label, "expected", expected, "got", actual)
    assert snapshot() == before, f"{label} 查询阶段改动了状态"
    print("PASS", label, actual)


def history_case(capacity):
    # 模拟旧请求完整算过 P 和 Q，然后归还所有块。
    bm = BlockManager(capacity, 256)
    old = request(P + Q + [700])
    bm.allocate(old, 0)
    old.num_scheduled_tokens = len(old)
    bm.hash_blocks(old)
    old.num_scheduled_tokens = 0
    bm.deallocate(old)
    # 另一请求持有 P 和一个独占尾块。Q 仍有缓存，但已经空闲。
    live = request(P + [701])
    bm.allocate(live, 1)
    assert 0 in bm.used_block_ids and 1 in bm.free_block_ids
    return bm, request(P + Q + [702])


def main():
    if not __debug__:
        raise RuntimeError("请使用默认 Python 模式开启断言")
    if not hasattr(BlockManager, "plan_allocation"):
        raise RuntimeError("请先实现 BlockManager.plan_allocation")
    hp = BlockManager.compute_hash(P)
    hpq = BlockManager.compute_hash(Q, hp)
    for capacity, expected in [(3, (None, -1)), (4, ([0, 1], hpq))]:
        bm, seq = history_case(capacity)
        check(bm, seq, {}, expected, f"历史命中两块，空闲 {capacity - 2} 块")

    # P、Q 命中，尝试查询 R 后失败。S 是尾块，保证 R 确实参与查询。
    bm, _ = history_case(5)
    r = list(range(512, 768))
    check(bm, request(P + Q + r + [900]), {}, ([0, 1], hpq),
          "R 未命中时保留 hash_PQ")
    check(bm, request(r + [901]), {}, ([], -1), "首块未命中但容量足够")

    bm = BlockManager(3, 256)
    owner = request(P + [801])
    bm.allocate(owner, 0)
    owner.num_scheduled_tokens = len(owner)
    # 单独检查查询阶段，手动填入本批计划写入的完整块。
    batch = {hp: (owner.block_table[0], tuple(P))}
    check(bm, request(P + [802]), {}, (None, -1), "无批内索引，容量不足")
    check(bm, request(P + [802]), batch, ([0], hp), "批内共享后恰好够用")
    check(bm, request(P), batch, ([], -1), "完整末块也需保留采样位置")
    check(bm, request([999] + P[1:] + [802]), batch, (None, -1), "首块不同，不能复用")


if __name__ == "__main__":
    main()

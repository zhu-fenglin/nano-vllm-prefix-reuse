"""与 check_prefix_plan.py 放在仓库根目录，执行 python check_prefix_register.py。

方案 B。调用 register_batch_prefix(seq, batch, matched_hash)，续算时传 -1。
仅模拟调度和 postprocess 的块管理步骤，无需模型和 GPU。
"""
from unittest.mock import patch

from check_prefix_plan import BlockManager, P, Q, request


class NoScanDict(dict):
    """允许查键和写入，禁止遍历批内索引反查物理块。"""
    def _no_scan(self):
        raise AssertionError("应沿用查询传来的 matched_hash，不能扫描批内字典")

    items = keys = values = __iter__ = _no_scan


def register(bm, seq, batch, scheduled, expected, matched_hash=-1):
    seq.num_scheduled_tokens = scheduled

    def snapshot():
        return (bm.hash_to_block_id.copy(), list(bm.free_block_ids), bm.used_block_ids.copy(),
                [(b.ref_count, b.hash, tuple(b.token_ids)) for b in bm.blocks],
                seq.block_table.copy(), seq.num_cached_tokens, seq.num_scheduled_tokens)

    before = snapshot()
    start = seq.num_cached_tokens // bm.block_size
    end = (seq.num_cached_tokens + scheduled) // bm.block_size
    with patch.object(BlockManager, "compute_hash", wraps=bm.compute_hash) as compute:
        bm.register_batch_prefix(seq, batch, matched_hash)
        assert compute.call_count == end - start, "每个新补齐的块算一次哈希，已命中部分不重算"
    assert snapshot() == before, "登记只能写入本批临时索引"
    assert dict.keys(batch) == expected.keys(), ("预期哈希", list(expected), "实际哈希", list(dict.keys(batch)))
    for h, entry in expected.items():
        assert batch[h] == entry, f"哈希 {h} 对应的物理块编号或 token 元组不正确"


def finish_chunk(bm, seq):
    bm.hash_blocks(seq)
    seq.num_cached_tokens += seq.num_scheduled_tokens
    seq.num_scheduled_tokens = 0


def main():
    if not __debug__:
        raise RuntimeError("请用默认 Python 模式开启断言")
    if not hasattr(BlockManager, "register_batch_prefix"):
        raise RuntimeError("请先实现 register_batch_prefix(seq, batch_prefix_cache, matched_hash)")

    # 1. 分配了两块，但首轮只写前半块。下一轮再写 128 个 token 才能登记 P。
    bm = BlockManager(2, 256)
    a = request(P + [700])
    bm.allocate_from_plan(a, [])
    hp = bm.compute_hash(P)
    register(bm, a, {}, 128, {})
    print("PASS 只调度 128 个 token，未登记半块")
    finish_chunk(bm, a)
    assert a.num_cached_tokens == 128 and bm.blocks[a.block_table[0]].hash == -1
    register(bm, a, {}, 128, {hp: (0, tuple(P))})
    print("PASS 128 + 128 补齐首块，登记 P")

    # 2. A 恰有一个完整块。A 自己仍需计算最后一个 token，B 可共享 A 的整个 P。
    bm = BlockManager(4, 256)
    batch = NoScanDict()
    a = request(P)
    bm.allocate_from_plan(a, [])
    first = {hp: (0, tuple(P))}
    register(bm, a, batch, 256, first)
    assert bm.plan_allocation(request(P), batch) == ([], -1), "相同长度的请求要保留采样位置"
    b = request(P + Q + [701])
    plan, matched_hash = bm.plan_allocation(b, batch)
    assert (plan, matched_hash) == ([0], hp), "Q 未命中时应返回 P 的哈希"
    bm.allocate_from_plan(b, plan)
    print("PASS A 的完整末块可供更长的 B 复用")

    # 3. A、B 尚未执行模型。B 跳过 P 并计划计算 Q，C 应能复用 P 和 Q。
    hpq = bm.compute_hash(Q, hp)
    assert bm.blocks[b.block_table[0]].hash == -1
    register(bm, b, batch, 257, {**first, hpq: (1, tuple(Q))}, matched_hash)
    c = request(P + Q + [702])
    plan, matched_hash = bm.plan_allocation(c, batch)
    assert (plan, matched_hash) == ([0, 1], hpq), (plan, matched_hash)
    bm.allocate_from_plan(c, plan)
    assert c.block_table == [0, 1, 3] and c.num_cached_tokens == 512
    assert not bm.hash_to_block_id
    print("PASS A → B → C，块表", a.block_table, b.block_table, c.block_table)

    # 4. 上一批已经计算并发布 P。这一批没有 A 的临时索引，B 要沿用历史块的哈希。
    bm = BlockManager(3, 256)
    old = request(P + [710])
    bm.allocate_from_plan(old, [])
    old.num_scheduled_tokens = len(old)
    finish_chunk(bm, old)
    bm.deallocate(old)
    batch = {}
    b = request(P + Q + [711])
    plan, matched_hash = bm.plan_allocation(b, batch)
    assert plan == [0] and matched_hash == bm.blocks[plan[0]].hash == hp
    bm.allocate_from_plan(b, plan)
    register(bm, b, batch, 257, {hpq: (b.block_table[1], tuple(Q))}, matched_hash)
    assert bm.hash_to_block_id == {hp: 0}
    print("PASS 历史 P 衔接本批 Q，只登记本轮计划写完的 Q")

    # 5. 上轮算完 P 和半个 Q，当前轮不查计划。必须从完整的 P 续算。
    bm = BlockManager(3, 256)
    a = request(P + Q + [712])
    bm.allocate_from_plan(a, [])
    register(bm, a, {}, 384, {hp: (0, tuple(P))})
    finish_chunk(bm, a)
    assert a.num_cached_tokens == 384
    assert bm.blocks[0].hash == hp and bm.blocks[1].hash == -1
    print(a.block_table)
    print(bm.free_block_ids)
    register(bm, a, {}, 128, {hpq: (1, tuple(Q))}, -1)
    assert bm.hash_to_block_id == {hp: 0}
    print("PASS 384 + 128 跨轮补齐 Q，沿用上轮 P 的物理块哈希")


if __name__ == "__main__":
    main()

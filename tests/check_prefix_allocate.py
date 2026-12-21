"""和 check_prefix_plan.py 放在仓库根目录，运行 python check_prefix_allocate.py。

只检查块表、引用计数和跳过的前缀长度。批内索引手动构造，不运行 GPU。
"""
from check_prefix_plan import BlockManager, P, Q, history_case, request


def check_refs(bm, expected):
    refs = [block.ref_count for block in bm.blocks]
    assert refs == expected, ("引用计数", expected, refs)
    assert bm.used_block_ids == {i for i, n in enumerate(refs) if n > 0}
    assert sorted(bm.free_block_ids) == [i for i, n in enumerate(refs) if n == 0]


def allocate(bm, seq, batch, expected_plan, expected_table):
    # 分配阶段只需要物理块编号。哈希由调用方传给登记阶段。
    plan, _ = bm.plan_allocation(seq, batch)
    assert plan == expected_plan, ("计划", expected_plan, plan)
    bm.allocate_from_plan(seq, plan)
    assert seq.block_table == expected_table, ("块表", expected_table, seq.block_table)
    assert seq.num_cached_tokens == len(plan) * bm.block_size, seq.num_cached_tokens
    assert seq.num_scheduled_tokens == 0, "本轮计算额度由调度器设置"
    print("计划", plan, "→ 块表", seq.block_table, "剩余空闲块", list(bm.free_block_ids))


def main():
    if not __debug__:
        raise RuntimeError("请用默认 Python 模式开启断言")
    if not hasattr(BlockManager, "allocate_from_plan"):
        raise RuntimeError("请先实现 BlockManager.allocate_from_plan(self, seq, matched_block_ids)")

    # 1. 复用上个脚本的例子。0 正被使用，1 已空闲且保留 Q，2 用作尾块。
    bm, seq = history_case(4)
    # 把命中的 1 放在队首。若先给尾块分配空间，_allocate_block() 会误取 1。
    bm.free_block_ids.rotate(1)
    assert list(bm.free_block_ids) == [1, 2]
    history = bm.hash_to_block_id.copy()
    allocate(bm, seq, {}, [0, 1], [0, 1, 2])
    check_refs(bm, [2, 1, 1, 1])
    assert bm.hash_to_block_id == history and bm.blocks[1].token_ids == Q
    bm.deallocate(seq)
    check_refs(bm, [1, 0, 0, 1])
    print("PASS 历史命中，重新启用空闲块后仍保留原缓存")

    # 2. A 没有命中，B 共享 A 的第一块。模拟 A 本轮将写完整个 P。
    bm = BlockManager(3, 256)
    a, b = request(P + [801]), request(P + [802])
    allocate(bm, a, {}, [], [0, 1])
    a.num_scheduled_tokens = len(a)
    batch = {bm.compute_hash(P): (a.block_table[0], tuple(P))}
    allocate(bm, b, batch, [0], [0, 2])
    check_refs(bm, [2, 1, 1])
    assert not bm.hash_to_block_id, "分配时不能提前发布尚未计算的 KV"
    print("PASS 空计划与批内共享，两个请求只占三块")

    # 3. 模拟两者已执行完本轮 prefill，再依次释放，避免在调度过程中取消。
    b.num_scheduled_tokens = 1
    for seq in (a, b):
        bm.hash_blocks(seq)
        seq.num_cached_tokens += seq.num_scheduled_tokens
        seq.num_scheduled_tokens = 0
    assert bm.hash_to_block_id[bm.compute_hash(P)] == 0
    bm.deallocate(a)
    check_refs(bm, [1, 0, 1])
    assert b.block_table == [0, 2]
    bm.deallocate(b)
    check_refs(bm, [0, 0, 0])
    print("PASS 先释放 A 再释放 B，共享块引用 2 → 1 → 0")


if __name__ == "__main__":
    main()

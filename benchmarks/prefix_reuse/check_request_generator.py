"""只用 Python 检查输入生成器。先运行 --basic，再运行完整检查。"""
import argparse
from collections import Counter
from itertools import groupby

from nanobench.generator import RequestSpec, generate_requests


def snapshot(rows):
    # 用不可变快照比较请求，防止后续调用原地修改旧列表而掩盖错误。
    return [(r.request_id, r.prefix_group, tuple(r.token_ids)) for r in rows]


def check_grouped(n, length, prefix, groups, seed):
    args = (n, length, prefix, groups, seed)
    rows = generate_requests(*args, order="grouped")
    assert isinstance(rows, list) and len(rows) == n, "请求数量或返回类型不符"
    assert all(isinstance(r, RequestSpec) for r in rows), "每条请求应为 RequestSpec"
    assert len({r.request_id for r in rows}) == n, "request_id 重复"
    labels = [r.prefix_group for r in rows]
    counts = Counter(labels)
    assert len(counts) == groups and set(counts.values()) == {n // groups}, "各组请求数不符"
    assert len(list(groupby(labels))) == groups, "grouped 应当让同组请求连续出现"
    heads = {}
    for r in rows:
        ids = r.token_ids
        assert isinstance(ids, list) and len(ids) == length, f"请求 {r.request_id} 的长度或类型错误"
        assert all(type(t) is int and t >= 0 for t in ids), "token ID 应为非负整数"
        head = tuple(ids[:prefix])
        assert heads.setdefault(r.prefix_group, head) == head, "同组公共前缀不一致"
    if prefix:
        width = min(prefix, 256)
        assert len({h[:width] for h in heads.values()}) == groups, "不同组的起始前缀发生碰撞"
    for group in counts:
        tails = [r.token_ids[prefix:] for r in rows if r.prefix_group == group]
        assert len({tail[0] for tail in tails}) == len(tails), "同组有请求在公共前缀之后仍共享首个 token"
    if not prefix:
        assert len({tuple(r.token_ids[:256]) for r in rows}) == n, "无共享组出现重复首块"
    reference = snapshot(rows)
    assert snapshot(generate_requests(*args, order="grouped")) == reference, "相同 seed 未能复现"
    print(f"PASS grouped 请求数={n} 输入长度={length} 前缀长度={prefix} 组数={groups}")
    return reference


def check_orders():
    args = (100, 800, 512, 5, 42)
    original = check_grouped(*args)
    rotated = snapshot(generate_requests(*args, order="round_robin"))
    shuffled = snapshot(generate_requests(*args, order="random"))
    for mode, rows in (("round_robin", rotated), ("random", shuffled)):
        assert sorted(rows) == sorted(original), f"{mode} 改变了请求 ID、组别或 token 内容"
        assert rows == snapshot(generate_requests(*args, order=mode)), f"{mode} 同种子未复现"
    labels = [group for _, group, _ in rotated]
    assert len(set(labels[:5])) == 5 and labels == labels[:5] * 20, "round_robin 应逐组轮流提交"
    assert shuffled != original and shuffled != rotated, "random 未打乱顺序"
    other = snapshot(generate_requests(100, 800, 512, 5, 43, order="random"))
    assert other != shuffled, "改变 seed 后 random 输出仍完全相同"
    print("PASS 三种顺序保留相同请求，轮询与随机排列可复现")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--basic", action="store_true", help="仅检查 grouped")
    args = parser.parse_args()
    if not __debug__:
        parser.error("请开启 Python 断言")
    check_grouped(6, 8, 4, 2, 42)
    check_grouped(8, 800, 600, 2, 42)
    check_grouped(8, 800, 0, 1, 42)
    if not args.basic:
        check_orders()


if __name__ == "__main__":
    try:
        main()
    except NotImplementedError as exc:
        raise SystemExit(f"检测到未实现的接口。{exc}") from None

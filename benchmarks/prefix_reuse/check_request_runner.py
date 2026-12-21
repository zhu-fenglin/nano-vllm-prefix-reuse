"""用模拟引擎检查回放逻辑。先运行 --submit-only，再运行完整检查。"""
import argparse
from math import isclose
from unittest.mock import patch

from nanobench import runner
from nanobench.generator import generate_requests


class FakeEngine:
    """引擎编号从 100 开始。模拟时钟的起点为 10 秒，按步骤推进。"""

    def __init__(self):
        self.params = object()
        self.prompts = []
        self.now = 10.0
        self.index = 0
        self.steps = [
            (20, [], 4),
            (40, [100, 101, 102, 103], 28),
            (50, [100, 101, 102], -3),
            (80, [100, 101], -2),
            (100, [101], -1),
        ]

    def clock(self):
        # 同一步内若反复读取时钟，读数会不同，便于检出逐个请求打点的问题。
        value = self.now
        self.now += 0.000001
        return value

    def add_request(self, prompt, sampling_params):
        assert sampling_params is self.params, "请透传 sampling_params"
        self.prompts.append(prompt.copy())
        self.now = 10.0 + len(self.prompts) / 1000
        return 99 + len(self.prompts)

    def is_finished(self):
        return self.index == len(self.steps)

    def step(self, stream=False):
        assert stream, "请使用 step(stream=True)"
        assert len(self.prompts) == 4, "先提交全部请求"
        assert not self.is_finished(), "全部请求已结束，不应再调用 step"
        ms, seq_ids, work = self.steps[self.index]
        self.index += 1
        self.now = 10.0 + ms / 1000
        return [(sid, 700 + self.index) for sid in seq_ids], work


def check_submission(requests):
    engine = FakeEngine()
    with patch.object(runner, "perf_counter", engine.clock):
        mapping, results, end = runner.submit_requests(engine, requests, engine.params)
    assert engine.prompts == [r.token_ids for r in requests], "输入或提交顺序不符"
    assert mapping == {100: 0, 101: 2, 102: 1, 103: 3}, "检查 seq_id → request_id"
    assert set(results) == {0, 1, 2, 3}, "结果应按原始 request_id 索引"
    assert isclose(end, 10.004), "提交结束时间应在整个提交循环之后读取"
    for rid, result in results.items():
        assert result.request_id == rid and result.arrival_time == 10.0, "所有请求同时到达"
        assert result.token_times == [], "提交时还没有产出 token"
    assert len({id(r.token_times) for r in results.values()}) == 4, "每条请求的列表应相互独立"
    print("PASS 提交顺序、ID 映射、共同到达时间、独立时间列表")


def check_replay(requests):
    engine = FakeEngine()
    with patch.object(runner, "perf_counter", engine.clock):
        results, end = runner.run_batch(engine, requests, engine.params)
    assert engine.is_finished(), "空输出不代表引擎已结束"
    assert isclose(end, 10.004), "请保留提交结束时间"
    expected = {0: [40, 50, 80], 2: [40, 50, 80, 100], 1: [40, 50], 3: [40]}
    assert results.keys() == expected.keys(), "检查结果字典的键"
    for rid, times in expected.items():
        result = results[rid]
        actual = [round((t - result.arrival_time) * 1000, 5) for t in result.token_times]
        assert actual == times, f"请求 {rid} 应为 {times} ms，实际为 {actual} ms"
    print("PASS 空 Prefill 输出、同轮统一打点、不同输出长度、回放结束")


def check_minimal(requests):
    engine = FakeEngine()
    events = []

    def synchronize():
        events.append(("sync", len(engine.prompts), engine.index))
        # 第一次等待上一批 3 ms，最后一次等待本批 7 ms。
        engine.now += 0.007 if engine.is_finished() else 0.003

    def clock():
        events.append(("clock", len(engine.prompts), engine.index))
        return engine.now

    # 让第一次同步后恰好到达 FakeEngine 的提交起点 10.0 s。
    engine.now = 9.997
    with patch.object(runner, "perf_counter", clock):
        counts, elapsed_ms = runner.run_batch_minimal(
            engine, requests, engine.params, synchronize=synchronize
        )

    assert events == [
        ("sync", 0, 0), ("clock", 0, 0),
        ("sync", 4, 5), ("clock", 4, 5),
    ], f"只允许首尾同步和读钟，实际为 {events}"
    assert engine.prompts == [r.token_ids for r in requests]
    assert counts == {0: 3, 2: 4, 1: 2, 3: 1}, counts
    assert isclose(elapsed_ms, 107.0), f"应包括本批收尾，实际为 {elapsed_ms} ms"
    print("PASS 仅首尾同步和读钟、排除上一批等待、计入本批收尾、按请求计数")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submit-only", action="store_true", help="只检查提交阶段")
    args = parser.parse_args()
    if not __debug__:
        parser.error("请开启 Python 断言")
    requests = generate_requests(4, 8, 4, 2, 42, order="round_robin")
    try:
        check_submission(requests)
        if not args.submit_only:
            check_replay(requests)
            check_minimal(requests)
    except NotImplementedError as exc:
        raise SystemExit(f"检测到未实现的接口。{exc}") from None

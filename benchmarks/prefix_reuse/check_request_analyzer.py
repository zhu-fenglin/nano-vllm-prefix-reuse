"""用已知时间戳检查请求指标，无需加载模型。"""
from math import isclose

from nanobench.analyzer import RequestMetrics, analyze_request
from nanobench.runner import RequestResult


def check_case(rid, arrival, times, ttft, intervals, tpot, e2e):
    result = RequestResult(rid, arrival, times.copy())
    metrics = analyze_request(result)
    assert isinstance(metrics, RequestMetrics), "请返回 RequestMetrics 实例"
    assert metrics.request_id == rid and metrics.output_tokens == len(times)
    assert result.token_times == times, "请保留回放器采集的原始时间戳"
    for name, expected in (("ttft_ms", ttft), ("e2e_ms", e2e), ("tpot_ms", tpot)):
        actual = getattr(metrics, name)
        if expected is None:
            assert actual is None, "只有一个 token 时没有可供计算的时间间隔"
        else:
            assert actual is not None and isclose(actual, expected, abs_tol=1e-6), (
                name, "实际", actual, "预期", expected
            )
    assert len(metrics.itl_ms) == len(intervals), "n 个 token 有 n-1 个间隔"
    for actual, expected in zip(metrics.itl_ms, intervals):
        assert isclose(actual, expected, abs_tol=1e-6), ("ITL", metrics.itl_ms, intervals)
    print(f"PASS request_id={rid} tokens={len(times)} TTFT={ttft} ITL={intervals} TPOT={tpot} E2E={e2e} ms")


def main():
    if not __debug__:
        raise RuntimeError("请启用断言")
    check_case(2, 10.0, [10.040, 10.050, 10.080, 10.100], 40, [10, 30, 20], 20, 100)
    check_case(3, 10.0, [10.040], 40, [], None, 40)
    check_case(7, 2.5, [2.531, 2.537, 2.547, 2.551], 31, [6, 10, 4], 20 / 3, 51)
    try:
        analyze_request(RequestResult(9, 10.0))
    except ValueError:
        print("PASS 无输出时拒绝计算")
    else:
        raise AssertionError("空记录不能作为延迟为 0 的成功请求")


if __name__ == "__main__":
    try:
        main()
    except NotImplementedError as exc:
        raise SystemExit(f"检测到未实现的接口。{exc}") from None

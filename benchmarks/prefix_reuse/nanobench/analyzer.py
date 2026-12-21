"""将单个已完成请求的时间戳从秒转换为毫秒指标。"""
from dataclasses import dataclass

from .runner import RequestResult


@dataclass
class RequestMetrics:
    request_id: int
    output_tokens: int
    ttft_ms: float
    itl_ms: list[float]
    tpot_ms: float | None
    e2e_ms: float


def analyze_request(result: RequestResult) -> RequestMetrics:
    """当前只分析有输出且正常完成的请求，以最后一个 token 返回作为结束。"""
    times = result.token_times
    n = len(times)
    if n == 0:
        raise ValueError("请求没有返回 token，无法计算首 token 延迟")

    ttft_ms = (times[0] - result.arrival_time) * 1000

    e2e_ms = (times[-1] - result.arrival_time) * 1000

    itl_ms = []

    for i in range(1, n):
        interval = (times[i] - times[i-1]) * 1000
        itl_ms.append(interval)

    if n > 1:
        tpot_ms = (times[-1] - times[0]) / (n - 1) * 1000
    else:
        tpot_ms = None

    return RequestMetrics(request_id=result.request_id, output_tokens=n, ttft_ms=ttft_ms, itl_ms=itl_ms, tpot_ms=tpot_ms, e2e_ms=e2e_ms)

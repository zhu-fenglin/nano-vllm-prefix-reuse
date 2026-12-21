"""回放同时到达的一批请求。原始时间戳使用秒，整批耗时使用毫秒。"""
from collections.abc import Callable
from dataclasses import dataclass, field
from time import perf_counter

from .generator import RequestSpec


@dataclass
class RequestResult:
    request_id: int
    arrival_time: float
    token_times: list[float] = field(default_factory=list)


def submit_requests(
    engine, requests: list[RequestSpec], sampling_params
) -> tuple[dict[int, int], dict[int, RequestResult], float]:
    """返回 seq_id 到 request_id 的映射、按 request_id 索引的结果、提交结束时间。"""
    seq_to_request = {}
    results = {}
    arrival_time = perf_counter()

    for request in requests:
        # 同一批请求共用到达时刻，排队时间计入首 token 延迟。
        seq_id = engine.add_request(request.token_ids, sampling_params)
        seq_to_request[seq_id] = request.request_id
        results[request.request_id] = RequestResult(request_id=request.request_id, arrival_time=arrival_time)

    submission_end_time = perf_counter()
    return seq_to_request, results, submission_end_time


def run_batch(
    engine, requests: list[RequestSpec], sampling_params
) -> tuple[dict[int, RequestResult], float]:
    """完整回放，返回请求结果和提交结束时间。假设引擎开始时空闲。"""
    seq_to_request, results, submission_end_time = submit_requests(
        engine, requests, sampling_params
    )

    while not engine.is_finished():
        # 分块 Prefill 可能没有输出，同一步所有输出共用一次读钟。
        outputs, num_tokens = engine.step(stream=True)

        now = perf_counter()

        for seq_id, token_id in outputs:
            request_id = seq_to_request[seq_id]
            results[request_id].token_times.append(now)

    return results, submission_end_time


def run_batch_minimal(
    engine, requests: list[RequestSpec], sampling_params,
    *, synchronize: Callable[[], None] | None = None,
) -> tuple[dict[int, int], float]:
    """返回每个 request_id 的实际输出 token 数和整批耗时（毫秒）。

    单卡实验默认同步当前 CUDA 设备。模拟引擎可传入自己的同步函数。
    调用前引擎应空闲，生成输入、重建调度器和预热均由调用方完成。
    """
    if synchronize is None:
        from torch import cuda
        synchronize = cuda.synchronize

    seq_to_request = {}
    output_counts = {}
    synchronize()  # 排除上一批尚未结束的 GPU 工作。
    start = perf_counter()

    # 保持与 run_batch 一样的提交顺序，省去提交结束打点和时间戳列表。
    for request in requests:
        seq_id = engine.add_request(request.token_ids, sampling_params)
        seq_to_request[seq_id] = request.request_id
        output_counts[request.request_id] = 0

    while not engine.is_finished():
        outputs, _ = engine.step(stream=True)
        for seq_id, _ in outputs:
            output_counts[seq_to_request[seq_id]] += 1

    synchronize()  # 计入本批尚未完成的 GPU 工作。
    total_ms = (perf_counter() - start) * 1000
    return output_counts, total_ms

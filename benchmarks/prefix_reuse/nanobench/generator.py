"""按指定前缀长度、分组数和提交顺序生成可复现的请求。"""
from dataclasses import dataclass
import random


@dataclass
class RequestSpec:
    request_id: int       # 生成时分配，调整提交顺序时保持不变
    prefix_group: int
    token_ids: list[int]


def generate_requests(
    num_requests: int,
    input_len: int,
    prefix_len: int,
    num_prefix_groups: int,
    seed: int,
    order: str = "grouped",
) -> list[RequestSpec]:
    """生成可复现的请求，支持 grouped、round_robin 和 random。

    请求需均分到各组，0 <= prefix_len < input_len。
    先按组生成并分配固定的 request_id，再改变提交顺序。
    """

    if num_prefix_groups <= 0:
        raise ValueError("前缀组数量必须大于0")

    if num_requests <= 0 or num_requests % num_prefix_groups != 0:
        raise ValueError("请求数量必须为正且能够均分")

    if not 0 <= prefix_len < input_len:
        raise ValueError("公共前缀长度必须满足 0 <= prefix_len < input_len")

    rng = random.Random(seed)
    per_group = num_requests // num_prefix_groups
    suffix_len = input_len - prefix_len
    requests = []
    for group_id in range(num_prefix_groups):
        prefix = [rng.randint(1000, 3000) for _ in range(prefix_len)]
        if prefix:
            prefix[0] = 1000 + group_id
        for _ in range(per_group):
            request_id = len(requests)
            suffix = [rng.randint(1000, 3000) for _ in range(suffix_len)]
            suffix[0] = 1000 + request_id
            token_ids = prefix + suffix
            request = RequestSpec(request_id=request_id, prefix_group=group_id, token_ids=token_ids)
            requests.append(request)
    if order == "grouped":
        return requests
    elif order == "random":
        rng.shuffle(requests)
        return requests
    elif order == "round_robin":
        reordered = []
        for offset in range(per_group):
            for group_id in range(num_prefix_groups):
                request = requests[group_id * per_group + offset]
                reordered.append(request)
        return reordered
    else:
        raise ValueError(f"不支持的排列方式: {order}")


if __name__ == "__main__":
    requests = generate_requests(
        num_requests=6,
        input_len=8,
        prefix_len=4,
        num_prefix_groups=2,
        seed=42,
    )

    for request in requests:
        print(request)

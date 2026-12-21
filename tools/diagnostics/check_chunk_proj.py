"""单独重放 chunk 中 B 的第一层 QKV 投影。默认使用 A100 实验环境。

与 check_chunk_ops.py 和 nanolab_gpu/ 并列放置，默认读取原实验的模型。
--demo 仅用本机 GPU 和随机 BF16 数据演示，不加载模型，不得当作 A100 结果。
"""
import argparse
from pathlib import Path

import torch


def compare(label, left, right, widths):
    assert left.shape == right.shape == (sum(widths),) and left.dtype == right.dtype
    assert torch.isfinite(left).all() and torch.isfinite(right).all()
    changes = []
    for k, x, y in zip("QKV", left.split(widths), right.split(widths)):
        idx = (x != y).nonzero().flatten()
        changes.append(f"{k}={idx.numel()}/{x.numel()}")
    gap = (left.float() - right.float()).abs()
    print(f"{label:16s} {' '.join(changes)} max_abs={gap.max().item():.9g}")
    return torch.equal(left, right)


@torch.inference_mode()
def replay(proj, b, widths, original=None):
    # 只传入 B 已归一化的向量，投影不读取位置编码、块表或 KV Cache。
    assert b.ndim == 1 and b.numel() == proj.weight.shape[1]
    assert b.dtype == proj.weight.dtype and torch.isfinite(b).all()
    x1 = b.to(proj.weight.device).reshape(1, -1).contiguous()
    x130 = x1.repeat(130, 1)  # 真实连续的 130 行，避免 expand 的零步长
    print(f"input={tuple(x1.shape)}/{tuple(x130.shape)} weight={tuple(proj.weight.shape)} dtype={x1.dtype}")
    y1 = proj(x1).cpu()
    y130 = proj(x130).cpu()
    assert y1.shape == (1, sum(widths)) and y130.shape == (130, sum(widths))
    assert torch.isfinite(y130).all()
    if not (torch.equal(y1, proj(x1).cpu()) and torch.equal(y130, proj(x130).cpu())):
        print("repeat=REVIEW 同一输入重跑不一致，先查重复性")
        return
    print("repeat=OK")
    if original is not None:
        old, new = original
        same = compare("original", old, new, widths)
    compare("rows_1_vs_130", y1[0], y130[0], widths)
    compare("row_0_vs_129", y130[0], y130[129], widths)
    print(f"rows_different_from_row0={(y130 != y130[0]).any(dim=1).sum().item()}/130")
    if original is not None:
        # 分别核对两端的全部输出，仅差异个数相同不足以证明复现。
        old_ok = compare("single_vs_old", y1[0], old, widths)
        new_ok = compare("copies_vs_new", y130[129], new, widths)
        if same:
            print("replay=NO_ORIGINAL_DIFF 本次原前向的投影没有复现差异")
        elif old_ok and new_ok:
            print("replay=MATCH 两端逐元素相等，仅确认投影处的差异可重现")
        else:
            print("replay=REVIEW 至少一端未对齐原前向，暂不归因")


def diagnose():
    from check_chunk_ops import capture
    from nanolab_gpu.versions import versions
    from nanovllm import LLM

    versions()
    model = Path("~/huggingface/Qwen3-0.6B").expanduser().resolve(strict=True)
    free, total = torch.cuda.mem_get_info()
    util = (total - free + min(6 * 1024**3, free * 0.8)) / total
    print(f"model={model} util={util:.5f}")
    llm = LLM(str(model), enforce_eager=True, tensor_parallel_size=1, max_num_seqs=4,
              max_num_batched_tokens=4096, max_model_len=1024, gpu_memory_utilization=util)
    assert llm.model_runner.block_size == 256
    attn = llm.model_runner.model.model.layers[0].self_attn
    old, _, ok_old = capture(llm, False)
    new, _, ok_new = capture(llm, True)
    if not (ok_old and ok_new):
        print("REVIEW 加 hook 后 logits 改变，暂不进行重放")
        return
    b = old["L1.input_norm"]
    if b.dtype != new["L1.input_norm"].dtype or not torch.equal(b, new["L1.input_norm"]):
        print("REVIEW 两版 B 的投影输入不同，先排查上游")
        return
    print("B_input=SAME")
    widths = (attn.q_size, attn.kv_size, attn.kv_size)
    original = [torch.cat([s["L1.proj." + k] for k in "QKV"]) for s in (old, new)]
    replay(attn.qkv_proj, b, widths, original)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("请开启断言")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", help="仅用随机数据演示")
    args = parser.parse_args()
    print(f"torch={torch.__version__} gpu={torch.cuda.get_device_name(0)}")
    if args.demo:
        print("DEMO 随机数据，未加载 Qwen3 模型")
        torch.manual_seed(42)
        layer = torch.nn.Linear(1024, 4096, bias=False, device="cuda", dtype=torch.bfloat16)
        row = torch.randn(1024, dtype=torch.bfloat16, device="cuda")
        replay(layer, row, (2048, 1024, 1024))
    else:
        diagnose()

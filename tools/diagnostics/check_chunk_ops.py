"""与 nanolab_gpu/ 并列运行。只跟踪 chunk 的 B，单卡 eager，不计时。"""
from contextlib import ExitStack
from pathlib import Path

import torch
from nanovllm import LLM
from nanovllm.utils.context import get_context
from nanolab_gpu.measure import cases, trace
from nanolab_gpu.versions import versions


def capture(engine, current):
    name, prompts, budget, old_plan, new_plan = next(c for c in cases() if c[0] == "chunk")
    plan = new_plan if current else old_plan
    version = "current" if current else "baseline"
    runner = engine.model_runner
    model = runner.model
    first, second = model.model.layers[0], model.model.layers[1]
    a = first.self_attn
    samples = {}
    row = None
    table = None

    def select_b(module, args):
        # A 和 B 的末位都是位置 512，必须同时匹配 token ID。
        nonlocal row, table
        row = None
        ctx = get_context()
        if not ctx.is_prefill:
            return
        ids, pos = args
        hits = ((ids == 3002) & (pos == 512)).nonzero().flatten().tolist()
        if not hits:
            return
        assert not samples and hits == ([129] if current else [0]), (version, hits)
        row = hits[0]
        qs, ks = ctx.cu_seqlens_q.tolist(), ctx.cu_seqlens_k.tolist()
        assert qs == ([0, 129, 130] if current else [0, 1]), qs
        assert ks == ([0, 513, 1026] if current else [0, 513]), ks
        table = ctx.block_tables[-1, :3].tolist()
        assert len(set(table)) == 3 and min(table) >= 0
        assert ctx.slot_mapping[row].item() == table[2] * 256
        print(f"{version} B id=3002 pos=512 row={row} cu_q={qs} cu_k={ks} table={table}")

    def save(label, x):
        assert label not in samples
        samples[label] = x.detach().to(device="cpu", copy=True)

    def project(module, args, out):
        if row is not None:
            layer = "L1" if module is a.qkv_proj else "L2"
            parts = out[row].split([a.q_size, a.kv_size, a.kv_size])
            for key, part in zip("QKV", parts):
                if layer == "L1" or key != "Q":
                    save(layer + ".proj." + key, part)

    def attention(module, args, out):
        if row is None:
            return
        # 直接看每层 Attention 的实参，避免多个层共用同一个 RoPE 模块。
        layer = "L1" if module is a.attn else "L2"
        for key, x in zip("QKV", args):
            if layer == "L1" or key != "Q":
                save(layer + ".attn_in." + key, x[row])
        if layer == "L1":
            # 此时本层 store 已完成。按 B 的逻辑顺序取两块共享 KV 和私有的一行。
            for key, cache in (("K", module.k_cache), ("V", module.v_cache)):
                parts = [cache[bid, :n].detach().cpu() for bid, n in zip(table, (256, 256, 1))]
                save("L1.cache." + key, torch.cat(parts))
                assert torch.equal(samples["L1.cache." + key][-1], samples["L1.attn_in." + key])
            save("L1.attn_out", out[row])

    def observe(label):
        def hook(module, args, out):
            if row is None:
                return
            if isinstance(out, tuple):
                norm, residual = out
                save(label + ".residual", residual[row])
                save(label, norm[row])
            else:
                save(label, out[row])
        return hook

    # 先跑原始对照，检查加 hook 后同版本的所有受测 logits 是否仍然一致。
    plain = trace(engine, current, name, prompts, budget, plan)
    with ExitStack() as stack:
        def watch(module, hook):
            stack.callback(module.register_forward_hook(hook).remove)

        stack.callback(model.register_forward_pre_hook(select_b).remove)
        watch(model.model.embed_tokens, observe("embedding"))
        watch(first.input_layernorm, observe("L1.input_norm"))
        watch(a.qkv_proj, project)
        if not a.qkv_bias:
            watch(a.q_norm, observe("L1.q_norm"))
            watch(a.k_norm, observe("L1.k_norm"))
        watch(a.attn, attention)
        watch(a.o_proj, observe("L1.o_proj"))
        watch(first.post_attention_layernorm, observe("L1.post_norm"))
        watch(first.mlp.gate_up_proj, observe("L1.mlp.gate_up"))
        watch(first.mlp.act_fn, observe("L1.mlp.act"))
        watch(first.mlp.down_proj, observe("L1.mlp.down"))
        watch(second.input_layernorm, observe("L2.input_norm"))
        watch(second.self_attn.qkv_proj, project)
        if not second.self_attn.qkv_bias:
            watch(second.self_attn.k_norm, observe("L2.k_norm"))
        watch(second.self_attn.attn, attention)
        measured = trace(engine, current, name, prompts, budget, plan)
    assert "L2.attn_in.V" in samples and "L1.attn_out" in samples
    assert plain.keys() == measured.keys()
    changes = [key for key in plain if not torch.equal(plain[key], measured[key])]
    print(f"{version} hook_control={'REVIEW' if changes else 'OK'} changed={changes}")
    return samples, measured, not changes


def diagnose(engine):
    assert engine.model_runner.block_size == 256
    left, old, valid_old = capture(engine, False)
    right, new, valid_new = capture(engine, True)
    assert list(left) == list(right)
    different = []
    print("对齐 B 的位置 512，按前向顺序比较两版")
    for label, x in left.items():
        y = right[label]
        assert x.shape == y.shape and x.dtype == y.dtype, label
        gap = (x.float() - y.float()).abs()
        assert torch.isfinite(gap).all(), label
        count = (x != y).sum().item()
        if count:
            different.append(label)
        status = "DIFF" if count else "SAME"
        print(f"{status} {label:24s} diff={count}/{x.numel()} max_abs={gap.max().item():.8g}")
    for i, step in enumerate(("prefill", "decode1", "decode2")):
        x, y = old[1, i], new[1, i]
        tv = (x.softmax(-1) - y.softmax(-1)).abs().sum().item() / 2
        print(f"B {step} top1={x.argmax().item()}/{y.argmax().item()} TV={tv:.8g}")
    if not (valid_old and valid_new):
        print("REVIEW 同版本有无 hook 时结果不同，先检查重复性，暂不归因")
        return
    print("FIRST_DIFF=" + (different[0] if different else "NONE"))
    print("仅表示最早观测到差异的检查点，不能直接确定底层 kernel 或判定实现错误。")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("请开启断言")
    versions()
    model = Path("~/huggingface/Qwen3-0.6B").expanduser().resolve(strict=True)
    free, total = torch.cuda.mem_get_info()
    util = (total - free + min(6 * 1024**3, free * 0.8)) / total
    print(f"model={model} torch={torch.__version__} gpu={torch.cuda.get_device_name(0)} util={util:.5f}")
    llm = LLM(str(model), enforce_eager=True, tensor_parallel_size=1, max_num_seqs=4,
              max_num_batched_tokens=4096, max_model_len=1024, gpu_memory_utilization=util)
    diagnose(llm)

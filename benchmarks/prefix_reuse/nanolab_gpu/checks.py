from nanovllm import SamplingParams


def params(n):
    return SamplingParams(temperature=0.6, max_tokens=n, ignore_eos=True)


def check_idle(engine):
    bm = engine.scheduler.block_manager
    assert engine.is_finished() and not bm.used_block_ids
    assert sorted(bm.free_block_ids) == list(range(len(bm.blocks)))
    assert all(b.ref_count == 0 for b in bm.blocks)


def cancel_checks(engine):
    s = engine.scheduler
    bm = s.block_manager
    a = engine.add_request(list(range(256)) + [1001], params(4))
    output, work = engine.step(stream=True)
    assert [r for r, _ in output] == [a] and work == 257
    sa = s.running[0]
    shared, tail = sa.block_table
    counts = [bm.blocks[shared].ref_count]
    b = engine.add_request(list(range(256)) + [1002], params(4))
    output, work = engine.step(stream=True)
    assert [r for r, _ in output] == [b] and work == 1
    sb = next(q for q in s.running if q.seq_id == b)
    assert sb.block_table[0] == shared and sb.block_table[1] != tail
    counts.append(bm.blocks[shared].ref_count)
    cancelled = engine.cancel_request(a)
    assert cancelled and sa.is_cancelled and tail in bm.free_block_ids
    counts.append(bm.blocks[shared].ref_count)
    for _ in range(3):
        output, work = engine.step(stream=True)
        assert [r for r, _ in output] == [b] and work == -1
    counts.append(bm.blocks[shared].ref_count)
    assert counts == [1, 2, 1, 0] and sb.is_finished
    check_idle(engine)
    print(f"PASS shared block={shared} refs={counts} A={sa.completion_token_ids} B={sb.completion_token_ids}")

    # 保持同一进程，换一个无重叠前缀。预算在请求间修改并在实验后恢复。
    budget = s.max_num_batched_tokens
    try:
        s.max_num_batched_tokens = 128
        x = engine.add_request(list(range(2000, 2300)), params(4))
        output, work = engine.step(stream=True)
        sx = s.waiting[0]
        held = list(sx.block_table)
        assert output == [] and work == sx.num_cached_tokens == 128 and held
        cancelled = engine.cancel_request(x)
        assert cancelled and sx.is_cancelled and not sx.completion_token_ids
        check_idle(engine)
    finally:
        s.max_num_batched_tokens = budget
    c = engine.add_request([3000, 3001, 3002], params(3))
    ids = []
    for _ in range(3):
        output, _ = engine.step(stream=True)
        assert [r for r, _ in output] == [c]
        ids.append(output[0][1])
    check_idle(engine)
    print(f"PASS chunked cached_before_cancel=128 released={held} C={ids} free={len(bm.free_block_ids)}")


def stream_text(engine, prompt, limit=96, stop_after=None):
    """空闲引擎、单请求。每次返回请求 ID、token ID、稳定的新增文本。提前结束请 close。"""
    if not engine.is_finished():
        raise ValueError("此演示只接管空闲引擎，避免消费其他请求的输出")
    tok = engine.tokenizer
    encoded = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                      tokenize=True, add_generation_prompt=True)
    rid = engine.add_request(encoded, SamplingParams(temperature=0.6, max_tokens=limit))
    ids, shown = [], ""
    try:
        while not engine.is_finished():
            events, _ = engine.step(stream=True)
            for r, token in events:
                assert r == rid
                ids.append(token)
                # 短演示重解码，避免逐个 token 解码将中文 UTF-8 片段变成乱码。
                text = tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
                if not engine.is_finished():
                    text = text.rstrip("\ufffd")
                if not text.startswith(shown):
                    raise RuntimeError("该 tokenizer 改写了已显示内容")
                delta, shown = text[len(shown):], text
                yield rid, token, delta
                if stop_after and len(ids) >= stop_after:
                    return
    finally:
        if not engine.is_finished():
            if not engine.cancel_request(rid):
                raise RuntimeError("未能在迭代边界取消流式请求")

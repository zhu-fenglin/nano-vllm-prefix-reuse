from types import SimpleNamespace
from collections import deque

from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.sampling_params import SamplingParams

def make_case(budget, num_kvcache_blocks, *, enable_batch_prefix_reuse=True):
    config = SimpleNamespace(
        max_num_seqs=2,
        max_num_batched_tokens=budget,
        kvcache_block_size=256,
        num_kvcache_blocks=num_kvcache_blocks,
        eos=-1,
        enable_batch_prefix_reuse=enable_batch_prefix_reuse,
    )
    return Scheduler(config)

def assertfunc(seq, scheduler):
    assert seq.is_cancelled
    assert seq.is_terminal
    assert not seq.is_finished

    assert seq.num_cached_tokens == 0
    assert seq.num_scheduled_tokens == 0
    assert seq.block_table == []

    assert seq not in scheduler.waiting
    assert seq not in scheduler.running

def test_cancel_wating():
    scheduler = make_case(512, 3)
    seq = Sequence([0, 1, 2], SamplingParams(max_tokens=2, ignore_eos=True))
    scheduler.add(seq)
    result = scheduler.cancel(seq.seq_id)
    assertfunc(seq, scheduler)
    assert result == True

def test_cancel_chunked_prefill():
    scheduler = make_case(4, 3)
    seq = Sequence([0, 1, 2, 3, 4, 5], SamplingParams(max_tokens=2, ignore_eos=True))
    scheduler.add(seq)
    seqs, is_prefill = scheduler.schedule()
    result1 = scheduler.cancel(seq.seq_id)
    assert not result1
    scheduler.postprocess(seqs, [101], is_prefill)
    result2 = scheduler.cancel(seq.seq_id)
    assertfunc(seq, scheduler)
    assert result2 == True

    assert scheduler.block_manager.used_block_ids == set()
    assert len(scheduler.block_manager.free_block_ids) == 3

def test_cancel_running():
    scheduler = make_case(512, 3)
    seq = Sequence([0, 1, 2, 3, 4, 5], SamplingParams(max_tokens=2, ignore_eos=True))
    scheduler.add(seq)
    seqs, is_prefill = scheduler.schedule()
    scheduler.postprocess(seqs, [101], is_prefill)
    result = scheduler.cancel(seq.seq_id)
    assertfunc(seq, scheduler)
    assert result == True

    assert scheduler.block_manager.used_block_ids == set()
    assert len(scheduler.block_manager.free_block_ids) == 3

def test_cancel_shared_prefix():
    scheduler = make_case(257, 3, enable_batch_prefix_reuse=False)
    prompt_A = list(range(256)) + [1001]
    prompt_B = list(range(256)) + [1002]
    seq_A = Sequence(prompt_A, SamplingParams(max_tokens=2, ignore_eos=True))
    seq_B = Sequence(prompt_B, SamplingParams(max_tokens=2, ignore_eos=True))
    scheduler.add(seq_A)
    scheduler.add(seq_B)
    seqs, is_prefill = scheduler.schedule()
    scheduler.postprocess(seqs, [10000], is_prefill)
    seqs, is_prefill = scheduler.schedule()
    scheduler.postprocess(seqs, [10000], is_prefill)
    result = scheduler.cancel(seq_A.seq_id)
    assertfunc(seq_A, scheduler)
    assert result
    assert len(scheduler.block_manager.used_block_ids) == 2
    assert len(scheduler.block_manager.free_block_ids) == 1
    seqs, is_prefill = scheduler.schedule()
    scheduler.postprocess(seqs, [10000], is_prefill)
    assert seq_B.status == SequenceStatus.FINISHED

def test_cancel_twice():
    scheduler = make_case(512, 3)
    seq = Sequence([0, 1, 2, 3, 4, 5], SamplingParams(max_tokens=2, ignore_eos=True))
    scheduler.add(seq)
    seqs, is_prefill = scheduler.schedule()
    scheduler.postprocess(seqs, [101], is_prefill)
    result1 = scheduler.cancel(seq.seq_id)
    assert result1 == True
    assertfunc(seq, scheduler)
    result2 = scheduler.cancel(seq.seq_id)
    assert not result2
    for block in scheduler.block_manager.blocks:
        assert block.ref_count == 0

def test_cancel_unknow():
    scheduler = make_case(512, 3)
    seq = Sequence([0, 1, 2, 3, 4, 5], SamplingParams(max_tokens=2, ignore_eos=True))
    scheduler.add(seq)
    seqs, is_prefill = scheduler.schedule()
    scheduler.postprocess(seqs, [101], is_prefill)
    seq_b = Sequence([0], SamplingParams(max_tokens=2, ignore_eos=True))
    result = scheduler.cancel(seq_b.seq_id)
    assert result == False
    assert seq.status == SequenceStatus.RUNNING

def test_cancel_finished():
    scheduler = make_case(512, 3)
    prompt_A = list(range(256)) + [1001]
    seq_A = Sequence(prompt_A, SamplingParams(max_tokens=2, ignore_eos=True))
    scheduler.add(seq_A)
    seqs, is_prefill = scheduler.schedule()
    scheduler.postprocess(seqs, [10000], is_prefill)
    seqs, is_prefill = scheduler.schedule()
    scheduler.postprocess(seqs, [10000], is_prefill)
    result = scheduler.cancel(seq_A.seq_id)
    assert not result
    assert seq_A.status == SequenceStatus.FINISHED

def  test_reuse_after_cacel():
    scheduler = make_case(512, 3)
    prompt_A = list(range(256)) + [1001]
    seq_A = Sequence(prompt_A, SamplingParams(max_tokens=2, ignore_eos=True))
    scheduler.add(seq_A)
    seqs, is_prefill = scheduler.schedule()
    scheduler.postprocess(seqs, [10000], is_prefill)
    result = scheduler.cancel(seq_A.seq_id)
    assert result
    assertfunc(seq_A, scheduler)
    prompt_B = list(range(256)) + [1002]
    seq_B = Sequence(prompt_B, SamplingParams(max_tokens=2, ignore_eos=True))
    scheduler.add(seq_B)
    scheduler.schedule()
    assert seq_B.num_scheduled_tokens == 1

def  test_reuse_decode_after_cacel():
    scheduler = make_case(512, 3)
    prompt_A = list(range(255))
    seq_A = Sequence(prompt_A, SamplingParams(max_tokens=3, ignore_eos=True))
    scheduler.add(seq_A)
    seqs, is_prefill = scheduler.schedule()
    scheduler.postprocess(seqs, [255], is_prefill)
    seqs, is_prefill = scheduler.schedule()
    scheduler.postprocess(seqs, [256], is_prefill)
    result = scheduler.cancel(seq_A.seq_id)
    assert result
    prompt_B = list(range(256)) + [1002]
    seq_B = Sequence(prompt_B, SamplingParams(max_tokens=2, ignore_eos=True))
    scheduler.add(seq_B)
    scheduler.schedule()
    assert seq_B.num_scheduled_tokens == 1


def test_cancel_during_step():
    scheduler = make_case(512, 3)
    prompt = list(range(257))
    seq = Sequence(prompt, SamplingParams(max_tokens=2, ignore_eos=True))
    scheduler.add(seq)
    scheduler.schedule()
    assert seq.status == SequenceStatus.RUNNING
    block_table = seq.block_table.copy()
    assert scheduler.block_manager.blocks[0].ref_count == 1
    assert scheduler.block_manager.blocks[1].ref_count == 1
    assert scheduler.block_manager.blocks[2].ref_count == 0
    result = scheduler.cancel(seq.seq_id)
    assert block_table == seq.block_table
    assert scheduler.block_manager.blocks[0].ref_count == 1
    assert scheduler.block_manager.blocks[1].ref_count == 1
    assert scheduler.block_manager.blocks[2].ref_count == 0
    assert not result